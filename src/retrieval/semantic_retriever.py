"""
Semantic Retriever - Dense retrieval using multilingual embeddings
"""

import logging
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path
import pickle
import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import SEMANTIC_CONFIG, INDEX_DIR
from src.indexing import InvertedIndex
from .bm25 import RetrievalResult

logger = logging.getLogger(__name__)


class SemanticRetriever:
    """
    Semantic retrieval using multilingual sentence embeddings.
    
    Supports models like:
    - LaBSE (Language-agnostic BERT Sentence Embeddings)
    - XLM-R (Cross-lingual RoBERTa)
    - Multilingual SBERT
    - mBERT
    
    Uses cosine similarity between query and document embeddings.
    """
    
    def __init__(self,
                 index: InvertedIndex,
                 model_name: str = None,
                 max_seq_length: int = None,
                 batch_size: int = None,
                 use_gpu: bool = True):
        """
        Initialize semantic retriever.
        
        Args:
            index: InvertedIndex for document access
            model_name: Sentence transformer model name
            max_seq_length: Maximum sequence length
            batch_size: Batch size for encoding
            use_gpu: Whether to use GPU if available
        """
        self.index = index
        self.model_name = model_name or SEMANTIC_CONFIG['model_name']
        self.max_seq_length = max_seq_length or SEMANTIC_CONFIG['max_seq_length']
        self.batch_size = batch_size or SEMANTIC_CONFIG['batch_size']
        self.use_gpu = use_gpu
        
        self.model = None
        self.document_embeddings = {}
        self.embedding_dim = None
        
        # Initialize model
        self._init_model()
    
    def _init_model(self):
        """Initialize the sentence transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            
            logger.info(f"Loading model: {self.model_name}")
            
            device = 'cuda' if self.use_gpu else 'cpu'
            try:
                import torch
                if not torch.cuda.is_available():
                    device = 'cpu'
            except ImportError:
                device = 'cpu'
            
            self.model = SentenceTransformer(self.model_name, device=device)
            self.model.max_seq_length = self.max_seq_length
            
            # Get embedding dimension
            test_embedding = self.model.encode("test", convert_to_numpy=True)
            self.embedding_dim = test_embedding.shape[0]
            
            logger.info(f"Model loaded. Embedding dimension: {self.embedding_dim}")
            
        except ImportError:
            logger.error("sentence-transformers not installed. Install with: pip install sentence-transformers")
            raise ImportError("sentence-transformers required for semantic retrieval")
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode text to embedding vector.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")
        
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=SEMANTIC_CONFIG['normalize_embeddings']
        )
        
        return embedding
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """
        Encode multiple texts to embedding vectors.
        
        Args:
            texts: List of input texts
            
        Returns:
            Array of embedding vectors
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=SEMANTIC_CONFIG['normalize_embeddings'],
            show_progress_bar=len(texts) > 100
        )
        
        return embeddings
    
    def build_document_embeddings(self, 
                                  use_title: bool = True,
                                  use_body: bool = True,
                                  max_body_length: int = 500) -> int:
        """
        Build embeddings for all documents in the index.
        
        Args:
            use_title: Include title in embedding
            use_body: Include body in embedding
            max_body_length: Maximum body characters to use
            
        Returns:
            Number of documents embedded
        """
        logger.info("Building document embeddings...")
        
        doc_ids = list(self.index.documents.keys())
        texts = []
        
        for doc_id in doc_ids:
            doc = self.index.get_document(doc_id)
            if doc:
                # Combine title and body
                parts = []
                if use_title and doc.title:
                    parts.append(doc.title)
                if use_body and doc.body:
                    body = doc.body[:max_body_length]
                    parts.append(body)
                
                text = " ".join(parts)
                texts.append(text)
            else:
                texts.append("")
        
        # Encode all documents
        embeddings = self.encode_texts(texts)
        
        # Store embeddings
        for doc_id, embedding in zip(doc_ids, embeddings):
            self.document_embeddings[doc_id] = embedding
        
        logger.info(f"Built embeddings for {len(doc_ids)} documents")
        
        return len(doc_ids)
    
    def save_embeddings(self, path: Optional[str] = None) -> str:
        """
        Save document embeddings to disk.
        
        Args:
            path: Optional path to save to
            
        Returns:
            Path to saved file
        """
        if path is None:
            path = INDEX_DIR / self.index.name / 'semantic_embeddings.pkl'
        else:
            path = Path(path)
        
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump({
                'embeddings': self.document_embeddings,
                'model_name': self.model_name,
                'embedding_dim': self.embedding_dim
            }, f)
        
        logger.info(f"Saved embeddings to {path}")
        return str(path)
    
    def load_embeddings(self, path: Optional[str] = None) -> bool:
        """
        Load document embeddings from disk.
        
        Args:
            path: Optional path to load from
            
        Returns:
            True if successful
        """
        if path is None:
            path = INDEX_DIR / self.index.name / 'semantic_embeddings.pkl'
        else:
            path = Path(path)
        
        if not path.exists():
            logger.warning(f"No embeddings found at {path}")
            return False
        
        try:
            with open(path, 'rb') as f:
                data = pickle.load(f)
            
            self.document_embeddings = data['embeddings']
            stored_model = data.get('model_name', '')
            
            if stored_model != self.model_name:
                logger.warning(f"Model mismatch: stored={stored_model}, current={self.model_name}")
            
            logger.info(f"Loaded {len(self.document_embeddings)} embeddings")
            return True
            
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            return False
    
    def cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two vectors.
        
        Args:
            v1, v2: Vectors to compare
            
        Returns:
            Cosine similarity [-1, 1]
        """
        dot_product = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def retrieve(self,
                 query: str,
                 language: Optional[str] = None,
                 top_k: int = 10) -> List[RetrievalResult]:
        """
        Retrieve documents using semantic similarity.
        
        Args:
            query: Search query
            language: Filter by language (optional)
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        if not self.document_embeddings:
            logger.warning("No document embeddings. Call build_document_embeddings() first.")
            return []
        
        # Encode query
        query_embedding = self.encode_text(query)
        
        # Get candidate documents
        if language:
            candidate_ids = self.index.get_documents_by_language(language)
        else:
            candidate_ids = list(self.document_embeddings.keys())
        
        # Calculate similarities
        scored_docs = []
        for doc_id in candidate_ids:
            if doc_id not in self.document_embeddings:
                continue
            
            doc_embedding = self.document_embeddings[doc_id]
            similarity = self.cosine_similarity(query_embedding, doc_embedding)
            scored_docs.append((doc_id, similarity))
        
        # Sort by similarity
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Build results
        results = []
        for doc_id, score in scored_docs[:top_k]:
            doc = self.index.get_document(doc_id)
            if doc:
                snippet = doc.body[:200] + "..." if len(doc.body) > 200 else doc.body
                
                results.append(RetrievalResult(
                    doc_id=doc_id,
                    score=float(score),
                    title=doc.title,
                    url=doc.url,
                    language=doc.language,
                    snippet=snippet
                ))
        
        return results
    
    def retrieve_cross_lingual(self,
                               query: str,
                               source_lang: str,
                               target_lang: str,
                               top_k: int = 10) -> List[RetrievalResult]:
        """
        Cross-lingual retrieval - query in one language, results in another.
        
        Args:
            query: Search query
            source_lang: Query language
            target_lang: Target document language
            top_k: Number of results
            
        Returns:
            List of RetrievalResult objects from target language
        """
        return self.retrieve(query, language=target_lang, top_k=top_k)
    
    def get_scores_for_docs(self,
                            query: str,
                            doc_ids: List[str]) -> Dict[str, float]:
        """Get semantic similarity scores for specific documents."""
        query_embedding = self.encode_text(query)
        
        scores = {}
        for doc_id in doc_ids:
            if doc_id in self.document_embeddings:
                similarity = self.cosine_similarity(
                    query_embedding,
                    self.document_embeddings[doc_id]
                )
                scores[doc_id] = float(similarity)
            else:
                scores[doc_id] = 0.0
        
        return scores
    
    def find_similar_documents(self,
                               doc_id: str,
                               top_k: int = 10) -> List[Tuple[str, float]]:
        """
        Find documents similar to a given document.
        
        Args:
            doc_id: Source document ID
            top_k: Number of similar documents
            
        Returns:
            List of (doc_id, similarity) tuples
        """
        if doc_id not in self.document_embeddings:
            return []
        
        source_embedding = self.document_embeddings[doc_id]
        
        similarities = []
        for other_id, embedding in self.document_embeddings.items():
            if other_id == doc_id:
                continue
            
            sim = self.cosine_similarity(source_embedding, embedding)
            similarities.append((other_id, sim))
        
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'max_seq_length': self.max_seq_length,
            'num_documents_embedded': len(self.document_embeddings),
            'use_gpu': self.use_gpu,
        }
