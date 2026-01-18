"""
TF-IDF Retriever - Vector space model retrieval using TF-IDF
"""

import math
from collections import defaultdict
from typing import List, Dict, Optional, Any, Tuple
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import TFIDF_CONFIG
from src.preprocessing import TextCleaner, MultilingualTokenizer
from src.indexing import InvertedIndex
from .bm25 import RetrievalResult


class TFIDFRetriever:
    """
    TF-IDF (Term Frequency - Inverse Document Frequency) retrieval model.
    
    Uses cosine similarity between query and document vectors.
    
    TF-IDF(t, d) = TF(t, d) * IDF(t)
    
    Where:
    - TF(t, d) = frequency of term t in document d (with optional log normalization)
    - IDF(t) = log(N / df(t)) where N is total docs and df is document frequency
    """
    
    def __init__(self, 
                 index: InvertedIndex,
                 use_idf: bool = None,
                 smooth_idf: bool = None,
                 sublinear_tf: bool = None):
        """
        Initialize TF-IDF retriever.
        
        Args:
            index: InvertedIndex to search
            use_idf: Whether to use IDF weighting
            smooth_idf: Whether to smooth IDF values
            sublinear_tf: Whether to use log TF (1 + log(tf))
        """
        self.index = index
        self.use_idf = use_idf if use_idf is not None else TFIDF_CONFIG['use_idf']
        self.smooth_idf = smooth_idf if smooth_idf is not None else TFIDF_CONFIG['smooth_idf']
        self.sublinear_tf = sublinear_tf if sublinear_tf is not None else TFIDF_CONFIG['sublinear_tf']
        
        self.cleaner = TextCleaner()
        self.tokenizer = MultilingualTokenizer()
        
        # Pre-compute IDF values
        self._compute_idf()
        
        # Pre-compute document norms for efficient cosine similarity
        self._compute_doc_norms()
    
    def _compute_idf(self):
        """Compute IDF values for all terms."""
        self.idf = {}
        N = self.index.total_docs
        
        for term in self.index.vocabulary:
            df = self.index.get_document_frequency(term)
            
            if self.smooth_idf:
                # Smooth IDF: log((N + 1) / (df + 1)) + 1
                idf = math.log((N + 1) / (df + 1)) + 1
            else:
                # Standard IDF: log(N / df) + 1
                idf = math.log(N / df) + 1 if df > 0 else 0
            
            self.idf[term] = idf
    
    def _compute_doc_norms(self):
        """Compute L2 norms for all documents."""
        self.doc_norms = {}
        
        for doc_id in self.index.documents:
            norm = 0.0
            doc_vector = self.index.doc_vectors.get(doc_id, {})
            
            for term, tf in doc_vector.items():
                tfidf = self._compute_tfidf(term, tf)
                norm += tfidf ** 2
            
            self.doc_norms[doc_id] = math.sqrt(norm) if norm > 0 else 1.0
    
    def _compute_tfidf(self, term: str, tf: int) -> float:
        """
        Compute TF-IDF for a term.
        
        Args:
            term: Term
            tf: Term frequency
            
        Returns:
            TF-IDF value
        """
        if tf == 0:
            return 0.0
        
        # TF component
        if self.sublinear_tf:
            tf_value = 1 + math.log(tf)
        else:
            tf_value = tf
        
        # IDF component
        if self.use_idf:
            idf = self.idf.get(term, 0.0)
        else:
            idf = 1.0
        
        return tf_value * idf
    
    def _get_query_vector(self, query_terms: List[str]) -> Dict[str, float]:
        """
        Create TF-IDF vector for query.
        
        Args:
            query_terms: Tokenized query terms
            
        Returns:
            Dictionary of term -> TF-IDF weight
        """
        # Count term frequencies in query
        tf = defaultdict(int)
        for term in query_terms:
            tf[term] += 1
        
        # Compute TF-IDF
        vector = {}
        for term, count in tf.items():
            vector[term] = self._compute_tfidf(term, count)
        
        return vector
    
    def _cosine_similarity(self, 
                           query_vector: Dict[str, float],
                           doc_id: str) -> float:
        """
        Compute cosine similarity between query and document.
        
        Args:
            query_vector: Query TF-IDF vector
            doc_id: Document ID
            
        Returns:
            Cosine similarity score
        """
        doc_vector = self.index.doc_vectors.get(doc_id, {})
        if not doc_vector:
            return 0.0
        
        # Compute dot product
        dot_product = 0.0
        for term, query_weight in query_vector.items():
            if term in doc_vector:
                doc_tf = doc_vector[term]
                doc_weight = self._compute_tfidf(term, doc_tf)
                dot_product += query_weight * doc_weight
        
        # Compute query norm
        query_norm = math.sqrt(sum(w ** 2 for w in query_vector.values()))
        doc_norm = self.doc_norms.get(doc_id, 1.0)
        
        if query_norm == 0 or doc_norm == 0:
            return 0.0
        
        return dot_product / (query_norm * doc_norm)
    
    def retrieve(self,
                 query: str,
                 language: Optional[str] = None,
                 top_k: int = 10) -> List[RetrievalResult]:
        """
        Retrieve documents using TF-IDF similarity.
        
        Args:
            query: Search query
            language: Filter by language (optional)
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        # Detect and process query
        query_lang = self.cleaner.detect_primary_language(query)
        cleaned_query = self.cleaner.clean(query, query_lang)
        query_terms = self.tokenizer.tokenize(cleaned_query, query_lang)
        
        if not query_terms:
            return []
        
        # Create query vector
        query_vector = self._get_query_vector(query_terms)
        
        # Get candidate documents
        candidate_docs = set()
        for term in query_terms:
            docs = self.index.get_documents_containing(term)
            candidate_docs.update(docs)
        
        # Filter by language
        if language:
            lang_docs = set(self.index.get_documents_by_language(language))
            candidate_docs = candidate_docs.intersection(lang_docs)
        
        # Score documents
        scored_docs = []
        for doc_id in candidate_docs:
            score = self._cosine_similarity(query_vector, doc_id)
            if score > 0:
                scored_docs.append((doc_id, score))
        
        # Sort by score
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Build results
        results = []
        for doc_id, score in scored_docs[:top_k]:
            doc = self.index.get_document(doc_id)
            if doc:
                snippet = doc.body[:200] + "..." if len(doc.body) > 200 else doc.body
                
                results.append(RetrievalResult(
                    doc_id=doc_id,
                    score=score,
                    title=doc.title,
                    url=doc.url,
                    language=doc.language,
                    snippet=snippet
                ))
        
        return results
    
    def retrieve_with_query_terms(self,
                                  query_terms: List[str],
                                  language: Optional[str] = None,
                                  top_k: int = 10) -> List[RetrievalResult]:
        """
        Retrieve using pre-tokenized query terms.
        
        Args:
            query_terms: Pre-tokenized query terms
            language: Filter by language
            top_k: Number of results
            
        Returns:
            List of RetrievalResult objects
        """
        if not query_terms:
            return []
        
        query_vector = self._get_query_vector(query_terms)
        
        candidate_docs = set()
        for term in query_terms:
            docs = self.index.get_documents_containing(term)
            candidate_docs.update(docs)
        
        if language:
            lang_docs = set(self.index.get_documents_by_language(language))
            candidate_docs = candidate_docs.intersection(lang_docs)
        
        scored_docs = []
        for doc_id in candidate_docs:
            score = self._cosine_similarity(query_vector, doc_id)
            if score > 0:
                scored_docs.append((doc_id, score))
        
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        results = []
        for doc_id, score in scored_docs[:top_k]:
            doc = self.index.get_document(doc_id)
            if doc:
                results.append(RetrievalResult(
                    doc_id=doc_id,
                    score=score,
                    title=doc.title,
                    url=doc.url,
                    language=doc.language,
                    snippet=doc.body[:200] + "..." if len(doc.body) > 200 else doc.body
                ))
        
        return results
    
    def get_scores_for_docs(self,
                            query_terms: List[str],
                            doc_ids: List[str]) -> Dict[str, float]:
        """Get TF-IDF similarity scores for specific documents."""
        query_vector = self._get_query_vector(query_terms)
        scores = {}
        for doc_id in doc_ids:
            scores[doc_id] = self._cosine_similarity(query_vector, doc_id)
        return scores
    
    def get_top_terms(self, doc_id: str, n: int = 10) -> List[Tuple[str, float]]:
        """
        Get top TF-IDF terms for a document.
        
        Args:
            doc_id: Document ID
            n: Number of top terms
            
        Returns:
            List of (term, tfidf) tuples
        """
        doc_vector = self.index.doc_vectors.get(doc_id, {})
        
        term_scores = []
        for term, tf in doc_vector.items():
            tfidf = self._compute_tfidf(term, tf)
            term_scores.append((term, tfidf))
        
        term_scores.sort(key=lambda x: x[1], reverse=True)
        return term_scores[:n]
