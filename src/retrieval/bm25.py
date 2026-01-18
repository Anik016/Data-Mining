"""
BM25 Retriever - Lexical retrieval using BM25 algorithm
"""

import math
from collections import defaultdict
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import BM25_CONFIG
from src.preprocessing import TextCleaner, MultilingualTokenizer
from src.indexing import InvertedIndex


@dataclass
class RetrievalResult:
    """Single retrieval result."""
    doc_id: str
    score: float
    title: str
    url: str
    language: str
    snippet: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'doc_id': self.doc_id,
            'score': self.score,
            'title': self.title,
            'url': self.url,
            'language': self.language,
            'snippet': self.snippet
        }


class BM25Retriever:
    """
    BM25 (Best Matching 25) retrieval model.
    
    BM25 is a probabilistic retrieval function that ranks documents
    based on query terms' appearance in each document.
    
    Formula:
    score(D, Q) = Σ IDF(qi) * (f(qi, D) * (k1 + 1)) / (f(qi, D) + k1 * (1 - b + b * |D|/avgdl))
    
    Where:
    - f(qi, D) = term frequency of qi in document D
    - |D| = document length
    - avgdl = average document length
    - k1, b = tuning parameters
    """
    
    def __init__(self, 
                 index: InvertedIndex,
                 k1: float = None,
                 b: float = None,
                 epsilon: float = None):
        """
        Initialize BM25 retriever.
        
        Args:
            index: InvertedIndex to search
            k1: Term frequency saturation parameter (default: 1.5)
            b: Document length normalization (default: 0.75)
            epsilon: Floor for IDF (default: 0.25)
        """
        self.index = index
        self.k1 = k1 or BM25_CONFIG['k1']
        self.b = b or BM25_CONFIG['b']
        self.epsilon = epsilon or BM25_CONFIG['epsilon']
        
        self.cleaner = TextCleaner()
        self.tokenizer = MultilingualTokenizer()
        
        # Pre-compute IDF values
        self._compute_idf()
    
    def _compute_idf(self):
        """Pre-compute IDF values for all terms."""
        self.idf = {}
        N = self.index.total_docs
        
        for term in self.index.vocabulary:
            df = self.index.get_document_frequency(term)
            # IDF with floor
            idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
            self.idf[term] = max(idf, self.epsilon)
    
    def _get_idf(self, term: str) -> float:
        """Get IDF for a term."""
        return self.idf.get(term, self.epsilon)
    
    def _score_document(self, query_terms: List[str], doc_id: str) -> float:
        """
        Calculate BM25 score for a document.
        
        Args:
            query_terms: Tokenized query terms
            doc_id: Document ID
            
        Returns:
            BM25 score
        """
        score = 0.0
        doc_length = self.index.doc_lengths.get(doc_id, 0)
        
        if doc_length == 0:
            return 0.0
        
        avgdl = self.index.avg_doc_length
        
        for term in query_terms:
            if term not in self.index.vocabulary:
                continue
            
            tf = self.index.get_term_frequency(term, doc_id)
            if tf == 0:
                continue
            
            idf = self._get_idf(term)
            
            # BM25 formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / avgdl)
            
            score += idf * (numerator / denominator)
        
        return score
    
    def retrieve(self, 
                 query: str,
                 language: Optional[str] = None,
                 top_k: int = 10) -> List[RetrievalResult]:
        """
        Retrieve documents matching query.
        
        Args:
            query: Search query
            language: Filter by language (optional)
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        # Detect query language for tokenization
        query_lang = self.cleaner.detect_primary_language(query)
        
        # Clean and tokenize query
        cleaned_query = self.cleaner.clean(query, query_lang)
        query_terms = self.tokenizer.tokenize(cleaned_query, query_lang)
        
        if not query_terms:
            return []
        
        # Get candidate documents
        candidate_docs = set()
        for term in query_terms:
            docs = self.index.get_documents_containing(term)
            candidate_docs.update(docs)
        
        # Filter by language if specified
        if language:
            lang_docs = set(self.index.get_documents_by_language(language))
            candidate_docs = candidate_docs.intersection(lang_docs)
        
        # Score documents
        scored_docs = []
        for doc_id in candidate_docs:
            score = self._score_document(query_terms, doc_id)
            if score > 0:
                scored_docs.append((doc_id, score))
        
        # Sort by score
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Build results
        results = []
        for doc_id, score in scored_docs[:top_k]:
            doc = self.index.get_document(doc_id)
            if doc:
                # Create snippet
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
        
        # Get candidate documents
        candidate_docs = set()
        for term in query_terms:
            docs = self.index.get_documents_containing(term)
            candidate_docs.update(docs)
        
        if language:
            lang_docs = set(self.index.get_documents_by_language(language))
            candidate_docs = candidate_docs.intersection(lang_docs)
        
        # Score and rank
        scored_docs = []
        for doc_id in candidate_docs:
            score = self._score_document(query_terms, doc_id)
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
        """
        Get BM25 scores for specific documents.
        
        Args:
            query_terms: Query terms
            doc_ids: Document IDs to score
            
        Returns:
            Dictionary of doc_id -> score
        """
        scores = {}
        for doc_id in doc_ids:
            scores[doc_id] = self._score_document(query_terms, doc_id)
        return scores
    
    def explain_score(self, query: str, doc_id: str) -> Dict[str, Any]:
        """
        Explain the BM25 score for a query-document pair.
        
        Args:
            query: Search query
            doc_id: Document ID
            
        Returns:
            Dictionary with score breakdown
        """
        query_lang = self.cleaner.detect_primary_language(query)
        cleaned_query = self.cleaner.clean(query, query_lang)
        query_terms = self.tokenizer.tokenize(cleaned_query, query_lang)
        
        doc = self.index.get_document(doc_id)
        if not doc:
            return {'error': 'Document not found'}
        
        doc_length = self.index.doc_lengths.get(doc_id, 0)
        avgdl = self.index.avg_doc_length
        
        term_contributions = []
        total_score = 0.0
        
        for term in query_terms:
            tf = self.index.get_term_frequency(term, doc_id)
            idf = self._get_idf(term)
            
            if tf > 0:
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * doc_length / avgdl)
                contribution = idf * (numerator / denominator)
            else:
                contribution = 0.0
            
            total_score += contribution
            
            term_contributions.append({
                'term': term,
                'tf': tf,
                'idf': idf,
                'contribution': contribution
            })
        
        return {
            'query': query,
            'doc_id': doc_id,
            'doc_title': doc.title,
            'doc_length': doc_length,
            'avg_doc_length': avgdl,
            'total_score': total_score,
            'parameters': {'k1': self.k1, 'b': self.b},
            'term_contributions': term_contributions
        }
