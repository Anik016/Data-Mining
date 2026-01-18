"""
Hybrid Retriever - Combines multiple retrieval methods
"""

import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import HYBRID_CONFIG
from src.indexing import InvertedIndex

from .bm25 import BM25Retriever, RetrievalResult
from .tfidf import TFIDFRetriever
from .fuzzy_matcher import FuzzyMatcher
from .semantic_retriever import SemanticRetriever

logger = logging.getLogger(__name__)


@dataclass
class HybridResult(RetrievalResult):
    """Extended result with component scores."""
    component_scores: Dict[str, float] = field(default_factory=dict)
    normalized_score: float = 0.0


class HybridRetriever:
    """
    Hybrid retrieval combining multiple retrieval methods.
    
    Combines:
    - BM25 (lexical)
    - TF-IDF (lexical)
    - Fuzzy matching (approximate)
    - Semantic embeddings (dense)
    
    Uses weighted score fusion for ranking.
    """
    
    def __init__(self,
                 index: InvertedIndex,
                 bm25_weight: float = None,
                 tfidf_weight: float = None,
                 fuzzy_weight: float = None,
                 semantic_weight: float = None,
                 normalize_scores: bool = None):
        """
        Initialize hybrid retriever.
        
        Args:
            index: InvertedIndex to search
            bm25_weight: Weight for BM25 scores
            tfidf_weight: Weight for TF-IDF scores (optional, can be 0)
            fuzzy_weight: Weight for fuzzy matching scores
            semantic_weight: Weight for semantic similarity scores
            normalize_scores: Whether to normalize component scores
        """
        self.index = index
        
        # Weights (normalize to sum to 1)
        self.bm25_weight = bm25_weight if bm25_weight is not None else HYBRID_CONFIG.get('bm25_weight', 0.3)
        self.tfidf_weight = tfidf_weight if tfidf_weight is not None else 0.0
        self.fuzzy_weight = fuzzy_weight if fuzzy_weight is not None else HYBRID_CONFIG.get('fuzzy_weight', 0.2)
        self.semantic_weight = semantic_weight if semantic_weight is not None else HYBRID_CONFIG.get('semantic_weight', 0.5)
        
        self.normalize_scores = normalize_scores if normalize_scores is not None else HYBRID_CONFIG.get('normalize_scores', True)
        
        # Normalize weights
        self._normalize_weights()
        
        # Initialize component retrievers
        self.bm25 = BM25Retriever(index)
        self.tfidf = TFIDFRetriever(index) if self.tfidf_weight > 0 else None
        self.fuzzy = FuzzyMatcher(index)
        self.semantic = None  # Lazy initialization
        
        logger.info(f"Hybrid retriever initialized with weights: "
                   f"BM25={self.bm25_weight:.2f}, TF-IDF={self.tfidf_weight:.2f}, "
                   f"Fuzzy={self.fuzzy_weight:.2f}, Semantic={self.semantic_weight:.2f}")
    
    def _normalize_weights(self):
        """Normalize weights to sum to 1."""
        total = self.bm25_weight + self.tfidf_weight + self.fuzzy_weight + self.semantic_weight
        if total > 0:
            self.bm25_weight /= total
            self.tfidf_weight /= total
            self.fuzzy_weight /= total
            self.semantic_weight /= total
    
    def init_semantic_retriever(self, model_name: Optional[str] = None):
        """
        Initialize semantic retriever (lazy loading due to model size).
        
        Args:
            model_name: Optional model name override
        """
        if self.semantic is None and self.semantic_weight > 0:
            try:
                self.semantic = SemanticRetriever(
                    self.index,
                    model_name=model_name
                )
                # Try to load existing embeddings
                if not self.semantic.load_embeddings():
                    # Build new embeddings
                    self.semantic.build_document_embeddings()
                    self.semantic.save_embeddings()
                    
            except Exception as e:
                logger.error(f"Failed to initialize semantic retriever: {e}")
                # Redistribute weights
                self._redistribute_semantic_weight()
    
    def _redistribute_semantic_weight(self):
        """Redistribute semantic weight if initialization fails."""
        if self.semantic_weight > 0:
            # Distribute evenly among other components
            extra = self.semantic_weight / 2
            self.bm25_weight += extra
            self.fuzzy_weight += extra
            self.semantic_weight = 0
            logger.info("Redistributed semantic weight to other components")
    
    def _normalize_score_list(self, scores: Dict[str, float]) -> Dict[str, float]:
        """
        Normalize scores to [0, 1] range using min-max normalization.
        
        Args:
            scores: Dictionary of doc_id -> score
            
        Returns:
            Normalized scores
        """
        if not scores:
            return {}
        
        values = list(scores.values())
        min_score = min(values)
        max_score = max(values)
        
        if max_score == min_score:
            return {k: 1.0 for k in scores}
        
        return {
            doc_id: (score - min_score) / (max_score - min_score)
            for doc_id, score in scores.items()
        }
    
    def retrieve(self,
                 query: str,
                 language: Optional[str] = None,
                 top_k: int = 10,
                 candidate_pool_size: int = 100) -> List[HybridResult]:
        """
        Retrieve documents using hybrid scoring.
        
        Args:
            query: Search query
            language: Filter by language (optional)
            top_k: Number of final results
            candidate_pool_size: Initial candidate pool size
            
        Returns:
            List of HybridResult objects
        """
        # Get candidates from each retriever
        all_candidates = set()
        
        # BM25 candidates
        if self.bm25_weight > 0:
            bm25_results = self.bm25.retrieve(query, language, candidate_pool_size)
            all_candidates.update(r.doc_id for r in bm25_results)
        
        # TF-IDF candidates
        if self.tfidf_weight > 0 and self.tfidf:
            tfidf_results = self.tfidf.retrieve(query, language, candidate_pool_size)
            all_candidates.update(r.doc_id for r in tfidf_results)
        
        # Fuzzy candidates
        if self.fuzzy_weight > 0:
            fuzzy_results = self.fuzzy.retrieve(query, language, candidate_pool_size)
            all_candidates.update(r.doc_id for r in fuzzy_results)
        
        # Semantic candidates
        if self.semantic_weight > 0 and self.semantic:
            semantic_results = self.semantic.retrieve(query, language, candidate_pool_size)
            all_candidates.update(r.doc_id for r in semantic_results)
        
        if not all_candidates:
            return []
        
        candidate_list = list(all_candidates)
        
        # Get scores from each component
        component_scores = {}
        
        # BM25 scores
        if self.bm25_weight > 0:
            bm25_scores = {}
            for r in self.bm25.retrieve(query, language, len(candidate_list) * 2):
                bm25_scores[r.doc_id] = r.score
            # Fill in zeros for missing docs
            for doc_id in candidate_list:
                if doc_id not in bm25_scores:
                    bm25_scores[doc_id] = 0.0
            component_scores['bm25'] = bm25_scores
        
        # TF-IDF scores
        if self.tfidf_weight > 0 and self.tfidf:
            tfidf_scores = {}
            for r in self.tfidf.retrieve(query, language, len(candidate_list) * 2):
                tfidf_scores[r.doc_id] = r.score
            for doc_id in candidate_list:
                if doc_id not in tfidf_scores:
                    tfidf_scores[doc_id] = 0.0
            component_scores['tfidf'] = tfidf_scores
        
        # Fuzzy scores
        if self.fuzzy_weight > 0:
            fuzzy_scores = self.fuzzy.get_scores_for_docs(query, candidate_list)
            component_scores['fuzzy'] = fuzzy_scores
        
        # Semantic scores
        if self.semantic_weight > 0 and self.semantic:
            semantic_scores = self.semantic.get_scores_for_docs(query, candidate_list)
            component_scores['semantic'] = semantic_scores
        
        # Normalize scores if configured
        if self.normalize_scores:
            for component in component_scores:
                component_scores[component] = self._normalize_score_list(
                    component_scores[component]
                )
        
        # Combine scores
        final_scores = {}
        for doc_id in candidate_list:
            score = 0.0
            doc_component_scores = {}
            
            if 'bm25' in component_scores:
                bm25_score = component_scores['bm25'].get(doc_id, 0.0)
                score += self.bm25_weight * bm25_score
                doc_component_scores['bm25'] = bm25_score
            
            if 'tfidf' in component_scores:
                tfidf_score = component_scores['tfidf'].get(doc_id, 0.0)
                score += self.tfidf_weight * tfidf_score
                doc_component_scores['tfidf'] = tfidf_score
            
            if 'fuzzy' in component_scores:
                fuzzy_score = component_scores['fuzzy'].get(doc_id, 0.0)
                score += self.fuzzy_weight * fuzzy_score
                doc_component_scores['fuzzy'] = fuzzy_score
            
            if 'semantic' in component_scores:
                semantic_score = component_scores['semantic'].get(doc_id, 0.0)
                score += self.semantic_weight * semantic_score
                doc_component_scores['semantic'] = semantic_score
            
            final_scores[doc_id] = (score, doc_component_scores)
        
        # Sort by combined score
        sorted_results = sorted(
            final_scores.items(),
            key=lambda x: x[1][0],
            reverse=True
        )
        
        # Build results
        results = []
        for doc_id, (score, comp_scores) in sorted_results[:top_k]:
            doc = self.index.get_document(doc_id)
            if doc:
                snippet = doc.body[:200] + "..." if len(doc.body) > 200 else doc.body
                
                results.append(HybridResult(
                    doc_id=doc_id,
                    score=score,
                    title=doc.title,
                    url=doc.url,
                    language=doc.language,
                    snippet=snippet,
                    component_scores=comp_scores,
                    normalized_score=score
                ))
        
        return results
    
    def retrieve_with_analysis(self,
                               query: str,
                               language: Optional[str] = None,
                               top_k: int = 10) -> Dict[str, Any]:
        """
        Retrieve with detailed analysis of component contributions.
        
        Args:
            query: Search query
            language: Language filter
            top_k: Number of results
            
        Returns:
            Dictionary with results and analysis
        """
        results = self.retrieve(query, language, top_k)
        
        # Analyze component contributions
        component_stats = {
            'bm25': {'total': 0, 'avg': 0, 'max': 0},
            'fuzzy': {'total': 0, 'avg': 0, 'max': 0},
            'semantic': {'total': 0, 'avg': 0, 'max': 0},
        }
        
        for result in results:
            for component, score in result.component_scores.items():
                if component in component_stats:
                    component_stats[component]['total'] += score
                    component_stats[component]['max'] = max(
                        component_stats[component]['max'], 
                        score
                    )
        
        # Calculate averages
        n = len(results)
        if n > 0:
            for component in component_stats:
                component_stats[component]['avg'] = component_stats[component]['total'] / n
        
        return {
            'query': query,
            'results': [r.to_dict() for r in results],
            'num_results': len(results),
            'weights': {
                'bm25': self.bm25_weight,
                'tfidf': self.tfidf_weight,
                'fuzzy': self.fuzzy_weight,
                'semantic': self.semantic_weight,
            },
            'component_stats': component_stats,
        }
    
    def set_weights(self,
                    bm25: float = None,
                    tfidf: float = None,
                    fuzzy: float = None,
                    semantic: float = None):
        """
        Update component weights.
        
        Args:
            bm25: New BM25 weight
            tfidf: New TF-IDF weight
            fuzzy: New fuzzy weight
            semantic: New semantic weight
        """
        if bm25 is not None:
            self.bm25_weight = bm25
        if tfidf is not None:
            self.tfidf_weight = tfidf
        if fuzzy is not None:
            self.fuzzy_weight = fuzzy
        if semantic is not None:
            self.semantic_weight = semantic
        
        self._normalize_weights()
    
    def get_config(self) -> Dict[str, Any]:
        """Get retriever configuration."""
        return {
            'weights': {
                'bm25': self.bm25_weight,
                'tfidf': self.tfidf_weight,
                'fuzzy': self.fuzzy_weight,
                'semantic': self.semantic_weight,
            },
            'normalize_scores': self.normalize_scores,
            'semantic_initialized': self.semantic is not None,
        }
