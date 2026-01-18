"""
Ranker - Document ranking with confidence scoring
"""

import time
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import RANKING_CONFIG
from src.retrieval.bm25 import RetrievalResult

logger = logging.getLogger(__name__)


@dataclass
class RankedResult:
    """Ranked search result with matching score and confidence."""
    rank: int
    doc_id: str
    title: str
    url: str
    language: str
    snippet: str
    raw_score: float
    matching_score: float  # Normalized to [0, 1]
    confidence_level: str  # 'high', 'medium', 'low'
    warning: Optional[str] = None
    component_scores: Dict[str, float] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'rank': self.rank,
            'doc_id': self.doc_id,
            'title': self.title,
            'url': self.url,
            'language': self.language,
            'snippet': self.snippet,
            'raw_score': self.raw_score,
            'matching_score': self.matching_score,
            'confidence_level': self.confidence_level,
            'warning': self.warning,
            'component_scores': self.component_scores,
        }


@dataclass
class SearchResponse:
    """Complete search response with timing and metadata."""
    query: str
    query_language: str
    results: List[RankedResult]
    total_results: int
    execution_time_ms: float
    time_breakdown: Dict[str, float]
    warnings: List[str] = field(default_factory=list)
    query_info: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'query': self.query,
            'query_language': self.query_language,
            'results': [r.to_dict() for r in self.results],
            'total_results': self.total_results,
            'execution_time_ms': self.execution_time_ms,
            'time_breakdown': self.time_breakdown,
            'warnings': self.warnings,
            'query_info': self.query_info,
        }


class Ranker:
    """
    Document ranking with score normalization, confidence levels,
    and low-confidence warnings.
    """
    
    # Confidence level thresholds
    CONFIDENCE_THRESHOLDS = {
        'high': 0.6,
        'medium': 0.35,
        'low': 0.0
    }
    
    def __init__(self,
                 top_k: int = None,
                 min_confidence_threshold: float = None,
                 show_warnings: bool = None,
                 normalization: str = None):
        """
        Initialize ranker.
        
        Args:
            top_k: Default number of results to return
            min_confidence_threshold: Threshold for low-confidence warning
            show_warnings: Whether to show low-confidence warnings
            normalization: Score normalization method ('min_max', 'z_score', 'none')
        """
        self.top_k = top_k or RANKING_CONFIG['top_k']
        self.min_confidence_threshold = min_confidence_threshold or RANKING_CONFIG['min_confidence_threshold']
        self.show_warnings = show_warnings if show_warnings is not None else RANKING_CONFIG['show_low_confidence_warning']
        self.normalization = normalization or RANKING_CONFIG['score_normalization']
    
    def normalize_scores(self, 
                        results: List[RetrievalResult],
                        method: str = None) -> List[Tuple[RetrievalResult, float]]:
        """
        Normalize scores to [0, 1] range.
        
        Args:
            results: List of retrieval results
            method: Normalization method
            
        Returns:
            List of (result, normalized_score) tuples
        """
        method = method or self.normalization
        
        if not results:
            return []
        
        scores = [r.score for r in results]
        
        if method == 'min_max':
            min_score = min(scores)
            max_score = max(scores)
            
            if max_score == min_score:
                normalized = [(r, 1.0) for r in results]
            else:
                normalized = [
                    (r, (r.score - min_score) / (max_score - min_score))
                    for r in results
                ]
        
        elif method == 'z_score':
            import statistics
            mean = statistics.mean(scores)
            std = statistics.stdev(scores) if len(scores) > 1 else 1.0
            
            if std == 0:
                normalized = [(r, 0.5) for r in results]
            else:
                # Convert z-scores to [0, 1] using sigmoid-like transformation
                normalized = [
                    (r, 1 / (1 + pow(2.718, -((r.score - mean) / std))))
                    for r in results
                ]
        
        else:  # 'none'
            # Just clip to [0, 1]
            normalized = [
                (r, max(0.0, min(1.0, r.score)))
                for r in results
            ]
        
        return normalized
    
    def get_confidence_level(self, matching_score: float) -> str:
        """
        Determine confidence level based on matching score.
        
        Args:
            matching_score: Normalized matching score [0, 1]
            
        Returns:
            Confidence level string
        """
        if matching_score >= self.CONFIDENCE_THRESHOLDS['high']:
            return 'high'
        elif matching_score >= self.CONFIDENCE_THRESHOLDS['medium']:
            return 'medium'
        else:
            return 'low'
    
    def generate_warning(self, matching_score: float) -> Optional[str]:
        """
        Generate low-confidence warning if applicable.
        
        Args:
            matching_score: Normalized matching score
            
        Returns:
            Warning message or None
        """
        if not self.show_warnings:
            return None
        
        if matching_score < self.min_confidence_threshold:
            return (
                f"⚠ Warning: Retrieved results may not be relevant. "
                f"Matching confidence is low (score: {matching_score:.2f}). "
                f"Consider rephrasing your query or checking translation quality."
            )
        
        return None
    
    def rank(self,
             results: List[RetrievalResult],
             top_k: int = None) -> List[RankedResult]:
        """
        Rank and score results.
        
        Args:
            results: List of retrieval results
            top_k: Number of results to return
            
        Returns:
            List of RankedResult objects
        """
        top_k = top_k or self.top_k
        
        if not results:
            return []
        
        # Sort by score (should already be sorted, but ensure)
        sorted_results = sorted(results, key=lambda r: r.score, reverse=True)
        
        # Normalize scores
        normalized = self.normalize_scores(sorted_results[:top_k])
        
        # Build ranked results
        ranked = []
        for i, (result, norm_score) in enumerate(normalized):
            confidence = self.get_confidence_level(norm_score)
            warning = self.generate_warning(norm_score) if i == 0 else None
            
            # Get component scores if available (for hybrid results)
            component_scores = {}
            if hasattr(result, 'component_scores'):
                component_scores = result.component_scores
            
            ranked.append(RankedResult(
                rank=i + 1,
                doc_id=result.doc_id,
                title=result.title,
                url=result.url,
                language=result.language,
                snippet=result.snippet,
                raw_score=result.score,
                matching_score=norm_score,
                confidence_level=confidence,
                warning=warning,
                component_scores=component_scores
            ))
        
        return ranked
    
    def rerank_by_diversity(self,
                            results: List[RankedResult],
                            language_diversity: float = 0.3) -> List[RankedResult]:
        """
        Rerank results to increase language diversity.
        
        Args:
            results: Ranked results
            language_diversity: Weight for diversity (0-1)
            
        Returns:
            Reranked results
        """
        if not results or language_diversity <= 0:
            return results
        
        # Separate by language
        bangla_results = [r for r in results if r.language == 'bangla']
        english_results = [r for r in results if r.language == 'english']
        
        # Interleave to increase diversity
        reranked = []
        bi, ei = 0, 0
        
        while bi < len(bangla_results) or ei < len(english_results):
            # Add from each language alternately
            if bi < len(bangla_results):
                reranked.append(bangla_results[bi])
                bi += 1
            if ei < len(english_results):
                reranked.append(english_results[ei])
                ei += 1
        
        # Update ranks
        for i, result in enumerate(reranked):
            result.rank = i + 1
        
        return reranked


class SearchEngine:
    """
    High-level search engine combining query processing, retrieval, and ranking.
    """
    
    def __init__(self, 
                 index,
                 retriever,
                 query_processor=None,
                 ranker=None):
        """
        Initialize search engine.
        
        Args:
            index: InvertedIndex
            retriever: Retriever instance (BM25, Hybrid, etc.)
            query_processor: QueryProcessor instance (optional)
            ranker: Ranker instance (optional)
        """
        self.index = index
        self.retriever = retriever
        self.query_processor = query_processor
        self.ranker = ranker or Ranker()
    
    def search(self,
               query: str,
               language: Optional[str] = None,
               top_k: int = 10) -> SearchResponse:
        """
        Execute a search query.
        
        Args:
            query: Search query
            language: Filter by language (optional)
            top_k: Number of results
            
        Returns:
            SearchResponse object
        """
        time_breakdown = {}
        warnings = []
        total_start = time.time()
        
        # Query processing
        query_info = {}
        if self.query_processor:
            proc_start = time.time()
            processed = self.query_processor.process(query)
            time_breakdown['query_processing_ms'] = (time.time() - proc_start) * 1000
            
            query_info = processed.to_dict()
            
            if processed.is_mixed_language:
                warnings.append("Query contains mixed languages (code-switching detected)")
        else:
            query_info = {'original_query': query, 'language': 'unknown'}
        
        # Retrieval
        retrieval_start = time.time()
        results = self.retriever.retrieve(query, language, top_k * 2)  # Get extra for ranking
        time_breakdown['retrieval_ms'] = (time.time() - retrieval_start) * 1000
        
        # Ranking
        ranking_start = time.time()
        ranked_results = self.ranker.rank(results, top_k)
        time_breakdown['ranking_ms'] = (time.time() - ranking_start) * 1000
        
        # Check for warnings in results
        if ranked_results and ranked_results[0].warning:
            warnings.append(ranked_results[0].warning)
        
        total_time = (time.time() - total_start) * 1000
        
        return SearchResponse(
            query=query,
            query_language=query_info.get('language', 'unknown'),
            results=ranked_results,
            total_results=len(ranked_results),
            execution_time_ms=total_time,
            time_breakdown=time_breakdown,
            warnings=warnings,
            query_info=query_info
        )
    
    def search_cross_lingual(self,
                             query: str,
                             top_k: int = 10) -> SearchResponse:
        """
        Cross-lingual search - retrieve from both languages.
        
        Args:
            query: Search query
            top_k: Number of results
            
        Returns:
            SearchResponse with results from both languages
        """
        return self.search(query, language=None, top_k=top_k)


def format_results_for_display(response: SearchResponse) -> str:
    """
    Format search response for console display.
    
    Args:
        response: SearchResponse object
        
    Returns:
        Formatted string for display
    """
    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"Query: {response.query}")
    lines.append(f"Language: {response.query_language}")
    lines.append(f"Total Results: {response.total_results}")
    lines.append(f"Execution Time: {response.execution_time_ms:.2f}ms")
    lines.append(f"{'='*60}\n")
    
    # Show warnings
    for warning in response.warnings:
        lines.append(f"⚠ {warning}\n")
    
    # Show results
    for result in response.results:
        confidence_emoji = {
            'high': '🟢',
            'medium': '🟡', 
            'low': '🔴'
        }.get(result.confidence_level, '⚪')
        
        lines.append(f"{result.rank}. {confidence_emoji} [{result.language.upper()}] {result.title}")
        lines.append(f"   Score: {result.matching_score:.3f} ({result.confidence_level})")
        lines.append(f"   URL: {result.url}")
        lines.append(f"   {result.snippet[:150]}...")
        lines.append("")
    
    # Show timing breakdown
    if response.time_breakdown:
        lines.append("\nTiming Breakdown:")
        for component, time_ms in response.time_breakdown.items():
            lines.append(f"  - {component}: {time_ms:.2f}ms")
    
    return '\n'.join(lines)
