"""
IR Metrics - Standard information retrieval evaluation metrics
"""

import math
import csv
import json
import logging
from typing import List, Dict, Optional, Any, Tuple, Set
from dataclasses import dataclass, field
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import EVALUATION_CONFIG, QUERIES_DIR

logger = logging.getLogger(__name__)


def precision_at_k(retrieved: List[str], 
                   relevant: Set[str], 
                   k: int) -> float:
    """
    Calculate Precision@K.
    
    Precision@K = (# relevant docs in top K) / K
    
    Args:
        retrieved: Ordered list of retrieved document IDs
        relevant: Set of relevant document IDs
        k: Cutoff value
        
    Returns:
        Precision@K score
    """
    if k <= 0:
        return 0.0
    
    top_k = retrieved[:k]
    relevant_in_top_k = sum(1 for doc in top_k if doc in relevant)
    
    return relevant_in_top_k / k


def recall_at_k(retrieved: List[str],
                relevant: Set[str],
                k: int) -> float:
    """
    Calculate Recall@K.
    
    Recall@K = (# relevant docs in top K) / (total # relevant docs)
    
    Args:
        retrieved: Ordered list of retrieved document IDs
        relevant: Set of relevant document IDs
        k: Cutoff value
        
    Returns:
        Recall@K score
    """
    if len(relevant) == 0:
        return 0.0
    
    top_k = retrieved[:k]
    relevant_in_top_k = sum(1 for doc in top_k if doc in relevant)
    
    return relevant_in_top_k / len(relevant)


def dcg_at_k(relevance_scores: List[float], k: int) -> float:
    """
    Calculate Discounted Cumulative Gain at K.
    
    DCG@K = Σ (2^rel_i - 1) / log2(i + 1) for i in 1..K
    
    Args:
        relevance_scores: List of relevance scores (in retrieval order)
        k: Cutoff value
        
    Returns:
        DCG@K score
    """
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        # Position is 1-indexed
        position = i + 1
        # DCG formula with logarithmic discount
        dcg += (pow(2, rel) - 1) / math.log2(position + 1)
    
    return dcg


def ndcg_at_k(retrieved: List[str],
              relevance_judgments: Dict[str, float],
              k: int) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain at K.
    
    nDCG@K = DCG@K / IDCG@K
    
    Args:
        retrieved: Ordered list of retrieved document IDs
        relevance_judgments: Dictionary of doc_id -> relevance score
        k: Cutoff value
        
    Returns:
        nDCG@K score
    """
    # Get relevance scores for retrieved documents
    retrieved_scores = [
        relevance_judgments.get(doc, 0.0) 
        for doc in retrieved[:k]
    ]
    
    # Calculate DCG
    dcg = dcg_at_k(retrieved_scores, k)
    
    # Calculate IDCG (ideal DCG with perfect ranking)
    ideal_scores = sorted(relevance_judgments.values(), reverse=True)[:k]
    idcg = dcg_at_k(ideal_scores, k)
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def mean_reciprocal_rank(queries_results: List[Tuple[List[str], Set[str]]]) -> float:
    """
    Calculate Mean Reciprocal Rank across multiple queries.
    
    MRR = (1/|Q|) * Σ (1 / rank_i) for each query
    
    Args:
        queries_results: List of (retrieved_docs, relevant_docs) tuples
        
    Returns:
        MRR score
    """
    if not queries_results:
        return 0.0
    
    reciprocal_ranks = []
    
    for retrieved, relevant in queries_results:
        # Find rank of first relevant document
        rr = 0.0
        for i, doc in enumerate(retrieved):
            if doc in relevant:
                rr = 1.0 / (i + 1)
                break
        reciprocal_ranks.append(rr)
    
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def reciprocal_rank(retrieved: List[str], relevant: Set[str]) -> float:
    """
    Calculate Reciprocal Rank for a single query.
    
    RR = 1 / rank of first relevant document
    
    Args:
        retrieved: Ordered list of retrieved document IDs
        relevant: Set of relevant document IDs
        
    Returns:
        Reciprocal Rank score
    """
    for i, doc in enumerate(retrieved):
        if doc in relevant:
            return 1.0 / (i + 1)
    return 0.0


def average_precision(retrieved: List[str], relevant: Set[str]) -> float:
    """
    Calculate Average Precision for a single query.
    
    AP = (1/R) * Σ (P@k * rel(k)) for k in 1..n
    
    Args:
        retrieved: Ordered list of retrieved document IDs
        relevant: Set of relevant document IDs
        
    Returns:
        Average Precision score
    """
    if len(relevant) == 0:
        return 0.0
    
    precision_sum = 0.0
    relevant_count = 0
    
    for i, doc in enumerate(retrieved):
        if doc in relevant:
            relevant_count += 1
            precision_sum += relevant_count / (i + 1)
    
    return precision_sum / len(relevant)


@dataclass
class QueryEvaluation:
    """Evaluation results for a single query."""
    query_id: str
    query_text: str
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k: Dict[int, float] = field(default_factory=dict)
    ndcg_at_k: Dict[int, float] = field(default_factory=dict)
    reciprocal_rank: float = 0.0
    average_precision: float = 0.0
    num_relevant: int = 0
    num_retrieved: int = 0
    relevant_retrieved: int = 0


@dataclass
class EvaluationReport:
    """Complete evaluation report across queries."""
    num_queries: int
    avg_precision_at_k: Dict[int, float]
    avg_recall_at_k: Dict[int, float]
    avg_ndcg_at_k: Dict[int, float]
    mrr: float
    map_score: float  # Mean Average Precision
    query_evaluations: List[QueryEvaluation]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'num_queries': self.num_queries,
            'avg_precision_at_k': self.avg_precision_at_k,
            'avg_recall_at_k': self.avg_recall_at_k,
            'avg_ndcg_at_k': self.avg_ndcg_at_k,
            'mrr': self.mrr,
            'map': self.map_score,
        }


class IRMetrics:
    """
    IR evaluation metrics calculator.
    Loads relevance judgments and computes metrics for retrieval results.
    """
    
    def __init__(self, k_values: List[int] = None):
        """
        Initialize IR metrics calculator.
        
        Args:
            k_values: List of K values for P@K, R@K, nDCG@K
        """
        self.k_values = k_values or EVALUATION_CONFIG['k_values']
        self.relevance_judgments: Dict[str, Dict[str, float]] = {}
        
    def load_judgments_from_csv(self, csv_path: str) -> int:
        """
        Load relevance judgments from CSV file.
        
        Expected CSV format:
        query,doc_url,language,relevant,annotator
        
        Args:
            csv_path: Path to CSV file
            
        Returns:
            Number of judgments loaded
        """
        judgments_count = 0
        
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                query = row['query'].strip()
                doc_id = row.get('doc_id', row.get('doc_url', '')).strip()
                relevant = row.get('relevant', 'no').lower() in ['yes', 'true', '1']
                
                # Optional graded relevance
                relevance_score = float(row.get('relevance_score', 1.0 if relevant else 0.0))
                
                if query not in self.relevance_judgments:
                    self.relevance_judgments[query] = {}
                
                self.relevance_judgments[query][doc_id] = relevance_score
                judgments_count += 1
        
        logger.info(f"Loaded {judgments_count} relevance judgments for {len(self.relevance_judgments)} queries")
        return judgments_count
    
    def load_judgments_from_dict(self, judgments: Dict[str, Dict[str, float]]):
        """
        Load relevance judgments from dictionary.
        
        Args:
            judgments: Dict of query -> {doc_id: relevance_score}
        """
        self.relevance_judgments = judgments
    
    def get_relevant_docs(self, query: str, threshold: float = 0.5) -> Set[str]:
        """
        Get set of relevant documents for a query.
        
        Args:
            query: Query text
            threshold: Minimum relevance score for binary relevance
            
        Returns:
            Set of relevant document IDs
        """
        if query not in self.relevance_judgments:
            return set()
        
        return {
            doc_id for doc_id, score in self.relevance_judgments[query].items()
            if score >= threshold
        }
    
    def evaluate_query(self,
                       query: str,
                       retrieved_docs: List[str]) -> QueryEvaluation:
        """
        Evaluate retrieval results for a single query.
        
        Args:
            query: Query text
            retrieved_docs: Ordered list of retrieved document IDs
            
        Returns:
            QueryEvaluation object
        """
        relevant = self.get_relevant_docs(query)
        judgments = self.relevance_judgments.get(query, {})
        
        eval_result = QueryEvaluation(
            query_id=str(hash(query))[:8],
            query_text=query,
            num_relevant=len(relevant),
            num_retrieved=len(retrieved_docs),
            relevant_retrieved=len(set(retrieved_docs) & relevant)
        )
        
        # Calculate metrics at each K
        for k in self.k_values:
            eval_result.precision_at_k[k] = precision_at_k(retrieved_docs, relevant, k)
            eval_result.recall_at_k[k] = recall_at_k(retrieved_docs, relevant, k)
            eval_result.ndcg_at_k[k] = ndcg_at_k(retrieved_docs, judgments, k)
        
        # Calculate RR and AP
        eval_result.reciprocal_rank = reciprocal_rank(retrieved_docs, relevant)
        eval_result.average_precision = average_precision(retrieved_docs, relevant)
        
        return eval_result
    
    def evaluate_batch(self,
                       queries_results: Dict[str, List[str]]) -> EvaluationReport:
        """
        Evaluate multiple queries.
        
        Args:
            queries_results: Dict of query -> retrieved_docs list
            
        Returns:
            EvaluationReport object
        """
        query_evals = []
        
        for query, retrieved in queries_results.items():
            query_eval = self.evaluate_query(query, retrieved)
            query_evals.append(query_eval)
        
        # Aggregate metrics
        num_queries = len(query_evals)
        
        avg_precision = {k: 0.0 for k in self.k_values}
        avg_recall = {k: 0.0 for k in self.k_values}
        avg_ndcg = {k: 0.0 for k in self.k_values}
        
        for qe in query_evals:
            for k in self.k_values:
                avg_precision[k] += qe.precision_at_k.get(k, 0.0)
                avg_recall[k] += qe.recall_at_k.get(k, 0.0)
                avg_ndcg[k] += qe.ndcg_at_k.get(k, 0.0)
        
        if num_queries > 0:
            avg_precision = {k: v / num_queries for k, v in avg_precision.items()}
            avg_recall = {k: v / num_queries for k, v in avg_recall.items()}
            avg_ndcg = {k: v / num_queries for k, v in avg_ndcg.items()}
        
        # MRR
        mrr = sum(qe.reciprocal_rank for qe in query_evals) / max(num_queries, 1)
        
        # MAP
        map_score = sum(qe.average_precision for qe in query_evals) / max(num_queries, 1)
        
        return EvaluationReport(
            num_queries=num_queries,
            avg_precision_at_k=avg_precision,
            avg_recall_at_k=avg_recall,
            avg_ndcg_at_k=avg_ndcg,
            mrr=mrr,
            map_score=map_score,
            query_evaluations=query_evals
        )
    
    def compare_retrievers(self,
                           retrievers_results: Dict[str, Dict[str, List[str]]]) -> Dict[str, Any]:
        """
        Compare multiple retrievers.
        
        Args:
            retrievers_results: Dict of retriever_name -> queries_results
            
        Returns:
            Comparison report
        """
        comparison = {}
        
        for retriever_name, queries_results in retrievers_results.items():
            report = self.evaluate_batch(queries_results)
            comparison[retriever_name] = report.to_dict()
        
        return comparison
    
    def save_evaluation_report(self, 
                               report: EvaluationReport, 
                               path: Optional[str] = None):
        """
        Save evaluation report to file.
        
        Args:
            report: EvaluationReport object
            path: Output path (optional)
        """
        if path is None:
            path = QUERIES_DIR / 'evaluation_report.json'
        else:
            path = Path(path)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, indent=2)
        
        logger.info(f"Saved evaluation report to {path}")


def create_sample_judgments_csv(output_path: Optional[str] = None):
    """
    Create a sample relevance judgments CSV file.
    
    Args:
        output_path: Path to create file
    """
    if output_path is None:
        output_path = QUERIES_DIR / 'labeled_queries.csv'
    else:
        output_path = Path(output_path)
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    sample_data = [
        ['query', 'doc_id', 'doc_url', 'language', 'relevant', 'relevance_score', 'annotator'],
        ['bangladesh cricket', 'doc_001', 'https://example.com/news/1', 'english', 'yes', '1.0', 'annotator1'],
        ['bangladesh cricket', 'doc_002', 'https://example.com/news/2', 'english', 'yes', '0.8', 'annotator1'],
        ['bangladesh cricket', 'doc_003', 'https://example.com/news/3', 'english', 'no', '0.0', 'annotator1'],
        ['বাংলাদেশ ক্রিকেট', 'doc_004', 'https://example.com/news/4', 'bangla', 'yes', '1.0', 'annotator1'],
        ['education policy', 'doc_005', 'https://example.com/news/5', 'english', 'yes', '1.0', 'annotator2'],
        ['শিক্ষা নীতি', 'doc_006', 'https://example.com/news/6', 'bangla', 'yes', '1.0', 'annotator2'],
    ]
    
    with open(output_path, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerows(sample_data)
    
    logger.info(f"Created sample judgments CSV at {output_path}")
    return str(output_path)
