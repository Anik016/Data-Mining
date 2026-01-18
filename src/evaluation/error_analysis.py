"""
Error Analysis - Framework for analyzing retrieval failures and successes
"""

import json
import logging
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from pathlib import Path
from collections import defaultdict
from enum import Enum

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import RESULTS_DIR

logger = logging.getLogger(__name__)


class ErrorCategory(Enum):
    """Categories of retrieval errors."""
    TRANSLATION_FAILURE = "translation_failure"
    NE_MISMATCH = "named_entity_mismatch"
    SEMANTIC_VS_LEXICAL = "semantic_vs_lexical"
    CROSS_SCRIPT = "cross_script_ambiguity"
    CODE_SWITCHING = "code_switching"
    VOCABULARY_MISMATCH = "vocabulary_mismatch"
    LOW_CONFIDENCE = "low_confidence"
    FALSE_POSITIVE = "false_positive"
    FALSE_NEGATIVE = "false_negative"


@dataclass
class ErrorCase:
    """A single error case for analysis."""
    case_id: str
    category: ErrorCategory
    query: str
    query_language: str
    expected_docs: List[str]
    retrieved_docs: List[str]
    description: str
    analysis: str
    success: bool = False
    details: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'case_id': self.case_id,
            'category': self.category.value,
            'query': self.query,
            'query_language': self.query_language,
            'expected_docs': self.expected_docs,
            'retrieved_docs': self.retrieved_docs,
            'description': self.description,
            'analysis': self.analysis,
            'success': self.success,
            'details': self.details,
        }


@dataclass
class AnalysisReport:
    """Complete error analysis report."""
    total_cases: int
    success_count: int
    failure_count: int
    cases_by_category: Dict[str, int]
    success_rate: float
    cases: List[ErrorCase]
    insights: List[str]
    recommendations: List[str]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'summary': {
                'total_cases': self.total_cases,
                'success_count': self.success_count,
                'failure_count': self.failure_count,
                'success_rate': self.success_rate,
            },
            'cases_by_category': self.cases_by_category,
            'cases': [c.to_dict() for c in self.cases],
            'insights': self.insights,
            'recommendations': self.recommendations,
        }


class ErrorAnalyzer:
    """
    Framework for analyzing retrieval errors and successes.
    
    Analyzes:
    - Translation failures
    - Named entity mismatches
    - Semantic vs lexical wins
    - Cross-script ambiguities
    - Code-switching issues
    """
    
    def __init__(self):
        """Initialize error analyzer."""
        self.cases: List[ErrorCase] = []
        self.case_counter = 0
    
    def add_case(self,
                 category: ErrorCategory,
                 query: str,
                 query_language: str,
                 expected_docs: List[str],
                 retrieved_docs: List[str],
                 description: str,
                 analysis: str,
                 success: bool = False,
                 details: Dict[str, Any] = None) -> str:
        """
        Add an error/success case for analysis.
        
        Args:
            category: Error category
            query: Query text
            query_language: Query language
            expected_docs: Expected relevant documents
            retrieved_docs: Actually retrieved documents
            description: Brief description of the case
            analysis: Detailed analysis
            success: Whether this was a success case
            details: Additional details
            
        Returns:
            Case ID
        """
        self.case_counter += 1
        case_id = f"case_{self.case_counter:04d}"
        
        case = ErrorCase(
            case_id=case_id,
            category=category,
            query=query,
            query_language=query_language,
            expected_docs=expected_docs,
            retrieved_docs=retrieved_docs,
            description=description,
            analysis=analysis,
            success=success,
            details=details or {}
        )
        
        self.cases.append(case)
        return case_id
    
    def analyze_translation_failure(self,
                                    query: str,
                                    original_lang: str,
                                    translated_query: str,
                                    expected_docs: List[str],
                                    retrieved_docs: List[str],
                                    translation_error: str) -> str:
        """
        Analyze a translation failure case.
        
        Example: Query "চেয়ার" (chair) mistranslated to "Chairman"
        
        Args:
            query: Original query
            original_lang: Original language
            translated_query: Translated query
            expected_docs: Expected relevant documents
            retrieved_docs: Actually retrieved documents
            translation_error: Description of translation error
            
        Returns:
            Case ID
        """
        description = f"Translation failure: '{query}' translated to '{translated_query}'"
        analysis = (
            f"The query '{query}' was incorrectly translated to '{translated_query}'. "
            f"Translation error: {translation_error}. "
            f"This led to retrieving documents about the wrong concept."
        )
        
        return self.add_case(
            category=ErrorCategory.TRANSLATION_FAILURE,
            query=query,
            query_language=original_lang,
            expected_docs=expected_docs,
            retrieved_docs=retrieved_docs,
            description=description,
            analysis=analysis,
            success=False,
            details={
                'translated_query': translated_query,
                'translation_error': translation_error,
            }
        )
    
    def analyze_ne_mismatch(self,
                           query: str,
                           query_language: str,
                           entity_original: str,
                           entity_expected: str,
                           entity_found: str,
                           expected_docs: List[str],
                           retrieved_docs: List[str]) -> str:
        """
        Analyze a named entity mismatch case.
        
        Example: Query mentions "ঢাকা" but documents use "Dhaka" in English
        
        Args:
            query: Query text
            query_language: Query language
            entity_original: Entity as it appears in query
            entity_expected: Expected entity form in documents
            entity_found: What was actually matched
            expected_docs: Expected documents
            retrieved_docs: Retrieved documents
            
        Returns:
            Case ID
        """
        description = f"NE mismatch: '{entity_original}' not matched to '{entity_expected}'"
        analysis = (
            f"The named entity '{entity_original}' in the query was not properly mapped to "
            f"its cross-lingual equivalent '{entity_expected}'. "
            f"The system matched '{entity_found}' instead, leading to missed relevant documents."
        )
        
        return self.add_case(
            category=ErrorCategory.NE_MISMATCH,
            query=query,
            query_language=query_language,
            expected_docs=expected_docs,
            retrieved_docs=retrieved_docs,
            description=description,
            analysis=analysis,
            success=False,
            details={
                'entity_original': entity_original,
                'entity_expected': entity_expected,
                'entity_found': entity_found,
            }
        )
    
    def analyze_semantic_vs_lexical(self,
                                    query: str,
                                    query_language: str,
                                    lexical_results: List[str],
                                    semantic_results: List[str],
                                    expected_docs: List[str],
                                    winner: str) -> str:
        """
        Analyze semantic vs lexical retrieval differences.
        
        Example: Query "শিক্ষা" (education), BM25 returns 0, 
                 but embeddings find relevant "স্কুল" (school) document
        
        Args:
            query: Query text
            query_language: Query language
            lexical_results: Documents from lexical retrieval
            semantic_results: Documents from semantic retrieval
            expected_docs: Expected relevant documents
            winner: Which method performed better ('lexical' or 'semantic')
            
        Returns:
            Case ID
        """
        success = len(set(semantic_results if winner == 'semantic' else lexical_results) & set(expected_docs)) > 0
        
        description = f"Semantic vs Lexical: {winner} method performed better"
        analysis = (
            f"For query '{query}', the {winner} retrieval method found more relevant documents. "
            f"Lexical found {len(set(lexical_results) & set(expected_docs))} relevant docs, "
            f"Semantic found {len(set(semantic_results) & set(expected_docs))} relevant docs. "
            f"This demonstrates the {'advantage of semantic understanding' if winner == 'semantic' else 'importance of exact matching'}."
        )
        
        return self.add_case(
            category=ErrorCategory.SEMANTIC_VS_LEXICAL,
            query=query,
            query_language=query_language,
            expected_docs=expected_docs,
            retrieved_docs=semantic_results if winner == 'semantic' else lexical_results,
            description=description,
            analysis=analysis,
            success=success,
            details={
                'lexical_results': lexical_results,
                'semantic_results': semantic_results,
                'winner': winner,
            }
        )
    
    def analyze_cross_script(self,
                            query: str,
                            query_language: str,
                            script_variants: List[str],
                            matched_variant: Optional[str],
                            expected_docs: List[str],
                            retrieved_docs: List[str]) -> str:
        """
        Analyze cross-script ambiguity.
        
        Example: "Bangladesh" could be "বাংলাদেশ" or "Bangla Desh"
        
        Args:
            query: Query text
            query_language: Query language
            script_variants: All possible script variants
            matched_variant: Which variant was matched
            expected_docs: Expected documents
            retrieved_docs: Retrieved documents
            
        Returns:
            Case ID
        """
        success = len(set(retrieved_docs) & set(expected_docs)) > 0
        
        description = f"Cross-script: '{query}' has variants {script_variants}"
        analysis = (
            f"The query '{query}' can be written in multiple scripts: {script_variants}. "
            f"The system matched the variant '{matched_variant}'. "
            f"{'This successfully found relevant documents.' if success else 'Some variants were missed, leading to incomplete retrieval.'}"
        )
        
        return self.add_case(
            category=ErrorCategory.CROSS_SCRIPT,
            query=query,
            query_language=query_language,
            expected_docs=expected_docs,
            retrieved_docs=retrieved_docs,
            description=description,
            analysis=analysis,
            success=success,
            details={
                'script_variants': script_variants,
                'matched_variant': matched_variant,
            }
        )
    
    def analyze_code_switching(self,
                               query: str,
                               bangla_parts: List[str],
                               english_parts: List[str],
                               expected_docs: List[str],
                               retrieved_docs: List[str],
                               handled_correctly: bool) -> str:
        """
        Analyze code-switching handling.
        
        Example: Query mixes Bangla and English words
        
        Args:
            query: Query with mixed languages
            bangla_parts: Bangla parts of query
            english_parts: English parts of query
            expected_docs: Expected documents
            retrieved_docs: Retrieved documents
            handled_correctly: Whether system handled it well
            
        Returns:
            Case ID
        """
        description = f"Code-switching: '{query}' mixes languages"
        analysis = (
            f"The query '{query}' contains both Bangla ({bangla_parts}) and English ({english_parts}) words. "
            f"The system {'successfully' if handled_correctly else 'failed to'} handle this mixed-language query. "
            f"{'Relevant documents were found.' if handled_correctly else 'The language mixing caused retrieval issues.'}"
        )
        
        return self.add_case(
            category=ErrorCategory.CODE_SWITCHING,
            query=query,
            query_language='mixed',
            expected_docs=expected_docs,
            retrieved_docs=retrieved_docs,
            description=description,
            analysis=analysis,
            success=handled_correctly,
            details={
                'bangla_parts': bangla_parts,
                'english_parts': english_parts,
            }
        )
    
    def generate_report(self) -> AnalysisReport:
        """
        Generate complete analysis report.
        
        Returns:
            AnalysisReport object
        """
        total = len(self.cases)
        successes = sum(1 for c in self.cases if c.success)
        failures = total - successes
        
        # Count by category
        category_counts = defaultdict(int)
        for case in self.cases:
            category_counts[case.category.value] += 1
        
        # Generate insights
        insights = self._generate_insights(category_counts, successes, total)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(category_counts)
        
        return AnalysisReport(
            total_cases=total,
            success_count=successes,
            failure_count=failures,
            cases_by_category=dict(category_counts),
            success_rate=successes / total if total > 0 else 0.0,
            cases=self.cases,
            insights=insights,
            recommendations=recommendations
        )
    
    def _generate_insights(self, 
                          category_counts: Dict[str, int],
                          successes: int,
                          total: int) -> List[str]:
        """Generate insights from analysis."""
        insights = []
        
        if total > 0:
            success_rate = successes / total * 100
            insights.append(f"Overall success rate: {success_rate:.1f}%")
        
        # Find most common error category
        if category_counts:
            most_common = max(category_counts, key=category_counts.get)
            insights.append(
                f"Most common issue: {most_common} ({category_counts[most_common]} cases)"
            )
        
        # Specific insights per category
        if category_counts.get(ErrorCategory.TRANSLATION_FAILURE.value, 0) > 0:
            insights.append(
                "Translation quality significantly impacts cross-lingual retrieval"
            )
        
        if category_counts.get(ErrorCategory.NE_MISMATCH.value, 0) > 0:
            insights.append(
                "Named entity mapping needs improvement for proper noun matching"
            )
        
        if category_counts.get(ErrorCategory.SEMANTIC_VS_LEXICAL.value, 0) > 0:
            insights.append(
                "Semantic retrieval helps when exact term matching fails"
            )
        
        return insights
    
    def _generate_recommendations(self, category_counts: Dict[str, int]) -> List[str]:
        """Generate recommendations based on error analysis."""
        recommendations = []
        
        if category_counts.get(ErrorCategory.TRANSLATION_FAILURE.value, 0) > 2:
            recommendations.append(
                "Consider using multiple translation backends with fallback"
            )
            recommendations.append(
                "Build domain-specific translation dictionaries"
            )
        
        if category_counts.get(ErrorCategory.NE_MISMATCH.value, 0) > 2:
            recommendations.append(
                "Expand named entity mapping dictionary"
            )
            recommendations.append(
                "Implement fuzzy matching for named entities"
            )
        
        if category_counts.get(ErrorCategory.CROSS_SCRIPT.value, 0) > 1:
            recommendations.append(
                "Add transliteration as a preprocessing step"
            )
        
        if category_counts.get(ErrorCategory.CODE_SWITCHING.value, 0) > 1:
            recommendations.append(
                "Implement language-aware tokenization for mixed queries"
            )
        
        return recommendations
    
    def save_report(self, path: Optional[str] = None):
        """
        Save analysis report to file.
        
        Args:
            path: Output path (optional)
        """
        if path is None:
            path = RESULTS_DIR / 'error_analysis_report.json'
        else:
            path = Path(path)
        
        path.parent.mkdir(parents=True, exist_ok=True)
        
        report = self.generate_report()
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved error analysis report to {path}")
    
    def print_summary(self):
        """Print summary of error analysis."""
        report = self.generate_report()
        
        print("\n" + "="*60)
        print("ERROR ANALYSIS SUMMARY")
        print("="*60)
        
        print(f"\nTotal Cases: {report.total_cases}")
        print(f"Successes: {report.success_count}")
        print(f"Failures: {report.failure_count}")
        print(f"Success Rate: {report.success_rate*100:.1f}%")
        
        print("\nCases by Category:")
        for category, count in report.cases_by_category.items():
            print(f"  - {category}: {count}")
        
        print("\nKey Insights:")
        for insight in report.insights:
            print(f"  • {insight}")
        
        print("\nRecommendations:")
        for rec in report.recommendations:
            print(f"  → {rec}")
        
        print("\n" + "="*60)
