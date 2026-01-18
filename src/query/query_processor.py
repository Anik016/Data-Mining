"""
Query Processor - Main query processing pipeline
"""

import time
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import QUERY_CONFIG

from .language_detector import LanguageDetector
from .translator import QueryTranslator, TransliterationHandler
from .query_expander import QueryExpander
from .ne_mapper import NamedEntityMapper

logger = logging.getLogger(__name__)


@dataclass
class ProcessedQuery:
    """Processed query with all transformations."""
    original_query: str
    language: str
    normalized_query: str
    translated_query: Optional[str] = None
    expanded_terms: List[str] = field(default_factory=list)
    named_entities: List[Dict] = field(default_factory=list)
    transliterations: List[str] = field(default_factory=list)
    processing_time_ms: float = 0.0
    is_mixed_language: bool = False
    
    # All query variants for retrieval
    query_variants: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'original_query': self.original_query,
            'language': self.language,
            'normalized_query': self.normalized_query,
            'translated_query': self.translated_query,
            'expanded_terms': self.expanded_terms,
            'named_entities': self.named_entities,
            'transliterations': self.transliterations,
            'processing_time_ms': self.processing_time_ms,
            'is_mixed_language': self.is_mixed_language,
            'query_variants': self.query_variants,
        }


class QueryProcessor:
    """
    Main query processing pipeline for CLIR.
    
    Pipeline:
    1. Language Detection
    2. Normalization
    3. Translation
    4. Query Expansion
    5. Named Entity Mapping
    6. Transliteration (for cross-script matching)
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize query processor.
        
        Args:
            config: Optional configuration override
        """
        self.config = config or QUERY_CONFIG
        
        # Initialize components
        self.language_detector = LanguageDetector()
        self.translator = QueryTranslator(
            backend=self.config.get('translation_service', 'google')
        )
        self.query_expander = QueryExpander(
            max_expansions=self.config.get('max_expansion_terms', 5)
        )
        self.ne_mapper = NamedEntityMapper()
        self.transliterator = TransliterationHandler()
    
    def process(self, query: str, 
                target_languages: Optional[List[str]] = None) -> ProcessedQuery:
        """
        Process a query through the full pipeline.
        
        Args:
            query: Raw query string
            target_languages: Languages to retrieve from (default: both)
            
        Returns:
            ProcessedQuery object with all transformations
        """
        start_time = time.time()
        
        if target_languages is None:
            target_languages = ['bangla', 'english']
        
        # Step 1: Language Detection
        detected_lang, confidence = self.language_detector.detect_with_confidence(query)
        is_mixed = self.language_detector.is_mixed_language(query)
        
        logger.info(f"Detected language: {detected_lang} (confidence: {confidence:.2f})")
        
        # Step 2: Normalization
        normalized = self._normalize(query)
        
        # Step 3: Translation (if enabled)
        translated = None
        if self.config.get('enable_translation', True):
            target_lang = 'english' if detected_lang == 'bangla' else 'bangla'
            if target_lang in target_languages:
                translated = self.translator.translate(
                    normalized, 
                    detected_lang, 
                    target_lang
                )
                logger.info(f"Translated query: {translated}")
        
        # Step 4: Query Expansion (if enabled)
        expanded_terms = []
        if self.config.get('enable_query_expansion', True):
            expansion_result = self.query_expander.expand_with_variants(
                normalized, 
                detected_lang
            )
            expanded_terms = expansion_result['synonyms'] + expansion_result['variants']
        
        # Step 5: Named Entity Mapping (if enabled)
        named_entities = []
        if self.config.get('enable_ne_mapping', True):
            ne_result = self.ne_mapper.expand_query_with_entities(
                normalized, 
                detected_lang
            )
            named_entities = ne_result['entities']
        
        # Step 6: Transliteration
        transliterations = []
        if detected_lang == 'bangla':
            transliterations = self.transliterator.get_transliteration_variants(
                normalized, 
                detected_lang
            )
        
        # Build query variants for retrieval
        query_variants = self._build_query_variants(
            normalized,
            translated,
            expanded_terms,
            named_entities,
            transliterations
        )
        
        processing_time = (time.time() - start_time) * 1000
        
        return ProcessedQuery(
            original_query=query,
            language=detected_lang,
            normalized_query=normalized,
            translated_query=translated,
            expanded_terms=expanded_terms,
            named_entities=named_entities,
            transliterations=transliterations,
            processing_time_ms=processing_time,
            is_mixed_language=is_mixed,
            query_variants=query_variants
        )
    
    def _normalize(self, query: str) -> str:
        """
        Normalize query text.
        
        Args:
            query: Raw query
            
        Returns:
            Normalized query
        """
        # Lowercase
        normalized = query.lower()
        
        # Remove extra whitespace
        normalized = ' '.join(normalized.split())
        
        # Strip
        normalized = normalized.strip()
        
        return normalized
    
    def _build_query_variants(self,
                              normalized: str,
                              translated: Optional[str],
                              expanded_terms: List[str],
                              named_entities: List[Dict],
                              transliterations: List[str]) -> List[str]:
        """
        Build all query variants for retrieval.
        
        Returns:
            List of query variants
        """
        variants = [normalized]
        
        # Add translated version
        if translated and translated not in variants:
            variants.append(translated)
        
        # Add NE-mapped variants
        for ne in named_entities:
            if ne.get('mapped'):
                mapped_query = normalized.replace(
                    ne['original'].lower(), 
                    ne['mapped']
                )
                if mapped_query not in variants:
                    variants.append(mapped_query)
        
        # Add transliterations
        for translit in transliterations:
            if translit and translit not in variants:
                variants.append(translit)
        
        # Add expanded queries (limited)
        for term in expanded_terms[:3]:
            expanded = f"{normalized} {term}"
            if expanded not in variants:
                variants.append(expanded)
        
        return variants
    
    def process_batch(self, queries: List[str]) -> List[ProcessedQuery]:
        """
        Process multiple queries.
        
        Args:
            queries: List of query strings
            
        Returns:
            List of ProcessedQuery objects
        """
        return [self.process(query) for query in queries]
    
    def get_pipeline_info(self) -> Dict[str, Any]:
        """Get information about the processing pipeline."""
        return {
            'language_detection': True,
            'translation': self.config.get('enable_translation', True),
            'translation_backend': self.config.get('translation_service', 'google'),
            'query_expansion': self.config.get('enable_query_expansion', True),
            'max_expansion_terms': self.config.get('max_expansion_terms', 5),
            'ne_mapping': self.config.get('enable_ne_mapping', True),
            'transliteration': True,
        }


def process_query_for_retrieval(query: str) -> Dict[str, Any]:
    """
    Convenience function to process a query and get retrieval-ready output.
    
    Args:
        query: Raw query string
        
    Returns:
        Dictionary with processed query information
    """
    processor = QueryProcessor()
    result = processor.process(query)
    return result.to_dict()
