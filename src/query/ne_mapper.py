"""
Named Entity Mapper - Map named entities across languages
"""

import re
import json
import logging
from typing import List, Dict, Optional, Tuple, Set
from pathlib import Path
from dataclasses import dataclass

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import COMMON_NE_MAPPINGS, DATA_DIR, NE_CONFIG

logger = logging.getLogger(__name__)


@dataclass
class NamedEntity:
    """Named entity with cross-lingual mapping."""
    text: str
    entity_type: str
    language: str
    mapped_text: Optional[str] = None
    mapped_language: Optional[str] = None
    confidence: float = 1.0


class NamedEntityMapper:
    """
    Extract and map named entities across Bangla and English.
    Handles person names, locations, organizations, etc.
    """
    
    # Entity types to extract
    ENTITY_TYPES = ['PERSON', 'ORG', 'GPE', 'LOC', 'EVENT', 'DATE', 'NORP']
    
    def __init__(self, use_spacy: bool = True):
        """
        Initialize NE mapper.
        
        Args:
            use_spacy: Whether to use spaCy for NER
        """
        self.use_spacy = use_spacy
        self.nlp_en = None
        self.nlp_bn = None
        
        # Load static mappings
        self.en_to_bn = COMMON_NE_MAPPINGS.copy()
        self.bn_to_en = {v: k for k, v in COMMON_NE_MAPPINGS.items()}
        
        # Load additional mappings from file
        self._load_custom_mappings()
        
        # Initialize NER models
        if use_spacy:
            self._init_spacy()
    
    def _init_spacy(self):
        """Initialize spaCy NER models."""
        try:
            import spacy
            self.nlp_en = spacy.load('en_core_web_sm')
            logger.info("Loaded spaCy English model")
        except (ImportError, OSError) as e:
            logger.warning(f"Could not load spaCy English model: {e}")
            self.use_spacy = False
    
    def _load_custom_mappings(self):
        """Load custom NE mappings from file."""
        mapping_file = DATA_DIR / 'ne_mapping.json'
        
        if mapping_file.exists():
            with open(mapping_file, 'r', encoding='utf-8') as f:
                custom_mappings = json.load(f)
            
            self.en_to_bn.update(custom_mappings.get('en_to_bn', {}))
            self.bn_to_en.update(custom_mappings.get('bn_to_en', {}))
    
    def save_mappings(self):
        """Save NE mappings to file."""
        mapping_file = DATA_DIR / 'ne_mapping.json'
        
        with open(mapping_file, 'w', encoding='utf-8') as f:
            json.dump({
                'en_to_bn': self.en_to_bn,
                'bn_to_en': self.bn_to_en
            }, f, ensure_ascii=False, indent=2)
    
    def extract_entities(self, text: str, language: str) -> List[NamedEntity]:
        """
        Extract named entities from text.
        
        Args:
            text: Input text
            language: Text language ('bangla' or 'english')
            
        Returns:
            List of NamedEntity objects
        """
        entities = []
        
        if language == 'english' and self.use_spacy and self.nlp_en:
            entities = self._extract_spacy(text)
        else:
            # Fallback to pattern-based extraction
            entities = self._extract_pattern_based(text, language)
        
        # Map entities to other language
        for entity in entities:
            mapped = self.map_entity(entity.text, language)
            if mapped:
                entity.mapped_text = mapped
                entity.mapped_language = 'bangla' if language == 'english' else 'english'
        
        return entities
    
    def _extract_spacy(self, text: str) -> List[NamedEntity]:
        """Extract entities using spaCy."""
        doc = self.nlp_en(text)
        entities = []
        
        for ent in doc.ents:
            if ent.label_ in self.ENTITY_TYPES:
                entities.append(NamedEntity(
                    text=ent.text,
                    entity_type=ent.label_,
                    language='english'
                ))
        
        return entities
    
    def _extract_pattern_based(self, text: str, language: str) -> List[NamedEntity]:
        """Extract entities using pattern matching."""
        entities = []
        
        # Capitalize words (potential NEs in English)
        if language == 'english':
            # Pattern for capitalized word sequences
            pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
            matches = re.findall(pattern, text)
            
            for match in matches:
                # Check if it's a known entity
                if match in self.en_to_bn:
                    entities.append(NamedEntity(
                        text=match,
                        entity_type='UNKNOWN',
                        language='english'
                    ))
        else:
            # For Bangla, check against known entities
            for bn_entity in self.bn_to_en.keys():
                if bn_entity in text:
                    entities.append(NamedEntity(
                        text=bn_entity,
                        entity_type='UNKNOWN',
                        language='bangla'
                    ))
        
        return entities
    
    def map_entity(self, entity: str, source_lang: str) -> Optional[str]:
        """
        Map an entity to the other language.
        
        Args:
            entity: Entity text
            source_lang: Source language
            
        Returns:
            Mapped entity text or None
        """
        if source_lang == 'english':
            # Try exact match
            if entity in self.en_to_bn:
                return self.en_to_bn[entity]
            # Try lowercase
            if entity.lower() in self.en_to_bn:
                return self.en_to_bn[entity.lower()]
            # Try title case
            if entity.title() in self.en_to_bn:
                return self.en_to_bn[entity.title()]
        else:
            if entity in self.bn_to_en:
                return self.bn_to_en[entity]
        
        return None
    
    def expand_query_with_entities(self, query: str, language: str) -> Dict[str, any]:
        """
        Expand a query with entity mappings.
        
        Args:
            query: Original query
            language: Query language
            
        Returns:
            Dictionary with original query, entities, and expanded versions
        """
        entities = self.extract_entities(query, language)
        
        # Create expanded queries
        expanded_queries = [query]
        mapped_entities = []
        
        for entity in entities:
            if entity.mapped_text:
                mapped_entities.append({
                    'original': entity.text,
                    'mapped': entity.mapped_text,
                    'type': entity.entity_type
                })
                
                # Create a query with the mapped entity
                expanded_query = query.replace(entity.text, entity.mapped_text)
                if expanded_query not in expanded_queries:
                    expanded_queries.append(expanded_query)
        
        return {
            'original_query': query,
            'entities': mapped_entities,
            'expanded_queries': expanded_queries
        }
    
    def add_mapping(self, english: str, bangla: str, save: bool = True):
        """
        Add a new entity mapping.
        
        Args:
            english: English entity text
            bangla: Bangla entity text
            save: Whether to save to file
        """
        self.en_to_bn[english] = bangla
        self.bn_to_en[bangla] = english
        
        if save:
            self.save_mappings()
    
    def get_all_mappings(self) -> Dict[str, str]:
        """Get all English to Bangla mappings."""
        return self.en_to_bn.copy()
    
    def find_similar_entities(self, query: str, language: str, 
                              threshold: float = 0.8) -> List[Tuple[str, str, float]]:
        """
        Find similar entities using fuzzy matching.
        
        Args:
            query: Entity to search for
            language: Query language
            threshold: Minimum similarity threshold
            
        Returns:
            List of (matched_entity, mapped_entity, similarity) tuples
        """
        try:
            from fuzzywuzzy import fuzz
        except ImportError:
            return []
        
        results = []
        source_dict = self.en_to_bn if language == 'english' else self.bn_to_en
        
        for entity, mapped in source_dict.items():
            similarity = fuzz.ratio(query.lower(), entity.lower()) / 100
            if similarity >= threshold:
                results.append((entity, mapped, similarity))
        
        # Sort by similarity
        results.sort(key=lambda x: x[2], reverse=True)
        
        return results[:5]


# Extended Bangladesh-specific NE mappings
EXTENDED_MAPPINGS = {
    # Political figures
    "Prime Minister": "প্রধানমন্ত্রী",
    "President": "রাষ্ট্রপতি",
    "Minister": "মন্ত্রী",
    "MP": "সংসদ সদস্য",
    "Chief Justice": "প্রধান বিচারপতি",
    
    # Locations
    "Bangladesh": "বাংলাদেশ",
    "Dhaka": "ঢাকা",
    "Chittagong": "চট্টগ্রাম",
    "Sylhet": "সিলেট",
    "Rajshahi": "রাজশাহী",
    "Khulna": "খুলনা",
    "Barishal": "বরিশাল",
    "Rangpur": "রংপুর",
    "Mymensingh": "ময়মনসিংহ",
    "Comilla": "কুমিল্লা",
    "Gazipur": "গাজীপুর",
    "Narayanganj": "নারায়ণগঞ্জ",
    
    # Organizations
    "Parliament": "জাতীয় সংসদ",
    "Supreme Court": "সুপ্রিম কোর্ট",
    "High Court": "হাইকোর্ট",
    "Bangladesh Bank": "বাংলাদেশ ব্যাংক",
    "Dhaka University": "ঢাকা বিশ্ববিদ্যালয়",
    "BUET": "বুয়েট",
    
    # Common terms
    "Government": "সরকার",
    "Election": "নির্বাচন",
    "Cricket": "ক্রিকেট",
    "Football": "ফুটবল",
    "Education": "শিক্ষা",
    "Economy": "অর্থনীতি",
    "Health": "স্বাস্থ্য",
    "Development": "উন্নয়ন",
}
