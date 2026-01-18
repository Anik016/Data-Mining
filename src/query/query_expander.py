"""
Query Expander - Expand queries with synonyms and related terms
"""

import logging
from typing import List, Set, Dict, Optional
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import QUERY_CONFIG

logger = logging.getLogger(__name__)


class QueryExpander:
    """
    Expand queries with synonyms, morphological variants, and related terms.
    Supports both Bangla and English.
    """
    
    # Common English synonyms
    ENGLISH_SYNONYMS = {
        'government': ['administration', 'authority', 'regime', 'state'],
        'education': ['learning', 'schooling', 'training', 'academics'],
        'economy': ['financial', 'economic', 'business', 'trade', 'commerce'],
        'politics': ['political', 'government', 'policy', 'governance'],
        'health': ['medical', 'healthcare', 'wellness', 'medicine'],
        'sports': ['athletics', 'games', 'competition'],
        'cricket': ['cricketing', 'match', 'game'],
        'football': ['soccer', 'match'],
        'minister': ['official', 'secretary', 'leader'],
        'president': ['leader', 'head', 'chief'],
        'parliament': ['assembly', 'legislature', 'congress'],
        'election': ['vote', 'voting', 'poll', 'ballot'],
        'development': ['growth', 'progress', 'advancement'],
        'protest': ['demonstration', 'rally', 'march'],
        'violence': ['attack', 'assault', 'clash'],
        'death': ['died', 'killed', 'fatality'],
        'arrest': ['detained', 'custody', 'apprehend'],
        'court': ['tribunal', 'judiciary', 'bench'],
        'university': ['college', 'institution', 'varsity'],
        'student': ['learner', 'pupil', 'scholar'],
    }
    
    # Common Bangla synonyms
    BANGLA_SYNONYMS = {
        'সরকার': ['প্রশাসন', 'কর্তৃপক্ষ', 'রাষ্ট্র'],
        'শিক্ষা': ['পড়াশোনা', 'শিখন', 'অধ্যয়ন'],
        'অর্থনীতি': ['আর্থিক', 'বাণিজ্য', 'ব্যবসা'],
        'রাজনীতি': ['রাজনৈতিক', 'নীতি'],
        'স্বাস্থ্য': ['চিকিৎসা', 'স্বাস্থ্যসেবা'],
        'খেলা': ['ক্রীড়া', 'প্রতিযোগিতা'],
        'ক্রিকেট': ['ম্যাচ', 'খেলা'],
        'ফুটবল': ['সকার', 'ম্যাচ'],
        'মন্ত্রী': ['কর্মকর্তা', 'নেতা'],
        'রাষ্ট্রপতি': ['প্রধান', 'নেতা'],
        'সংসদ': ['জাতীয় সংসদ', 'পার্লামেন্ট'],
        'নির্বাচন': ['ভোট', 'নির্বাচনী'],
        'উন্নয়ন': ['অগ্রগতি', 'প্রগতি'],
        'বিক্ষোভ': ['প্রতিবাদ', 'আন্দোলন'],
        'সহিংসতা': ['হামলা', 'আক্রমণ'],
        'মৃত্যু': ['মারা', 'নিহত'],
        'গ্রেপ্তার': ['আটক', 'ধৃত'],
        'আদালত': ['বিচারালয়', 'ট্রাইব্যুনাল'],
        'বিশ্ববিদ্যালয়': ['বিবি', 'ভার্সিটি'],
        'ছাত্র': ['শিক্ষার্থী', 'শিক্ষানবিশ'],
    }
    
    def __init__(self, max_expansions: int = 5):
        """
        Initialize query expander.
        
        Args:
            max_expansions: Maximum number of expansion terms per word
        """
        self.max_expansions = max_expansions
        self.english_synonyms = self.ENGLISH_SYNONYMS
        self.bangla_synonyms = self.BANGLA_SYNONYMS
        
        # Try to initialize WordNet for English
        self.wordnet = None
        self._init_wordnet()
    
    def _init_wordnet(self):
        """Initialize WordNet for English synonyms."""
        try:
            import nltk
            from nltk.corpus import wordnet
            # Download if not available
            try:
                wordnet.synsets('test')
            except LookupError:
                nltk.download('wordnet', quiet=True)
                nltk.download('omw-1.4', quiet=True)
            self.wordnet = wordnet
            logger.info("Initialized WordNet for query expansion")
        except ImportError:
            logger.warning("NLTK not available, using static synonyms only")
    
    def expand(self, query: str, language: str) -> List[str]:
        """
        Expand a query with related terms.
        
        Args:
            query: Original query
            language: Query language ('bangla' or 'english')
            
        Returns:
            List of expanded query variants
        """
        words = query.lower().split()
        expanded_terms = set(words)
        
        for word in words:
            synonyms = self.get_synonyms(word, language)
            expanded_terms.update(synonyms[:self.max_expansions])
        
        # Create expanded query
        expansions = [query]  # Original query first
        
        # Add individual expansion terms
        for term in expanded_terms:
            if term not in query.lower():
                expansions.append(f"{query} {term}")
        
        return expansions[:10]  # Limit total expansions
    
    def get_synonyms(self, word: str, language: str) -> List[str]:
        """
        Get synonyms for a word.
        
        Args:
            word: Word to find synonyms for
            language: Word language
            
        Returns:
            List of synonyms
        """
        word_lower = word.lower()
        synonyms = set()
        
        if language == 'english':
            # Check static synonyms
            if word_lower in self.english_synonyms:
                synonyms.update(self.english_synonyms[word_lower])
            
            # Use WordNet if available
            if self.wordnet:
                for syn in self.wordnet.synsets(word_lower):
                    for lemma in syn.lemmas():
                        name = lemma.name().replace('_', ' ')
                        if name.lower() != word_lower:
                            synonyms.add(name.lower())
        else:
            # Bangla synonyms from static dictionary
            if word in self.bangla_synonyms:
                synonyms.update(self.bangla_synonyms[word])
        
        return list(synonyms)[:self.max_expansions]
    
    def get_morphological_variants(self, word: str, language: str) -> List[str]:
        """
        Get morphological variants of a word.
        
        Args:
            word: Base word
            language: Word language
            
        Returns:
            List of morphological variants
        """
        variants = set()
        
        if language == 'english':
            # Common English suffixes
            suffixes = ['s', 'es', 'ed', 'ing', 'er', 'est', 'tion', 'ness']
            for suffix in suffixes:
                if word.endswith(suffix):
                    # Try to get base form
                    base = word[:-len(suffix)]
                    if len(base) >= 3:
                        variants.add(base)
                else:
                    # Add suffixed form
                    variants.add(word + suffix)
        else:
            # Bangla suffixes
            suffixes = ['গুলো', 'গুলি', 'দের', 'র', 'ে', 'তে', 'কে', 'রা']
            for suffix in suffixes:
                if word.endswith(suffix):
                    base = word[:-len(suffix)]
                    if len(base) >= 2:
                        variants.add(base)
                else:
                    variants.add(word + suffix)
        
        return list(variants)
    
    def expand_with_variants(self, query: str, language: str) -> Dict[str, List[str]]:
        """
        Expand query with synonyms and morphological variants.
        
        Args:
            query: Original query
            language: Query language
            
        Returns:
            Dictionary with 'synonyms' and 'variants'
        """
        words = query.split()
        
        all_synonyms = set()
        all_variants = set()
        
        for word in words:
            synonyms = self.get_synonyms(word, language)
            variants = self.get_morphological_variants(word, language)
            
            all_synonyms.update(synonyms)
            all_variants.update(variants)
        
        return {
            'synonyms': list(all_synonyms),
            'variants': list(all_variants),
            'original_terms': words
        }


class BanglaQueryExpander(QueryExpander):
    """
    Bangla-specific query expander with root word expansion.
    """
    
    # Common Bangla root words and their derived forms
    ROOT_EXPANSIONS = {
        'কর': ['করা', 'করে', 'করেছে', 'করছে', 'করতে', 'করার', 'করল', 'করব'],
        'বল': ['বলা', 'বলে', 'বলেছে', 'বলছে', 'বলতে', 'বলার'],
        'যা': ['যাওয়া', 'গেছে', 'গিয়ে', 'যাচ্ছে', 'যাব'],
        'আস': ['আসা', 'এসেছে', 'আসছে', 'আসতে', 'এসে'],
        'দেখ': ['দেখা', 'দেখে', 'দেখেছে', 'দেখছে', 'দেখতে'],
        'জান': ['জানা', 'জানে', 'জানি', 'জানতে', 'জেনে'],
        'চা': ['চাওয়া', 'চায়', 'চেয়ে', 'চাইছে'],
        'পা': ['পাওয়া', 'পায়', 'পেয়ে', 'পাচ্ছে', 'পেল'],
        'হ': ['হওয়া', 'হয়', 'হয়েছে', 'হচ্ছে', 'হবে', 'হলো'],
        'থাক': ['থাকা', 'থাকে', 'থেকে', 'থাকছে', 'থাকব'],
    }
    
    def expand_root_words(self, word: str) -> List[str]:
        """
        Expand a word with its root-derived forms.
        
        Args:
            word: Bangla word
            
        Returns:
            List of derived forms
        """
        expansions = []
        
        # Check if word matches a root
        for root, forms in self.ROOT_EXPANSIONS.items():
            if word.startswith(root):
                expansions.extend(forms)
            elif word in forms:
                expansions.extend(forms)
                expansions.append(root)
        
        return list(set(expansions))
