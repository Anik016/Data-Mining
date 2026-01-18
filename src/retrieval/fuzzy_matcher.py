"""
Fuzzy Matcher - Fuzzy and transliteration-based matching
"""

import re
from typing import List, Dict, Optional, Tuple, Set
from pathlib import Path
from collections import defaultdict

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import FUZZY_CONFIG
from src.indexing import InvertedIndex
from .bm25 import RetrievalResult


class FuzzyMatcher:
    """
    Fuzzy matching retriever using edit distance, Jaccard similarity,
    and character n-grams.
    
    Particularly useful for:
    - Handling typos and spelling variations
    - Cross-script matching (Bangla transliteration)
    - Approximate string matching
    """
    
    def __init__(self, 
                 index: InvertedIndex,
                 min_similarity: float = None,
                 use_edit_distance: bool = None,
                 use_jaccard: bool = None,
                 use_ngrams: bool = None,
                 ngram_size: int = None):
        """
        Initialize fuzzy matcher.
        
        Args:
            index: InvertedIndex to search
            min_similarity: Minimum similarity threshold
            use_edit_distance: Use Levenshtein distance
            use_jaccard: Use Jaccard similarity
            use_ngrams: Use character n-grams
            ngram_size: Size of character n-grams
        """
        self.index = index
        self.min_similarity = min_similarity or FUZZY_CONFIG['min_similarity']
        self.use_edit_distance = use_edit_distance if use_edit_distance is not None else FUZZY_CONFIG['use_edit_distance']
        self.use_jaccard = use_jaccard if use_jaccard is not None else FUZZY_CONFIG['use_jaccard']
        self.use_ngrams = use_ngrams if use_ngrams is not None else FUZZY_CONFIG['use_ngrams']
        self.ngram_size = ngram_size or FUZZY_CONFIG['ngram_size']
        
        # Build n-gram index for fast lookups
        self.ngram_index: Dict[str, Set[str]] = defaultdict(set)
        self._build_ngram_index()
        
        # Check for external libraries
        self._init_external_libs()
    
    def _init_external_libs(self):
        """Initialize external fuzzy matching libraries if available."""
        try:
            from fuzzywuzzy import fuzz
            self.fuzz = fuzz
        except ImportError:
            self.fuzz = None
        
        try:
            import jellyfish
            self.jellyfish = jellyfish
        except ImportError:
            self.jellyfish = None
    
    def _build_ngram_index(self):
        """Build character n-gram index for vocabulary."""
        if not self.use_ngrams:
            return
        
        for term in self.index.vocabulary:
            ngrams = self._get_ngrams(term)
            for ngram in ngrams:
                self.ngram_index[ngram].add(term)
    
    def _get_ngrams(self, text: str) -> List[str]:
        """
        Generate character n-grams from text.
        
        Args:
            text: Input text
            
        Returns:
            List of n-grams
        """
        # Pad with special characters
        padded = f"$${text}$$"
        ngrams = []
        
        for i in range(len(padded) - self.ngram_size + 1):
            ngrams.append(padded[i:i + self.ngram_size])
        
        return ngrams
    
    def levenshtein_distance(self, s1: str, s2: str) -> int:
        """
        Calculate Levenshtein (edit) distance between two strings.
        
        Args:
            s1, s2: Strings to compare
            
        Returns:
            Edit distance
        """
        if self.jellyfish:
            return self.jellyfish.levenshtein_distance(s1, s2)
        
        # Fallback implementation
        if len(s1) < len(s2):
            return self.levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def edit_distance_similarity(self, s1: str, s2: str) -> float:
        """
        Calculate normalized edit distance similarity.
        
        Args:
            s1, s2: Strings to compare
            
        Returns:
            Similarity score [0, 1]
        """
        distance = self.levenshtein_distance(s1, s2)
        max_len = max(len(s1), len(s2))
        
        if max_len == 0:
            return 1.0
        
        return 1 - (distance / max_len)
    
    def jaccard_similarity(self, s1: str, s2: str) -> float:
        """
        Calculate Jaccard similarity using character sets.
        
        Args:
            s1, s2: Strings to compare
            
        Returns:
            Jaccard similarity [0, 1]
        """
        set1 = set(s1.lower())
        set2 = set(s2.lower())
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def ngram_similarity(self, s1: str, s2: str) -> float:
        """
        Calculate n-gram based similarity.
        
        Args:
            s1, s2: Strings to compare
            
        Returns:
            N-gram similarity [0, 1]
        """
        ngrams1 = set(self._get_ngrams(s1.lower()))
        ngrams2 = set(self._get_ngrams(s2.lower()))
        
        intersection = len(ngrams1 & ngrams2)
        union = len(ngrams1 | ngrams2)
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def fuzzy_ratio(self, s1: str, s2: str) -> float:
        """
        Calculate fuzzy ratio using fuzzywuzzy if available.
        
        Args:
            s1, s2: Strings to compare
            
        Returns:
            Fuzzy ratio [0, 1]
        """
        if self.fuzz:
            return self.fuzz.ratio(s1.lower(), s2.lower()) / 100
        
        # Fallback to edit distance
        return self.edit_distance_similarity(s1, s2)
    
    def combined_similarity(self, s1: str, s2: str) -> float:
        """
        Calculate combined similarity using multiple methods.
        
        Args:
            s1, s2: Strings to compare
            
        Returns:
            Combined similarity score [0, 1]
        """
        scores = []
        
        if self.use_edit_distance:
            scores.append(self.edit_distance_similarity(s1, s2))
        
        if self.use_jaccard:
            scores.append(self.jaccard_similarity(s1, s2))
        
        if self.use_ngrams:
            scores.append(self.ngram_similarity(s1, s2))
        
        if not scores:
            return 0.0
        
        # Average of all methods
        return sum(scores) / len(scores)
    
    def find_similar_terms(self, 
                           term: str, 
                           threshold: float = None) -> List[Tuple[str, float]]:
        """
        Find similar terms in vocabulary.
        
        Args:
            term: Term to find matches for
            threshold: Minimum similarity threshold
            
        Returns:
            List of (matched_term, similarity) tuples
        """
        threshold = threshold or self.min_similarity
        matches = []
        
        # Use n-gram index for candidate generation
        if self.use_ngrams:
            candidates = set()
            term_ngrams = self._get_ngrams(term.lower())
            for ngram in term_ngrams:
                candidates.update(self.ngram_index.get(ngram, set()))
        else:
            candidates = self.index.vocabulary
        
        # Score candidates
        for candidate in candidates:
            similarity = self.combined_similarity(term.lower(), candidate.lower())
            if similarity >= threshold:
                matches.append((candidate, similarity))
        
        # Sort by similarity
        matches.sort(key=lambda x: x[1], reverse=True)
        
        return matches
    
    def retrieve(self,
                 query: str,
                 language: Optional[str] = None,
                 top_k: int = 10) -> List[RetrievalResult]:
        """
        Retrieve documents using fuzzy matching.
        
        Args:
            query: Search query
            language: Filter by language (optional)
            top_k: Number of results to return
            
        Returns:
            List of RetrievalResult objects
        """
        query_terms = query.lower().split()
        
        # Find fuzzy matches for each query term
        matched_terms = []
        for term in query_terms:
            matches = self.find_similar_terms(term)
            matched_terms.extend(matches)
        
        if not matched_terms:
            return []
        
        # Score documents based on matched terms
        doc_scores = defaultdict(float)
        
        for matched_term, similarity in matched_terms:
            docs = self.index.get_documents_containing(matched_term)
            for doc_id in docs:
                # Filter by language if specified
                if language:
                    doc = self.index.get_document(doc_id)
                    if doc and doc.language != language:
                        continue
                
                # Add similarity-weighted score
                tf = self.index.get_term_frequency(matched_term, doc_id)
                doc_scores[doc_id] += similarity * (1 + 0.5 * tf)
        
        # Sort by score
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Build results
        results = []
        for doc_id, score in sorted_docs[:top_k]:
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
    
    def get_scores_for_docs(self,
                            query: str,
                            doc_ids: List[str]) -> Dict[str, float]:
        """Get fuzzy match scores for specific documents."""
        query_terms = query.lower().split()
        
        # Find matches
        matched_terms = []
        for term in query_terms:
            matches = self.find_similar_terms(term)
            matched_terms.extend(matches)
        
        scores = {doc_id: 0.0 for doc_id in doc_ids}
        
        for matched_term, similarity in matched_terms:
            for doc_id in doc_ids:
                tf = self.index.get_term_frequency(matched_term, doc_id)
                if tf > 0:
                    scores[doc_id] += similarity * (1 + 0.5 * tf)
        
        return scores


class TransliterationMatcher:
    """
    Specialized matcher for Bangla-English transliteration matching.
    """
    
    # Common transliteration patterns
    BN_TO_EN_PATTERNS = {
        'বাংলাদেশ': ['bangladesh', 'bangla desh', 'bangladash'],
        'ঢাকা': ['dhaka', 'dacca'],
        'চট্টগ্রাম': ['chittagong', 'chattagram', 'chattogram'],
        'সিলেট': ['sylhet', 'silhet'],
        'রাজশাহী': ['rajshahi', 'rajshahi'],
        'খুলনা': ['khulna', 'khulnaa'],
        'বরিশাল': ['barishal', 'barisal'],
        'ক্রিকেট': ['cricket', 'kriket'],
        'ফুটবল': ['football', 'futbol'],
    }
    
    def __init__(self):
        """Initialize transliteration matcher."""
        # Build reverse mappings
        self.en_to_bn = {}
        for bn, en_list in self.BN_TO_EN_PATTERNS.items():
            for en in en_list:
                self.en_to_bn[en.lower()] = bn
    
    def get_transliteration_matches(self, 
                                    term: str, 
                                    source_lang: str) -> List[str]:
        """
        Get transliteration matches for a term.
        
        Args:
            term: Term to match
            source_lang: Source language ('bangla' or 'english')
            
        Returns:
            List of matching terms in the other language
        """
        term_lower = term.lower()
        
        if source_lang == 'bangla':
            if term in self.BN_TO_EN_PATTERNS:
                return self.BN_TO_EN_PATTERNS[term]
        else:
            if term_lower in self.en_to_bn:
                return [self.en_to_bn[term_lower]]
        
        return []
    
    def is_transliteration_match(self, 
                                 term1: str, 
                                 term2: str,
                                 threshold: float = 0.7) -> bool:
        """
        Check if two terms are transliteration matches.
        
        Args:
            term1, term2: Terms to compare
            threshold: Similarity threshold
            
        Returns:
            True if likely transliteration match
        """
        # Check direct mappings
        t1_lower = term1.lower()
        t2_lower = term2.lower()
        
        # Check if t1 is Bangla and t2 is in its English mappings
        if term1 in self.BN_TO_EN_PATTERNS:
            if t2_lower in [e.lower() for e in self.BN_TO_EN_PATTERNS[term1]]:
                return True
        
        # Check reverse
        if term2 in self.BN_TO_EN_PATTERNS:
            if t1_lower in [e.lower() for e in self.BN_TO_EN_PATTERNS[term2]]:
                return True
        
        return False
