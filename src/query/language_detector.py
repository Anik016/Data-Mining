"""
Language Detector - Detect query language (Bangla or English)
"""

import re
from typing import Tuple, Dict
from collections import Counter


class LanguageDetector:
    """
    Detect the language of a query or text.
    Supports Bangla and English detection.
    """
    
    # Unicode ranges
    BANGLA_RANGE = r'\u0980-\u09FF'
    ENGLISH_RANGE = r'a-zA-Z'
    
    # Common Bangla characters
    BANGLA_CHARS = set('অআইঈউঊঋএঐওঔকখগঘঙচছজঝঞটঠডঢণতথদধনপফবভমযরলশষসহড়ঢ়য়ংঃঁ')
    
    def __init__(self):
        """Initialize language detector."""
        self.bangla_pattern = re.compile(f'[{self.BANGLA_RANGE}]')
        self.english_pattern = re.compile(f'[{self.ENGLISH_RANGE}]')
    
    def detect(self, text: str) -> str:
        """
        Detect the primary language of the text.
        
        Args:
            text: Input text
            
        Returns:
            'bangla' or 'english'
        """
        if not text or not text.strip():
            return 'english'
        
        # Count characters
        bangla_count = len(self.bangla_pattern.findall(text))
        english_count = len(self.english_pattern.findall(text))
        
        # Determine based on majority
        if bangla_count == 0 and english_count == 0:
            return 'english'
        
        return 'bangla' if bangla_count > english_count else 'english'
    
    def detect_with_confidence(self, text: str) -> Tuple[str, float]:
        """
        Detect language with confidence score.
        
        Args:
            text: Input text
            
        Returns:
            Tuple of (language, confidence)
        """
        if not text or not text.strip():
            return ('english', 1.0)
        
        bangla_count = len(self.bangla_pattern.findall(text))
        english_count = len(self.english_pattern.findall(text))
        total = bangla_count + english_count
        
        if total == 0:
            return ('english', 1.0)
        
        if bangla_count > english_count:
            confidence = bangla_count / total
            return ('bangla', confidence)
        else:
            confidence = english_count / total
            return ('english', confidence)
    
    def is_mixed_language(self, text: str, threshold: float = 0.2) -> bool:
        """
        Check if text contains significant amounts of both languages.
        
        Args:
            text: Input text
            threshold: Minimum ratio for minor language
            
        Returns:
            True if mixed language (code-switching)
        """
        bangla_count = len(self.bangla_pattern.findall(text))
        english_count = len(self.english_pattern.findall(text))
        total = bangla_count + english_count
        
        if total == 0:
            return False
        
        minor_ratio = min(bangla_count, english_count) / total
        return minor_ratio >= threshold
    
    def split_by_language(self, text: str) -> Dict[str, str]:
        """
        Split text into language-specific parts.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with 'bangla' and 'english' parts
        """
        # Split into words
        words = text.split()
        
        bangla_words = []
        english_words = []
        
        for word in words:
            lang, _ = self.detect_with_confidence(word)
            if lang == 'bangla':
                bangla_words.append(word)
            else:
                english_words.append(word)
        
        return {
            'bangla': ' '.join(bangla_words),
            'english': ' '.join(english_words)
        }
    
    def get_language_distribution(self, text: str) -> Dict[str, float]:
        """
        Get the distribution of languages in text.
        
        Args:
            text: Input text
            
        Returns:
            Dictionary with language percentages
        """
        bangla_count = len(self.bangla_pattern.findall(text))
        english_count = len(self.english_pattern.findall(text))
        total = bangla_count + english_count
        
        if total == 0:
            return {'bangla': 0.0, 'english': 0.0, 'other': 1.0}
        
        other_count = len(text.replace(' ', '')) - total
        
        return {
            'bangla': bangla_count / len(text.replace(' ', '')),
            'english': english_count / len(text.replace(' ', '')),
            'other': max(0, other_count / len(text.replace(' ', '')))
        }
