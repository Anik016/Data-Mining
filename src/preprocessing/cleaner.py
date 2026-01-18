"""
Text Cleaner - Preprocessing utilities for Bangla and English text
"""

import re
import html
import unicodedata
from typing import Optional, List

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import PREPROCESSING_CONFIG


class TextCleaner:
    """
    Text cleaning and normalization for multilingual documents.
    Handles both Bangla and English text.
    """
    
    # Bangla Unicode range
    BANGLA_RANGE = r'\u0980-\u09FF'
    
    # Common URL patterns
    URL_PATTERN = re.compile(
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+',
        re.IGNORECASE
    )
    
    # Email pattern
    EMAIL_PATTERN = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+')
    
    # HTML tag pattern
    HTML_TAG_PATTERN = re.compile(r'<[^>]+>')
    
    # Multiple whitespace
    WHITESPACE_PATTERN = re.compile(r'\s+')
    
    # Bangla numerals to Arabic
    BANGLA_NUMERALS = {
        '০': '0', '১': '1', '২': '2', '৩': '3', '৪': '4',
        '৫': '5', '৬': '6', '৭': '7', '৮': '8', '৯': '9'
    }
    
    def __init__(self, config: Optional[dict] = None):
        """Initialize cleaner with configuration."""
        self.config = config or PREPROCESSING_CONFIG
        
    def clean(self, text: str, language: str = 'auto') -> str:
        """
        Clean text with full preprocessing pipeline.
        
        Args:
            text: Input text
            language: 'bangla', 'english', or 'auto'
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Decode HTML entities
        text = html.unescape(text)
        
        # Remove HTML tags
        if self.config.get('remove_html_tags', True):
            text = self.remove_html_tags(text)
        
        # Remove URLs
        if self.config.get('remove_urls', True):
            text = self.remove_urls(text)
        
        # Remove emails
        if self.config.get('remove_emails', True):
            text = self.remove_emails(text)
        
        # Normalize unicode
        text = self.normalize_unicode(text)
        
        # Language-specific cleaning
        if language == 'auto':
            language = self.detect_primary_language(text)
        
        if language == 'bangla':
            text = self.clean_bangla(text)
        else:
            text = self.clean_english(text)
        
        # Remove numbers if configured
        if self.config.get('remove_numbers', False):
            text = self.remove_numbers(text)
        
        # Lowercase if configured
        if self.config.get('lowercase', True):
            text = text.lower()
        
        # Remove extra whitespace
        if self.config.get('remove_extra_whitespace', True):
            text = self.normalize_whitespace(text)
        
        return text.strip()
    
    def remove_html_tags(self, text: str) -> str:
        """Remove HTML tags from text."""
        return self.HTML_TAG_PATTERN.sub(' ', text)
    
    def remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        return self.URL_PATTERN.sub(' ', text)
    
    def remove_emails(self, text: str) -> str:
        """Remove email addresses from text."""
        return self.EMAIL_PATTERN.sub(' ', text)
    
    def remove_numbers(self, text: str) -> str:
        """Remove numbers (both Arabic and Bangla numerals)."""
        # Remove Arabic numerals
        text = re.sub(r'[0-9]+', '', text)
        # Remove Bangla numerals
        text = re.sub(r'[০-৯]+', '', text)
        return text
    
    def normalize_unicode(self, text: str) -> str:
        """Normalize unicode characters."""
        # NFC normalization for consistent representation
        text = unicodedata.normalize('NFC', text)
        return text
    
    def normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace - convert multiple spaces to single."""
        return self.WHITESPACE_PATTERN.sub(' ', text)
    
    def clean_bangla(self, text: str) -> str:
        """
        Bangla-specific cleaning.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned Bangla text
        """
        # Remove non-Bangla and non-basic characters
        # Keep: Bangla script, spaces, punctuation, numbers
        pattern = r'[^\u0980-\u09FF\s\w.,!?।\-\'\"()০-৯]'
        text = re.sub(pattern, ' ', text)
        
        # Normalize Bangla-specific characters
        # Chandrabindu variations
        text = text.replace('ঁ', 'ং')  # Normalize chandrabindu
        
        # Remove zero-width characters
        text = text.replace('\u200c', '')  # ZWNJ
        text = text.replace('\u200d', '')  # ZWJ
        text = text.replace('\u200b', '')  # ZWSP
        
        return text
    
    def clean_english(self, text: str) -> str:
        """
        English-specific cleaning.
        
        Args:
            text: Input text
            
        Returns:
            Cleaned English text
        """
        # Keep only alphanumeric, spaces, and basic punctuation
        text = re.sub(r'[^\w\s.,!?\-\'"():;]', ' ', text)
        
        # Fix common OCR errors or encoding issues
        text = text.replace(''', "'")
        text = text.replace(''', "'")
        text = text.replace('"', '"')
        text = text.replace('"', '"')
        text = text.replace('–', '-')
        text = text.replace('—', '-')
        
        return text
    
    def detect_primary_language(self, text: str) -> str:
        """
        Detect primary language of text (Bangla or English).
        
        Args:
            text: Input text
            
        Returns:
            'bangla' or 'english'
        """
        if not text:
            return 'english'
        
        # Count Bangla characters
        bangla_pattern = re.compile(f'[{self.BANGLA_RANGE}]')
        bangla_chars = len(bangla_pattern.findall(text))
        
        # Count English characters
        english_pattern = re.compile(r'[a-zA-Z]')
        english_chars = len(english_pattern.findall(text))
        
        total = bangla_chars + english_chars
        if total == 0:
            return 'english'
        
        return 'bangla' if bangla_chars > english_chars else 'english'
    
    def convert_bangla_numerals(self, text: str) -> str:
        """Convert Bangla numerals to Arabic numerals."""
        for bangla, arabic in self.BANGLA_NUMERALS.items():
            text = text.replace(bangla, arabic)
        return text
    
    def is_valid_document(self, text: str) -> bool:
        """
        Check if document meets minimum quality requirements.
        
        Args:
            text: Document text
            
        Returns:
            True if valid, False otherwise
        """
        if not text:
            return False
        
        text_len = len(text)
        min_len = self.config.get('min_doc_length', 50)
        max_len = self.config.get('max_doc_length', 50000)
        
        return min_len <= text_len <= max_len
    
    def extract_sentences(self, text: str, language: str = 'auto') -> List[str]:
        """
        Split text into sentences.
        
        Args:
            text: Input text
            language: 'bangla', 'english', or 'auto'
            
        Returns:
            List of sentences
        """
        if language == 'auto':
            language = self.detect_primary_language(text)
        
        if language == 'bangla':
            # Bangla uses দাড়ি (।) as sentence delimiter
            sentences = re.split(r'[।!?]+', text)
        else:
            # English sentence boundaries
            sentences = re.split(r'[.!?]+', text)
        
        # Clean and filter
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
