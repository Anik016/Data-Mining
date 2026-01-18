"""
Multilingual Tokenizer - Tokenization for Bangla and English
"""

import re
from typing import List, Dict, Optional, Set
from pathlib import Path
from collections import Counter

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import DATA_DIR


class MultilingualTokenizer:
    """
    Tokenizer supporting both Bangla and English text.
    Provides tokenization, stopword removal, and basic stemming.
    """
    
    # Bangla Unicode range
    BANGLA_RANGE = r'\u0980-\u09FF'
    
    # Common English stopwords
    ENGLISH_STOPWORDS = {
        'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
        'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
        'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
        'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
        'that', 'this', 'these', 'those', 'it', 'its', 'his', 'her', 'their',
        'our', 'my', 'your', 'he', 'she', 'they', 'we', 'you', 'i', 'me',
        'him', 'us', 'them', 'who', 'which', 'what', 'where', 'when', 'how',
        'not', 'no', 'yes', 'if', 'then', 'else', 'so', 'just', 'also',
        'only', 'own', 'same', 'than', 'too', 'very', 'about', 'after',
        'before', 'between', 'into', 'through', 'during', 'above', 'below',
        'up', 'down', 'out', 'off', 'over', 'under', 'again', 'further',
        'once', 'here', 'there', 'all', 'each', 'few', 'more', 'most',
        'other', 'some', 'such', 'any', 'both', 'being', 'while', 'until'
    }
    
    # Common Bangla stopwords
    BANGLA_STOPWORDS = {
        'এবং', 'ও', 'কিন্তু', 'তবে', 'যে', 'যা', 'এই', 'সেই', 'এটি', 'সেটি',
        'তা', 'এর', 'তার', 'যার', 'আমি', 'তুমি', 'সে', 'আমরা', 'তোমরা', 'তারা',
        'আমার', 'তোমার', 'তাদের', 'আমাদের', 'হয়', 'হবে', 'হয়েছে', 'হয়েছিল',
        'করা', 'করে', 'করছে', 'করেছে', 'করতে', 'করার', 'হতে', 'থেকে', 'দিয়ে',
        'নিয়ে', 'জন্য', 'পর্যন্ত', 'মধ্যে', 'উপর', 'নিচে', 'সাথে', 'বলে',
        'যখন', 'যেখানে', 'কেন', 'কীভাবে', 'কী', 'কে', 'কোথায়', 'কখন',
        'না', 'নয়', 'নেই', 'ছিল', 'আছে', 'থাকে', 'পারে', 'হলে', 'যদি',
        'তাহলে', 'তখন', 'এখন', 'আজ', 'কাল', 'পরে', 'আগে', 'আর', 'বা',
        'একটি', 'একটা', 'কোন', 'সব', 'অনেক', 'কিছু', 'বেশি', 'কম', 'খুব',
        'অন্য', 'প্রতি', 'শুধু', 'মাত্র', 'ই', 'ও', 'তে', 'কে', 'র', 'এ'
    }
    
    def __init__(self, 
                 remove_stopwords: bool = True,
                 min_token_length: int = 2,
                 max_token_length: int = 50):
        """
        Initialize tokenizer.
        
        Args:
            remove_stopwords: Whether to remove stopwords
            min_token_length: Minimum token length to keep
            max_token_length: Maximum token length to keep
        """
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length
        self.max_token_length = max_token_length
        
        self.english_stopwords = self.ENGLISH_STOPWORDS
        self.bangla_stopwords = self.BANGLA_STOPWORDS
        
        # Load custom stopwords if available
        self._load_custom_stopwords()
    
    def _load_custom_stopwords(self):
        """Load stopwords from files if available."""
        stopwords_dir = DATA_DIR / 'stopwords'
        stopwords_dir.mkdir(parents=True, exist_ok=True)
        
        en_file = stopwords_dir / 'english.txt'
        bn_file = stopwords_dir / 'bangla.txt'
        
        if en_file.exists():
            with open(en_file, 'r', encoding='utf-8') as f:
                self.english_stopwords.update(line.strip().lower() for line in f)
        
        if bn_file.exists():
            with open(bn_file, 'r', encoding='utf-8') as f:
                self.bangla_stopwords.update(line.strip() for line in f)
    
    def tokenize(self, text: str, language: str = 'auto') -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Input text
            language: 'bangla', 'english', or 'auto'
            
        Returns:
            List of tokens
        """
        if not text:
            return []
        
        if language == 'auto':
            language = self.detect_language(text)
        
        if language == 'bangla':
            tokens = self._tokenize_bangla(text)
        else:
            tokens = self._tokenize_english(text)
        
        # Filter tokens
        tokens = self._filter_tokens(tokens, language)
        
        return tokens
    
    def _tokenize_english(self, text: str) -> List[str]:
        """Tokenize English text."""
        # Simple whitespace and punctuation tokenization
        text = text.lower()
        # Split on non-alphanumeric
        tokens = re.findall(r'\b[a-z]+\b', text)
        return tokens
    
    def _tokenize_bangla(self, text: str) -> List[str]:
        """Tokenize Bangla text."""
        # Split on whitespace and punctuation
        # Keep Bangla characters together
        pattern = f'[{self.BANGLA_RANGE}]+'
        tokens = re.findall(pattern, text)
        return tokens
    
    def _filter_tokens(self, tokens: List[str], language: str) -> List[str]:
        """Filter tokens based on configuration."""
        filtered = []
        
        stopwords = self.bangla_stopwords if language == 'bangla' else self.english_stopwords
        
        for token in tokens:
            # Length filter
            if len(token) < self.min_token_length or len(token) > self.max_token_length:
                continue
            
            # Stopword filter
            if self.remove_stopwords and token.lower() in stopwords:
                continue
            
            filtered.append(token)
        
        return filtered
    
    def detect_language(self, text: str) -> str:
        """Detect language of text."""
        if not text:
            return 'english'
        
        bangla_pattern = re.compile(f'[{self.BANGLA_RANGE}]')
        bangla_count = len(bangla_pattern.findall(text))
        english_count = len(re.findall(r'[a-zA-Z]', text))
        
        return 'bangla' if bangla_count > english_count else 'english'
    
    def get_ngrams(self, tokens: List[str], n: int = 2) -> List[str]:
        """
        Generate n-grams from tokens.
        
        Args:
            tokens: List of tokens
            n: N-gram size
            
        Returns:
            List of n-grams as strings
        """
        if len(tokens) < n:
            return []
        
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i + n])
            ngrams.append(ngram)
        
        return ngrams
    
    def get_character_ngrams(self, text: str, n: int = 3) -> List[str]:
        """
        Generate character n-grams.
        
        Args:
            text: Input text
            n: N-gram size
            
        Returns:
            List of character n-grams
        """
        text = text.replace(' ', '_')
        
        if len(text) < n:
            return [text]
        
        ngrams = []
        for i in range(len(text) - n + 1):
            ngrams.append(text[i:i + n])
        
        return ngrams
    
    def get_term_frequencies(self, tokens: List[str]) -> Dict[str, int]:
        """
        Get term frequencies from tokens.
        
        Args:
            tokens: List of tokens
            
        Returns:
            Dictionary of term frequencies
        """
        return dict(Counter(tokens))
    
    def get_vocabulary(self, documents: List[List[str]]) -> Set[str]:
        """
        Build vocabulary from multiple documents.
        
        Args:
            documents: List of tokenized documents
            
        Returns:
            Set of unique terms
        """
        vocab = set()
        for doc in documents:
            vocab.update(doc)
        return vocab


# Bangla-specific stemming rules (basic)
class BanglaStemmer:
    """
    Basic Bangla stemmer using suffix stripping.
    Note: For production, consider using bnlp-toolkit or similar.
    """
    
    # Common Bangla suffixes
    SUFFIXES = [
        'গুলো', 'গুলি', 'দের', 'কে', 'তে', 'রা', 'র', 'ে', 'য়',
        'েছে', 'েছি', 'েছিল', 'বে', 'লাম', 'লে', 'তাম', 'চ্ছে'
    ]
    
    def stem(self, word: str) -> str:
        """
        Stem a Bangla word.
        
        Args:
            word: Input word
            
        Returns:
            Stemmed word
        """
        for suffix in sorted(self.SUFFIXES, key=len, reverse=True):
            if word.endswith(suffix) and len(word) > len(suffix) + 2:
                return word[:-len(suffix)]
        return word
    
    def stem_tokens(self, tokens: List[str]) -> List[str]:
        """Stem a list of tokens."""
        return [self.stem(token) for token in tokens]
