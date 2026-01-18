"""
Query Translator - Translate queries between Bangla and English
"""

import logging
from typing import Optional, Dict, List, Tuple
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import COMMON_NE_MAPPINGS

logger = logging.getLogger(__name__)


class QueryTranslator:
    """
    Translate queries between Bangla and English.
    Uses multiple translation backends with fallback support.
    """
    
    def __init__(self, backend: str = 'google'):
        """
        Initialize translator.
        
        Args:
            backend: Translation backend ('google', 'opus-mt', 'dictionary')
        """
        self.backend = backend
        self.translator = None
        self.translation_cache: Dict[str, str] = {}
        
        # Build reverse NE mapping
        self.en_to_bn = COMMON_NE_MAPPINGS.copy()
        self.bn_to_en = {v: k for k, v in COMMON_NE_MAPPINGS.items()}
        
        # Initialize backend
        self._init_backend()
    
    def _init_backend(self):
        """Initialize translation backend."""
        if self.backend == 'google':
            try:
                from deep_translator import GoogleTranslator
                self.translator = GoogleTranslator
                logger.info("Initialized Google Translator backend")
            except ImportError:
                logger.warning("deep_translator not available, falling back to dictionary")
                self.backend = 'dictionary'
        
        elif self.backend == 'opus-mt':
            try:
                from transformers import MarianMTModel, MarianTokenizer
                # Load English to Bengali model
                self.en_bn_model_name = 'Helsinki-NLP/opus-mt-en-bn'
                # Load Bengali to English model
                self.bn_en_model_name = 'Helsinki-NLP/opus-mt-bn-en'
                logger.info("Initialized OPUS-MT backend")
            except ImportError:
                logger.warning("transformers not available, falling back to dictionary")
                self.backend = 'dictionary'
    
    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """
        Translate text from source to target language.
        
        Args:
            text: Text to translate
            source_lang: Source language ('bangla' or 'english')
            target_lang: Target language ('bangla' or 'english')
            
        Returns:
            Translated text
        """
        if not text or source_lang == target_lang:
            return text
        
        # Check cache
        cache_key = f"{source_lang}_{target_lang}_{text}"
        if cache_key in self.translation_cache:
            return self.translation_cache[cache_key]
        
        # Try translation
        try:
            if self.backend == 'google':
                translated = self._translate_google(text, source_lang, target_lang)
            elif self.backend == 'opus-mt':
                translated = self._translate_opus(text, source_lang, target_lang)
            else:
                translated = self._translate_dictionary(text, source_lang, target_lang)
            
            # Cache result
            self.translation_cache[cache_key] = translated
            
            return translated
            
        except Exception as e:
            logger.error(f"Translation error: {e}")
            # Fallback to dictionary translation
            return self._translate_dictionary(text, source_lang, target_lang)
    
    def _translate_google(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate using Google Translate."""
        src = 'bn' if source_lang == 'bangla' else 'en'
        tgt = 'bn' if target_lang == 'bangla' else 'en'
        
        translator = self.translator(source=src, target=tgt)
        return translator.translate(text)
    
    def _translate_opus(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate using OPUS-MT models."""
        from transformers import MarianMTModel, MarianTokenizer
        
        if source_lang == 'english' and target_lang == 'bangla':
            model_name = self.en_bn_model_name
        else:
            model_name = self.bn_en_model_name
        
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        
        inputs = tokenizer(text, return_tensors="pt", padding=True)
        outputs = model.generate(**inputs)
        
        return tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    def _translate_dictionary(self, text: str, source_lang: str, target_lang: str) -> str:
        """
        Translate using dictionary lookup (fallback).
        Handles word-by-word translation for known terms.
        """
        words = text.split()
        translated_words = []
        
        mapping = self.bn_to_en if source_lang == 'bangla' else self.en_to_bn
        
        for word in words:
            if word in mapping:
                translated_words.append(mapping[word])
            elif word.lower() in mapping:
                translated_words.append(mapping[word.lower()])
            else:
                # Keep original if not in dictionary
                translated_words.append(word)
        
        return ' '.join(translated_words)
    
    def translate_to_both(self, text: str, source_lang: str) -> Dict[str, str]:
        """
        Get text in both languages.
        
        Args:
            text: Original text
            source_lang: Source language
            
        Returns:
            Dictionary with 'bangla' and 'english' versions
        """
        target_lang = 'english' if source_lang == 'bangla' else 'bangla'
        translated = self.translate(text, source_lang, target_lang)
        
        return {
            source_lang: text,
            target_lang: translated
        }
    
    def get_translation_candidates(self, word: str, source_lang: str) -> List[str]:
        """
        Get multiple translation candidates for a word.
        
        Args:
            word: Word to translate
            source_lang: Source language
            
        Returns:
            List of possible translations
        """
        candidates = []
        
        # Primary translation
        target_lang = 'english' if source_lang == 'bangla' else 'bangla'
        primary = self.translate(word, source_lang, target_lang)
        if primary and primary != word:
            candidates.append(primary)
        
        # Dictionary lookup
        mapping = self.bn_to_en if source_lang == 'bangla' else self.en_to_bn
        if word in mapping:
            if mapping[word] not in candidates:
                candidates.append(mapping[word])
        
        return candidates


class TransliterationHandler:
    """
    Handle transliteration between Bangla and English scripts.
    """
    
    # Phonetic mappings for transliteration
    BN_TO_EN_MAP = {
        'অ': 'a', 'আ': 'aa', 'ই': 'i', 'ঈ': 'ii', 'উ': 'u', 'ঊ': 'uu',
        'এ': 'e', 'ঐ': 'oi', 'ও': 'o', 'ঔ': 'ou',
        'ক': 'k', 'খ': 'kh', 'গ': 'g', 'ঘ': 'gh', 'ঙ': 'ng',
        'চ': 'ch', 'ছ': 'chh', 'জ': 'j', 'ঝ': 'jh', 'ঞ': 'n',
        'ট': 't', 'ঠ': 'th', 'ড': 'd', 'ঢ': 'dh', 'ণ': 'n',
        'ত': 't', 'থ': 'th', 'দ': 'd', 'ধ': 'dh', 'ন': 'n',
        'প': 'p', 'ফ': 'ph', 'ব': 'b', 'ভ': 'bh', 'ম': 'm',
        'য': 'j', 'র': 'r', 'ল': 'l', 'শ': 'sh', 'ষ': 'sh', 'স': 's', 'হ': 'h',
        'ড়': 'r', 'ঢ়': 'rh', 'য়': 'y', 'ং': 'ng', 'ঃ': 'h', 'ঁ': 'n',
        'া': 'a', 'ি': 'i', 'ী': 'ii', 'ু': 'u', 'ূ': 'uu',
        'ে': 'e', 'ৈ': 'oi', 'ো': 'o', 'ৌ': 'ou',
        '্': '', 'ৎ': 't'
    }
    
    def __init__(self):
        """Initialize transliteration handler."""
        # Build reverse mapping
        self.en_to_bn = {}
        for bn, en in self.BN_TO_EN_MAP.items():
            if en and en not in self.en_to_bn:
                self.en_to_bn[en] = bn
    
    def transliterate_bn_to_en(self, text: str) -> str:
        """
        Transliterate Bangla text to English script.
        
        Args:
            text: Bangla text
            
        Returns:
            Transliterated text in English script
        """
        result = []
        for char in text:
            if char in self.BN_TO_EN_MAP:
                result.append(self.BN_TO_EN_MAP[char])
            elif char.isspace():
                result.append(char)
            else:
                result.append(char)
        
        return ''.join(result)
    
    def transliterate_en_to_bn(self, text: str) -> str:
        """
        Transliterate English text to Bangla script (approximate).
        
        Args:
            text: English text
            
        Returns:
            Transliterated text in Bangla script
        """
        result = []
        text_lower = text.lower()
        i = 0
        
        while i < len(text_lower):
            # Try two-character sequences first
            if i + 1 < len(text_lower):
                two_char = text_lower[i:i+2]
                if two_char in self.en_to_bn:
                    result.append(self.en_to_bn[two_char])
                    i += 2
                    continue
            
            # Single character
            char = text_lower[i]
            if char in self.en_to_bn:
                result.append(self.en_to_bn[char])
            elif char.isspace():
                result.append(char)
            else:
                result.append(char)
            i += 1
        
        return ''.join(result)
    
    def get_transliteration_variants(self, text: str, source_lang: str) -> List[str]:
        """
        Get multiple transliteration variants.
        
        Args:
            text: Text to transliterate
            source_lang: Source language
            
        Returns:
            List of transliteration variants
        """
        variants = []
        
        if source_lang == 'bangla':
            # Standard transliteration
            variants.append(self.transliterate_bn_to_en(text))
            
            # Common variations (e.g., 'a' vs 'o' for অ)
            standard = variants[0]
            # Add variations with different vowel mappings
            variants.append(standard.replace('a', 'o'))
            
        else:
            variants.append(self.transliterate_en_to_bn(text))
        
        return list(set(variants))
