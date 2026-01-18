"""
CLIR System Configuration
Cross-Lingual Information Retrieval Engine Configuration Settings
"""

import os
from pathlib import Path

# Base Directories
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"
QUERIES_DIR = DATA_DIR / "queries"
RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, INDEX_DIR, QUERIES_DIR, RESULTS_DIR, REPORTS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ============== Crawling Configuration ==============
CRAWL_CONFIG = {
    "delay_between_requests": 2,  # seconds
    "max_retries": 3,
    "timeout": 30,
    "user_agent_rotate": True,
    "respect_robots_txt": True,
    "max_documents_per_site": 500,
    "save_raw_html": True,
}

# Bangla News Sites
BANGLA_SITES = {
    "prothomalo": {
        "name": "Prothom Alo",
        "base_url": "https://www.prothomalo.com",
        "news_sections": ["/bangladesh", "/world", "/sports", "/entertainment", "/economy"],
        "article_pattern": r"/[\w-]+/[\w-]+",
        "encoding": "utf-8"
    },
    "bdnews24": {
        "name": "BD News 24",
        "base_url": "https://bangla.bdnews24.com",
        "news_sections": ["/bangladesh", "/world", "/sports", "/entertainment"],
        "article_pattern": r"/[\w-]+/article/[\d]+",
        "encoding": "utf-8"
    },
    "kalerkantho": {
        "name": "Kaler Kantho",
        "base_url": "https://www.kalerkantho.com",
        "news_sections": ["/online/national", "/online/world", "/online/sports"],
        "article_pattern": r"/[\w-]+/[\d]+",
        "encoding": "utf-8"
    },
    "banglatribune": {
        "name": "Bangla Tribune",
        "base_url": "https://www.banglatribune.com",
        "news_sections": ["/country", "/world", "/sports", "/entertainment"],
        "article_pattern": r"/[\w-]+/[\d]+",
        "encoding": "utf-8"
    },
    "dhakapost": {
        "name": "Dhaka Post",
        "base_url": "https://www.dhakapost.com",
        "news_sections": ["/national", "/world", "/sports", "/entertainment"],
        "article_pattern": r"/[\w-]+/[\d]+",
        "encoding": "utf-8"
    }
}

# English News Sites
ENGLISH_SITES = {
    "dailystar": {
        "name": "The Daily Star",
        "base_url": "https://www.thedailystar.net",
        "news_sections": ["/news/bangladesh", "/news/world", "/sports", "/business"],
        "article_pattern": r"/[\w-]+/[\w-]+/[\w-]+",
        "encoding": "utf-8"
    },
    "newagebd": {
        "name": "New Age",
        "base_url": "https://www.newagebd.net",
        "news_sections": ["/national", "/world", "/sports", "/business"],
        "article_pattern": r"/article/[\d]+",
        "encoding": "utf-8"
    },
    "dailynewnation": {
        "name": "The New Nation",
        "base_url": "https://www.dailynewnation.com",
        "news_sections": ["/national", "/world", "/sports"],
        "article_pattern": r"/[\w-]+/[\d]+",
        "encoding": "utf-8"
    },
    "dailysun": {
        "name": "Daily Sun",
        "base_url": "https://www.daily-sun.com",
        "news_sections": ["/national", "/world", "/sports", "/business"],
        "article_pattern": r"/post/[\d]+",
        "encoding": "utf-8"
    },
    "dhakatribune": {
        "name": "Dhaka Tribune",
        "base_url": "https://www.dhakatribune.com",
        "news_sections": ["/bangladesh", "/world", "/sport", "/business"],
        "article_pattern": r"/[\w-]+/[\d]+/[\w-]+",
        "encoding": "utf-8"
    }
}

# ============== Preprocessing Configuration ==============
PREPROCESSING_CONFIG = {
    "remove_html_tags": True,
    "remove_urls": True,
    "remove_emails": True,
    "remove_numbers": False,
    "lowercase": True,
    "remove_extra_whitespace": True,
    "min_doc_length": 50,  # minimum characters
    "max_doc_length": 50000,  # maximum characters
}

# Stopwords
ENGLISH_STOPWORDS_FILE = DATA_DIR / "stopwords" / "english.txt"
BANGLA_STOPWORDS_FILE = DATA_DIR / "stopwords" / "bangla.txt"

# ============== Indexing Configuration ==============
INDEX_CONFIG = {
    "index_type": "inverted",  # 'inverted' or 'whoosh'
    "store_positions": True,
    "store_frequencies": True,
    "enable_stemming": True,
    "enable_lemmatization": False,
}

# ============== Query Processing Configuration ==============
QUERY_CONFIG = {
    "enable_language_detection": True,
    "enable_translation": True,
    "enable_query_expansion": True,
    "enable_ne_mapping": True,
    "max_expansion_terms": 5,
    "translation_service": "google",  # 'google', 'opus-mt', 'nllb'
}

# ============== Retrieval Model Configuration ==============

# BM25 Parameters
BM25_CONFIG = {
    "k1": 1.5,  # Term frequency saturation parameter
    "b": 0.75,  # Document length normalization
    "epsilon": 0.25,  # Floor for IDF
}

# TF-IDF Parameters
TFIDF_CONFIG = {
    "use_idf": True,
    "smooth_idf": True,
    "sublinear_tf": True,
    "norm": "l2",
}

# Fuzzy Matching Parameters
FUZZY_CONFIG = {
    "min_similarity": 0.6,
    "use_edit_distance": True,
    "use_jaccard": True,
    "use_ngrams": True,
    "ngram_size": 3,
}

# Semantic Retrieval Parameters
SEMANTIC_CONFIG = {
    "model_name": "sentence-transformers/LaBSE",  # Multilingual model
    "alternative_models": [
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "sentence-transformers/distiluse-base-multilingual-cased-v2",
        "xlm-roberta-base",
    ],
    "max_seq_length": 512,
    "batch_size": 32,
    "similarity_metric": "cosine",  # 'cosine', 'euclidean', 'dot_product'
    "normalize_embeddings": True,
}

# Hybrid Retrieval Weights
HYBRID_CONFIG = {
    "bm25_weight": 0.3,
    "semantic_weight": 0.5,
    "fuzzy_weight": 0.2,
    "normalize_scores": True,
}

# ============== Ranking Configuration ==============
RANKING_CONFIG = {
    "top_k": 10,
    "min_confidence_threshold": 0.20,
    "show_low_confidence_warning": True,
    "score_normalization": "min_max",  # 'min_max', 'z_score', 'none'
}

# ============== Evaluation Configuration ==============
EVALUATION_CONFIG = {
    "k_values": [1, 5, 10, 20, 50],
    "primary_k": 10,
    "metrics": ["precision", "recall", "ndcg", "mrr"],
    "relevance_threshold": 0.5,  # For binary relevance from graded judgments
}

# Target Performance (from assignment)
TARGET_METRICS = {
    "precision_at_10": 0.6,
    "recall_at_50": 0.5,
    "ndcg_at_10": 0.5,
    "mrr": 0.4,
}

# ============== Logging Configuration ==============
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": BASE_DIR / "logs" / "clir.log",
}

# Create log directory
(BASE_DIR / "logs").mkdir(parents=True, exist_ok=True)

# ============== Named Entity Configuration ==============
NE_CONFIG = {
    "enable_ner": True,
    "spacy_model_en": "en_core_web_sm",
    "entity_types": ["PERSON", "ORG", "GPE", "LOC", "EVENT"],
    "bilingual_mapping_file": DATA_DIR / "ne_mapping.json",
}

# Common NE Mappings (Bangladesh-specific)
COMMON_NE_MAPPINGS = {
    "Bangladesh": "বাংলাদেশ",
    "Dhaka": "ঢাকা",
    "Chittagong": "চট্টগ্রাম",
    "Chattogram": "চট্টগ্রাম",
    "Sylhet": "সিলেট",
    "Khulna": "খুলনা",
    "Rajshahi": "রাজশাহী",
    "Barishal": "বরিশাল",
    "Rangpur": "রংপুর",
    "Mymensingh": "ময়মনসিংহ",
    "Prime Minister": "প্রধানমন্ত্রী",
    "President": "রাষ্ট্রপতি",
    "Parliament": "সংসদ",
    "Government": "সরকার",
    "Cricket": "ক্রিকেট",
    "Football": "ফুটবল",
    "Education": "শিক্ষা",
    "Health": "স্বাস্থ্য",
    "Economy": "অর্থনীতি",
    "Politics": "রাজনীতি",
}

# Transliteration mappings
TRANSLITERATION_MAP = {
    "a": "া",
    "i": "ি",
    "u": "ু",
    "e": "ে",
    "o": "ো",
    "k": "ক",
    "kh": "খ",
    "g": "গ",
    "gh": "ঘ",
    "ng": "ঙ",
    "ch": "চ",
    "chh": "ছ",
    "j": "জ",
    "jh": "ঝ",
    "t": "ট",
    "th": "ঠ",
    "d": "ড",
    "dh": "ঢ",
    "n": "ন",
    "p": "প",
    "ph": "ফ",
    "b": "ব",
    "bh": "ভ",
    "m": "ম",
    "r": "র",
    "l": "ল",
    "sh": "শ",
    "s": "স",
    "h": "হ",
}
