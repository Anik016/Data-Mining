# Cross-Lingual Information Retrieval (CLIR) System

## CSE 4739 Data Mining - Assignment 2

A comprehensive multilingual information retrieval system supporting **Bangla** and **English** with cross-lingual search capabilities.

---

## 🌟 Features

- **Multilingual Support**: Search in Bangla, English, or mixed-language queries
- **Multiple Retrieval Models**:
  - BM25 (lexical)
  - TF-IDF (lexical)
  - Fuzzy Matching (approximate string matching)
  - Semantic Retrieval (LaBSE embeddings)
  - Hybrid Retrieval (weighted combination)
- **Cross-Lingual Query Processing**:
  - Automatic language detection
  - Query translation (Bangla ↔ English)
  - Query expansion with synonyms
  - Named entity mapping across scripts
- **Comprehensive Evaluation**:
  - Precision@K, Recall@K, nDCG@K
  - MRR (Mean Reciprocal Rank)
  - MAP (Mean Average Precision)
  - Error analysis framework

---

## Project Structure

```
assignment_2/
├── README.md
├── requirements.txt
├── config.py                    # Configuration settings
├── data/
│   ├── raw/                     # Raw crawled HTML/JSON
│   ├── processed/               # Cleaned documents
│   ├── index/                   # Inverted index files
│   └── queries/                 # Labeled query sets
├── src/
│   ├── __init__.py
│   ├── crawler/                 # Web crawling module
│   │   ├── __init__.py
│   │   ├── base_crawler.py
│   │   ├── bangla_crawler.py
│   │   └── english_crawler.py
│   ├── preprocessing/           # Text preprocessing
│   │   ├── __init__.py
│   │   ├── cleaner.py
│   │   └── tokenizer.py
│   ├── indexing/                # Indexing module
│   │   ├── __init__.py
│   │   └── inverted_index.py
│   ├── query/                   # Query processing
│   │   ├── __init__.py
│   │   ├── language_detector.py
│   │   ├── translator.py
│   │   ├── query_expander.py
│   │   └── ne_mapper.py
│   ├── retrieval/               # Retrieval models
│   │   ├── __init__.py
│   │   ├── bm25.py
│   │   ├── tfidf.py
│   │   ├── fuzzy_matcher.py
│   │   ├── semantic_retriever.py
│   │   └── hybrid_retriever.py
│   ├── ranking/                 # Ranking and scoring
│   │   ├── __init__.py
│   │   └── ranker.py
│   ├── evaluation/              # Evaluation metrics
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   └── error_analysis.py
│   └── utils/                   # Utility functions
│       ├── __init__.py
│       └── helpers.py
├── notebooks/                   # Jupyter notebooks for analysis
├── results/                     # Evaluation results
├── reports/                     # Final report and analysis
└── main.py                      # Main entry point
```

## Installation

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Download spaCy models
python -m spacy download en_core_web_sm
```

## Usage

### 1. Crawl Documents
```bash
python main.py crawl --language bangla --count 2500
python main.py crawl --language english --count 2500
```

### 2. Build Index
```bash
python main.py index --rebuild
```

### 3. Search
```bash
python main.py search --query "বাংলাদেশ ক্রিকেট" --top_k 10
python main.py search --query "Bangladesh cricket" --top_k 10
```

### 4. Evaluate
```bash
python main.py evaluate --queries data/queries/labeled_queries.csv
```

### 5. Run Demo Interface
```bash
python main.py demo
```

## Configuration

Edit `config.py` to customize:
- Crawling settings (sites, delays, limits)
- Model parameters (BM25 k1/b, embedding models)
- Evaluation thresholds
- Output directories

## Team Members

| Name | Role | Responsibilities |
|------|------|-----------------|
| Member 1 | Lead | Architecture, Integration |
| Member 2 | Crawling | Data Collection, Preprocessing |
| Member 3 | Models | Retrieval Implementation |
| Member 4 | Evaluation | Metrics, Error Analysis |

## License

Academic Project - Data Mining (CSE 4739)
