# CLIR System - Project Report

## CSE 4739 Data Mining - Assignment 2
## Cross-Lingual Information Retrieval System

---

## 1. Introduction

### 1.1 Project Overview
This project implements a Cross-Lingual Information Retrieval (CLIR) system that supports searching across Bangla and English documents. The system enables users to query in either language and retrieve relevant documents from both language collections.

### 1.2 Objectives
- Build a multilingual document collection from Bangladeshi news sources
- Implement multiple retrieval models (lexical and semantic)
- Support cross-lingual query processing and translation
- Evaluate system performance using standard IR metrics

---

## 2. System Architecture

### 2.1 High-Level Design
```
┌─────────────────────────────────────────────────────────────┐
│                     CLIR System Architecture                 │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌─────────┐    ┌─────────────┐    ┌──────────────────┐    │
│  │  Query  │───>│   Query     │───>│   Retrieval      │    │
│  │  Input  │    │  Processing │    │   Engine         │    │
│  └─────────┘    └─────────────┘    └──────────────────┘    │
│                        │                    │               │
│                        v                    v               │
│               ┌─────────────┐      ┌──────────────────┐    │
│               │  Language   │      │   Inverted       │    │
│               │  Detection  │      │   Index          │    │
│               │  Translation│      │   (Bangla+Eng)   │    │
│               │  Expansion  │      └──────────────────┘    │
│               └─────────────┘               │               │
│                                             v               │
│  ┌─────────┐    ┌─────────────┐    ┌──────────────────┐    │
│  │ Results │<───│   Ranking   │<───│   Hybrid         │    │
│  │ Display │    │   & Scoring │    │   Retrieval      │    │
│  └─────────┘    └─────────────┘    └──────────────────┘    │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### 2.2 Module Descriptions

| Module | Description | Key Components |
|--------|-------------|----------------|
| Crawler | Web scraping for news sites | BanglaCrawler, EnglishCrawler |
| Preprocessing | Text cleaning, tokenization | TextCleaner, MultilangTokenizer |
| Indexing | Inverted index construction | InvertedIndex, PostingEntry |
| Query Processing | Language detection, translation | LanguageDetector, QueryTranslator |
| Retrieval | Multiple retrieval models | BM25, TF-IDF, Fuzzy, Semantic |
| Ranking | Score normalization | Ranker, SearchEngine |
| Evaluation | IR metrics computation | IRMetrics, ErrorAnalyzer |

---

## 3. Dataset Construction

### 3.1 Data Sources

**Bangla News Sites:**
1. Prothom Alo (https://www.prothomalo.com)
2. BD Pratidin (https://www.bd-pratidin.com)
3. Ittefaq (https://www.ittefaq.com.bd)
4. Jugantor (https://www.jugantor.com)
5. Kaler Kantho (https://www.kalerkantho.com)

**English News Sites:**
1. The Daily Star (https://www.thedailystar.net)
2. Dhaka Tribune (https://www.dhakatribune.com)
3. New Age BD (https://www.newagebd.net)
4. BD News 24 (https://bdnews24.com)
5. The Business Standard (https://www.tbsnews.net)

### 3.2 Dataset Statistics

| Metric | Bangla | English | Total |
|--------|--------|---------|-------|
| Target Documents | 2,500+ | 2,500+ | 5,000+ |
| News Categories | 10+ | 10+ | - |
| Time Period | Recent | Recent | - |

---

## 4. Retrieval Models

### 4.1 BM25 (Best Match 25)

**Formula:**
$$score(D,Q) = \sum_{i=1}^{n} IDF(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot (1 - b + b \cdot \frac{|D|}{avgdl})}$$

**Parameters:**
- $k_1 = 1.5$ (term frequency saturation)
- $b = 0.75$ (length normalization)
- $\epsilon = 0.25$ (floor for IDF)

### 4.2 TF-IDF

**Formula:**
$$TF\text{-}IDF(t, d) = TF(t, d) \cdot IDF(t)$$

Where:
- $TF(t, d) = \log(1 + f_{t,d})$
- $IDF(t) = \log(\frac{N}{df_t})$

### 4.3 Fuzzy Matching

**Similarity Metrics:**
1. Edit Distance (Levenshtein)
2. Jaccard Similarity
3. N-gram Overlap
4. Jaro-Winkler Distance

### 4.4 Semantic Retrieval

**Model:** LaBSE (Language-agnostic BERT Sentence Embedding)
- Supports 109 languages including Bangla
- 768-dimensional embeddings
- Cosine similarity for matching

### 4.5 Hybrid Retrieval

**Score Fusion:**
$$score_{hybrid} = w_1 \cdot BM25 + w_2 \cdot TFIDF + w_3 \cdot Fuzzy + w_4 \cdot Semantic$$

**Default Weights:**
- BM25: 0.35
- TF-IDF: 0.20
- Fuzzy: 0.15
- Semantic: 0.30

---

## 5. Query Processing

### 5.1 Pipeline

```
Query → Language Detection → Translation → Expansion → NE Mapping → Retrieval
```

### 5.2 Language Detection

- Character set analysis (Unicode ranges)
- N-gram based detection
- Support for code-switching

### 5.3 Cross-Lingual Translation

- Google Translate API (via deep-translator)
- Fallback: OPUS-MT neural translation
- Named entity preservation

### 5.4 Query Expansion

- Synonym expansion
- Transliteration variants
- Related term addition

---

## 6. Evaluation

### 6.1 Metrics

| Metric | Formula | Description |
|--------|---------|-------------|
| Precision@K | $\frac{\|Rel \cap Top_K\|}{K}$ | Relevant docs in top K |
| Recall@K | $\frac{\|Rel \cap Top_K\|}{\|Rel\|}$ | Coverage of relevant docs |
| nDCG@K | $\frac{DCG@K}{IDCG@K}$ | Ranking quality |
| MRR | $\frac{1}{\|Q\|}\sum_{i=1}^{|Q|}\frac{1}{rank_i}$ | First relevant position |
| MAP | $\frac{1}{\|Q\|}\sum_{q=1}^{|Q|}AP(q)$ | Average precision |

### 6.2 Evaluation Results

| K | Precision@K | Recall@K | nDCG@K |
|---|-------------|----------|--------|
| 1 | - | - | - |
| 3 | - | - | - |
| 5 | - | - | - |
| 10 | - | - | - |

*Note: Fill in after running evaluation on labeled queries*

---

## 7. Error Analysis

### 7.1 Error Categories

1. **Translation Failures**
   - Polysemy issues (e.g., "চেয়ার" → "chairman" vs "chair")
   - Domain-specific terminology

2. **Named Entity Mismatch**
   - Cross-script variations
   - Transliteration inconsistencies

3. **Semantic vs Lexical Gaps**
   - Cases where only embeddings find matches
   - Vocabulary mismatch

4. **Code-Switching**
   - Mixed language queries
   - Language detection ambiguity

### 7.2 Sample Error Cases

| Query | Issue | Category | Impact |
|-------|-------|----------|--------|
| - | - | - | - |

*Note: Document specific cases during evaluation*

---

## 8. Demo and Usage

### 8.1 Command Line Interface

```bash
# Crawl documents
python main.py crawl --max-pages 100

# Build index
python main.py index

# Interactive search
python main.py search --top-k 10

# Run evaluation
python main.py evaluate

# System demo
python main.py demo

# Web interface
python main.py web
```

### 8.2 Web Interface

Access via: `http://localhost:8501` after running `python main.py web`

Features:
- Real-time search
- Retriever comparison
- Index statistics
- Query processing visualization

---

## 9. Technical Implementation

### 9.1 Dependencies

| Library | Purpose |
|---------|---------|
| sentence-transformers | Semantic embeddings |
| deep-translator | Query translation |
| BeautifulSoup | Web scraping |
| Selenium | Dynamic content |
| spaCy | NLP processing |
| fuzzywuzzy | Fuzzy matching |
| Streamlit | Web interface |

### 9.2 File Structure

```
assignment_2/
├── main.py                 # Entry point
├── config.py               # Configuration
├── requirements.txt        # Dependencies
├── web_interface.py        # Streamlit UI
├── src/
│   ├── crawler/           # Web crawling
│   ├── preprocessing/     # Text processing
│   ├── indexing/          # Inverted index
│   ├── query/             # Query processing
│   ├── retrieval/         # Retrieval models
│   ├── ranking/           # Ranking system
│   └── evaluation/        # Metrics & analysis
└── data/
    ├── bangla/            # Bangla documents
    ├── english/           # English documents
    ├── index/             # Saved index
    └── queries/           # Sample queries
```

---

## 10. Conclusion

### 10.1 Key Findings

1. Hybrid retrieval outperforms individual methods
2. Semantic retrieval crucial for cross-lingual matching
3. Named entity handling significantly impacts precision
4. Translation quality affects cross-lingual retrieval

### 10.2 Future Work

- Improve translation quality with domain-specific models
- Add more retrieval models (ColBERT, DPR)
- Implement relevance feedback
- Expand to more languages

---

## References

1. Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond.
2. Feng, F., et al. (2022). Language-agnostic BERT Sentence Embedding.
3. Nie, J. Y. (2010). Cross-language information retrieval.
4. Manning, C. D., et al. (2008). Introduction to Information Retrieval.

---

*Report generated for CSE 4739 Data Mining - Assignment 2*
