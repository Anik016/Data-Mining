"""
CLIR System - Main Application Entry Point

Cross-Lingual Information Retrieval System for Bangla and English
CSE 4739 Data Mining Assignment 2
"""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    DATA_DIR, RESULTS_DIR, LOGS_DIR, BANGLA_SITES, ENGLISH_SITES,
    LOGGING_CONFIG
)

# Setup logging
logging.basicConfig(
    level=getattr(logging, LOGGING_CONFIG['level']),
    format=LOGGING_CONFIG['format'],
    handlers=[
        logging.FileHandler(LOGS_DIR / 'clir.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_crawler(args):
    """Run the web crawler to collect documents."""
    from src.crawler import CrawlManager
    
    logger.info("Starting web crawler...")
    
    manager = CrawlManager(
        bangla_sites=BANGLA_SITES,
        english_sites=ENGLISH_SITES,
        max_pages_per_site=args.max_pages
    )
    
    results = manager.crawl_all()
    
    print(f"\nCrawling Complete!")
    print(f"  Bangla documents: {results.get('bangla_count', 0)}")
    print(f"  English documents: {results.get('english_count', 0)}")
    print(f"  Total: {results.get('total_count', 0)}")


def build_index(args):
    """Build the inverted index from crawled documents."""
    from src.indexing import InvertedIndex
    from src.preprocessing import TextCleaner, MultilangTokenizer
    import json
    
    logger.info("Building inverted index...")
    
    index = InvertedIndex()
    cleaner = TextCleaner()
    tokenizer = MultilangTokenizer()
    
    # Load crawled documents
    bangla_dir = DATA_DIR / 'bangla'
    english_dir = DATA_DIR / 'english'
    
    doc_count = 0
    
    # Index Bangla documents
    if bangla_dir.exists():
        for doc_file in bangla_dir.glob('*.json'):
            try:
                with open(doc_file, 'r', encoding='utf-8') as f:
                    doc = json.load(f)
                
                # Preprocess
                clean_content = cleaner.clean_text(doc['content'], 'bangla')
                tokens = tokenizer.tokenize(clean_content, 'bangla')
                
                # Add to index
                index.add_document(
                    doc_id=doc_file.stem,
                    content=' '.join(tokens),
                    title=doc.get('title', ''),
                    url=doc.get('url', ''),
                    language='bangla'
                )
                doc_count += 1
            except Exception as e:
                logger.error(f"Error indexing {doc_file}: {e}")
    
    # Index English documents
    if english_dir.exists():
        for doc_file in english_dir.glob('*.json'):
            try:
                with open(doc_file, 'r', encoding='utf-8') as f:
                    doc = json.load(f)
                
                # Preprocess
                clean_content = cleaner.clean_text(doc['content'], 'english')
                tokens = tokenizer.tokenize(clean_content, 'english')
                
                # Add to index
                index.add_document(
                    doc_id=doc_file.stem,
                    content=' '.join(tokens),
                    title=doc.get('title', ''),
                    url=doc.get('url', ''),
                    language='english'
                )
                doc_count += 1
            except Exception as e:
                logger.error(f"Error indexing {doc_file}: {e}")
    
    # Save index
    index_path = DATA_DIR / 'index'
    index.save(str(index_path))
    
    print(f"\nIndex Built!")
    print(f"  Total documents indexed: {doc_count}")
    print(f"  Vocabulary size: {len(index.term_to_index)}")
    print(f"  Index saved to: {index_path}")


def run_search(args):
    """Run interactive search."""
    from src.indexing import InvertedIndex
    from src.query import QueryProcessor
    from src.retrieval import HybridRetriever
    from src.ranking import Ranker, format_results_for_display, SearchEngine
    
    logger.info("Loading search engine...")
    
    # Load index
    index_path = DATA_DIR / 'index'
    if not (Path(str(index_path) + '_index.json')).exists():
        print("Index not found. Please run 'python main.py index' first.")
        return
    
    index = InvertedIndex()
    index.load(str(index_path))
    
    # Initialize components
    query_processor = QueryProcessor()
    retriever = HybridRetriever(index)
    ranker = Ranker()
    
    search_engine = SearchEngine(
        index=index,
        retriever=retriever,
        query_processor=query_processor,
        ranker=ranker
    )
    
    print("\n" + "="*60)
    print("CLIR Search Engine - Cross-Lingual Information Retrieval")
    print("Supports: Bangla | English | Mixed Language Queries")
    print("Type 'quit' to exit")
    print("="*60 + "\n")
    
    while True:
        query = input("\nEnter query: ").strip()
        
        if query.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not query:
            continue
        
        try:
            response = search_engine.search(query, top_k=args.top_k)
            print(format_results_for_display(response))
        except Exception as e:
            logger.error(f"Search error: {e}")
            print(f"Error: {e}")


def run_evaluation(args):
    """Run evaluation on labeled queries."""
    from src.evaluation import IRMetrics, create_sample_judgments_csv
    from src.indexing import InvertedIndex
    from src.retrieval import HybridRetriever
    import json
    
    logger.info("Running evaluation...")
    
    # Check for labeled queries
    judgments_path = DATA_DIR / 'queries' / 'labeled_queries.csv'
    if not judgments_path.exists():
        print(f"No labeled queries found at {judgments_path}")
        print("Creating sample file...")
        create_sample_judgments_csv(str(judgments_path))
        print(f"Please fill in the labeled_queries.csv file with relevance judgments")
        return
    
    # Load index
    index_path = DATA_DIR / 'index'
    if not (Path(str(index_path) + '_index.json')).exists():
        print("Index not found. Please run 'python main.py index' first.")
        return
    
    index = InvertedIndex()
    index.load(str(index_path))
    
    # Initialize retriever
    retriever = HybridRetriever(index)
    
    # Load metrics
    metrics = IRMetrics()
    metrics.load_judgments_from_csv(str(judgments_path))
    
    # Run retrieval for each query
    queries_results = {}
    for query in metrics.relevance_judgments.keys():
        results = retriever.retrieve(query, top_k=10)
        queries_results[query] = [r.doc_id for r in results]
    
    # Evaluate
    report = metrics.evaluate_batch(queries_results)
    
    # Print results
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print(f"\nNumber of Queries: {report.num_queries}")
    print(f"Mean Reciprocal Rank (MRR): {report.mrr:.4f}")
    print(f"Mean Average Precision (MAP): {report.map_score:.4f}")
    
    print("\nPrecision@K:")
    for k, value in report.avg_precision_at_k.items():
        print(f"  P@{k}: {value:.4f}")
    
    print("\nRecall@K:")
    for k, value in report.avg_recall_at_k.items():
        print(f"  R@{k}: {value:.4f}")
    
    print("\nnDCG@K:")
    for k, value in report.avg_ndcg_at_k.items():
        print(f"  nDCG@{k}: {value:.4f}")
    
    # Save report
    metrics.save_evaluation_report(report)
    print(f"\nReport saved to: {DATA_DIR / 'queries' / 'evaluation_report.json'}")


def run_demo(args):
    """Run demo with sample queries."""
    from src.query import LanguageDetector, QueryTranslator, QueryProcessor
    
    print("\n" + "="*60)
    print("CLIR SYSTEM DEMO")
    print("="*60)
    
    # Demo 1: Language Detection
    print("\n1. Language Detection Demo:")
    print("-"*40)
    detector = LanguageDetector()
    
    sample_queries = [
        "বাংলাদেশ ক্রিকেট টিম",
        "Bangladesh cricket team",
        "Today's weather বাংলাদেশে"
    ]
    
    for query in sample_queries:
        lang = detector.detect(query)
        print(f"  Query: {query}")
        print(f"  Detected Language: {lang}\n")
    
    # Demo 2: Translation
    print("\n2. Query Translation Demo:")
    print("-"*40)
    translator = QueryTranslator()
    
    translations = [
        ("শিক্ষা নীতি", "bangla", "english"),
        ("climate change", "english", "bangla"),
    ]
    
    for query, source_lang, target_lang in translations:
        translated = translator.translate(query, source_lang, target_lang)
        print(f"  Original ({source_lang}): {query}")
        print(f"  Translated to {target_lang}: {translated}\n")
    
    # Demo 3: Query Processing Pipeline
    print("\n3. Query Processing Pipeline Demo:")
    print("-"*40)
    processor = QueryProcessor()
    
    for query in sample_queries[:2]:
        processed = processor.process(query)
        print(f"  Query: {query}")
        print(f"  Language: {processed.detected_language}")
        print(f"  Processed Terms: {processed.processed_terms[:5]}...")
        print(f"  Expanded Terms: {list(processed.expanded_terms)[:3]}...\n")
    
    print("\n" + "="*60)
    print("Demo Complete! Run 'python main.py search' for interactive search.")
    print("="*60)


def run_streamlit(args):
    """Run Streamlit web interface."""
    import subprocess
    
    streamlit_file = Path(__file__).parent / 'web_interface.py'
    if not streamlit_file.exists():
        print("Web interface file not found. Creating...")
        create_web_interface()
    
    print("Starting Streamlit web interface...")
    subprocess.run(['streamlit', 'run', str(streamlit_file)])


def create_web_interface():
    """Create Streamlit web interface file."""
    web_code = '''"""
CLIR System - Streamlit Web Interface
"""

import streamlit as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import DATA_DIR
from src.indexing import InvertedIndex
from src.query import QueryProcessor
from src.retrieval import HybridRetriever
from src.ranking import Ranker, SearchEngine

st.set_page_config(
    page_title="CLIR Search Engine",
    page_icon="🔍",
    layout="wide"
)

@st.cache_resource
def load_search_engine():
    """Load search engine components."""
    index_path = DATA_DIR / 'index'
    
    if not (Path(str(index_path) + '_index.json')).exists():
        return None
    
    index = InvertedIndex()
    index.load(str(index_path))
    
    query_processor = QueryProcessor()
    retriever = HybridRetriever(index)
    ranker = Ranker()
    
    return SearchEngine(
        index=index,
        retriever=retriever,
        query_processor=query_processor,
        ranker=ranker
    )

def main():
    st.title("🔍 Cross-Lingual Information Retrieval System")
    st.markdown("**Supports: Bangla | English | Mixed Language Queries**")
    
    # Load search engine
    search_engine = load_search_engine()
    
    if search_engine is None:
        st.error("Index not found. Please run 'python main.py index' first.")
        return
    
    # Search input
    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input("Enter your search query:", placeholder="e.g., বাংলাদেশ ক্রিকেট or Bangladesh cricket")
    with col2:
        top_k = st.selectbox("Results", [5, 10, 20], index=1)
    
    if st.button("Search", type="primary") or query:
        if query:
            with st.spinner("Searching..."):
                response = search_engine.search(query, top_k=top_k)
            
            # Show query info
            st.subheader(f"Results for: {query}")
            col1, col2, col3 = st.columns(3)
            col1.metric("Language Detected", response.query_language.upper())
            col2.metric("Results Found", response.total_results)
            col3.metric("Search Time", f"{response.execution_time_ms:.2f}ms")
            
            # Show warnings
            for warning in response.warnings:
                st.warning(warning)
            
            # Show results
            for result in response.results:
                confidence_color = {
                    'high': '🟢',
                    'medium': '🟡',
                    'low': '🔴'
                }.get(result.confidence_level, '⚪')
                
                with st.expander(
                    f"{result.rank}. {confidence_color} [{result.language.upper()}] {result.title}",
                    expanded=result.rank <= 3
                ):
                    st.write(f"**URL:** {result.url}")
                    st.write(f"**Score:** {result.matching_score:.3f} ({result.confidence_level})")
                    st.write(f"**Snippet:** {result.snippet}")
                    
                    if result.component_scores:
                        st.json(result.component_scores)
    
    # Sidebar
    st.sidebar.title("About")
    st.sidebar.info(
        "This is a Cross-Lingual Information Retrieval (CLIR) system "
        "that supports searching in both Bangla and English. "
        "The system uses hybrid retrieval combining BM25, TF-IDF, "
        "fuzzy matching, and semantic embeddings."
    )
    
    st.sidebar.title("Sample Queries")
    st.sidebar.markdown("""
    - বাংলাদেশ ক্রিকেট টিম
    - Bangladesh election
    - শিক্ষা নীতি
    - climate change
    - ঢাকা weather
    """)

if __name__ == "__main__":
    main()
'''
    
    with open(Path(__file__).parent / 'web_interface.py', 'w', encoding='utf-8') as f:
        f.write(web_code)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='CLIR System - Cross-Lingual Information Retrieval'
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Crawler command
    crawl_parser = subparsers.add_parser('crawl', help='Run web crawler')
    crawl_parser.add_argument('--max-pages', type=int, default=100, 
                              help='Max pages per site')
    
    # Index command
    index_parser = subparsers.add_parser('index', help='Build inverted index')
    
    # Search command
    search_parser = subparsers.add_parser('search', help='Interactive search')
    search_parser.add_argument('--top-k', type=int, default=10,
                               help='Number of results to return')
    
    # Evaluation command
    eval_parser = subparsers.add_parser('evaluate', help='Run evaluation')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run system demo')
    
    # Web interface command
    web_parser = subparsers.add_parser('web', help='Run Streamlit web interface')
    
    args = parser.parse_args()
    
    if args.command == 'crawl':
        run_crawler(args)
    elif args.command == 'index':
        build_index(args)
    elif args.command == 'search':
        run_search(args)
    elif args.command == 'evaluate':
        run_evaluation(args)
    elif args.command == 'demo':
        run_demo(args)
    elif args.command == 'web':
        run_streamlit(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
