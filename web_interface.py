"""
CLIR System - Streamlit Web Interface

Cross-Lingual Information Retrieval System
Supports: Bangla | English | Mixed Language Queries
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import DATA_DIR, EVALUATION_CONFIG
from src.indexing import InvertedIndex
from src.query import QueryProcessor
from src.retrieval import HybridRetriever, BM25Retriever, TFIDFRetriever, SemanticRetriever
from src.ranking import Ranker, SearchEngine

st.set_page_config(
    page_title="CLIR Search Engine",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .result-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .score-high { color: #28a745; }
    .score-medium { color: #ffc107; }
    .score-low { color: #dc3545; }
    .lang-badge {
        display: inline-block;
        padding: 0.2rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .lang-bangla { background-color: #28a745; color: white; }
    .lang-english { background-color: #007bff; color: white; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_index():
    """Load inverted index."""
    index_path = DATA_DIR / 'index'
    
    if not (Path(str(index_path) + '_index.json')).exists():
        return None
    
    index = InvertedIndex()
    index.load(str(index_path))
    return index


@st.cache_resource
def load_components(_index):
    """Load search engine components."""
    if _index is None:
        return None, None, None, None
    
    query_processor = QueryProcessor()
    ranker = Ranker()
    
    # Multiple retrievers for comparison
    retrievers = {
        'Hybrid': HybridRetriever(_index),
        'BM25': BM25Retriever(_index),
        'TF-IDF': TFIDFRetriever(_index),
    }
    
    return query_processor, ranker, retrievers


def render_search_result(result, show_details=True):
    """Render a single search result."""
    confidence_emoji = {
        'high': '🟢',
        'medium': '🟡', 
        'low': '🔴'
    }.get(result.confidence_level, '⚪')
    
    lang_class = f"lang-{result.language}"
    
    st.markdown(f"""
    <div class="result-card">
        <h4>{result.rank}. {confidence_emoji} {result.title}</h4>
        <span class="lang-badge {lang_class}">{result.language.upper()}</span>
        <p><small><a href="{result.url}" target="_blank">{result.url}</a></small></p>
        <p>{result.snippet}</p>
        <p><strong>Score:</strong> {result.matching_score:.4f} 
           <span class="score-{result.confidence_level}">({result.confidence_level})</span>
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    if show_details and result.component_scores:
        with st.expander("Score Breakdown"):
            cols = st.columns(len(result.component_scores))
            for i, (method, score) in enumerate(result.component_scores.items()):
                cols[i].metric(method, f"{score:.4f}")


def search_page(index, query_processor, ranker, retrievers):
    """Main search page."""
    st.header("🔍 Cross-Lingual Search")
    
    # Search options
    col1, col2, col3 = st.columns([3, 1, 1])
    
    with col1:
        query = st.text_input(
            "Enter your search query:",
            placeholder="e.g., বাংলাদেশ ক্রিকেট টিম or Bangladesh election"
        )
    
    with col2:
        top_k = st.selectbox("Results", [5, 10, 20, 50], index=1)
    
    with col3:
        retriever_type = st.selectbox("Retriever", list(retrievers.keys()))
    
    # Language filter
    lang_filter = st.radio(
        "Filter by language:",
        ["All", "Bangla Only", "English Only"],
        horizontal=True
    )
    
    lang_map = {"All": None, "Bangla Only": "bangla", "English Only": "english"}
    selected_lang = lang_map[lang_filter]
    
    if st.button("🔎 Search", type="primary") and query:
        with st.spinner("Searching..."):
            # Create search engine with selected retriever
            search_engine = SearchEngine(
                index=index,
                retriever=retrievers[retriever_type],
                query_processor=query_processor,
                ranker=ranker
            )
            
            response = search_engine.search(query, language=selected_lang, top_k=top_k)
        
        # Display metrics
        st.subheader("Search Results")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Query Language", response.query_language.upper())
        col2.metric("Results Found", response.total_results)
        col3.metric("Search Time", f"{response.execution_time_ms:.2f}ms")
        col4.metric("Retriever", retriever_type)
        
        # Show warnings
        for warning in response.warnings:
            st.warning(warning)
        
        # Query processing details
        with st.expander("📝 Query Processing Details"):
            st.json(response.query_info)
        
        # Results
        if response.results:
            # Results distribution
            bangla_count = sum(1 for r in response.results if r.language == 'bangla')
            english_count = sum(1 for r in response.results if r.language == 'english')
            
            col1, col2 = st.columns([3, 1])
            with col2:
                fig = go.Figure(data=[go.Pie(
                    labels=['Bangla', 'English'],
                    values=[bangla_count, english_count],
                    hole=.4,
                    marker_colors=['#28a745', '#007bff']
                )])
                fig.update_layout(
                    title_text="Results by Language",
                    showlegend=True,
                    height=200,
                    margin=dict(t=40, b=0, l=0, r=0)
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col1:
                for result in response.results:
                    render_search_result(result)
        else:
            st.info("No results found. Try a different query.")


def comparison_page(index, query_processor, ranker, retrievers):
    """Compare different retrieval methods."""
    st.header("📊 Retriever Comparison")
    
    query = st.text_input(
        "Enter query to compare retrievers:",
        placeholder="e.g., Bangladesh cricket"
    )
    
    if st.button("Compare", type="primary") and query:
        results = {}
        
        with st.spinner("Running comparison..."):
            for name, retriever in retrievers.items():
                try:
                    search_engine = SearchEngine(
                        index=index,
                        retriever=retriever,
                        query_processor=query_processor,
                        ranker=ranker
                    )
                    
                    response = search_engine.search(query, top_k=10)
                    results[name] = {
                        'response': response,
                        'time_ms': response.execution_time_ms,
                        'count': response.total_results
                    }
                except Exception as e:
                    st.error(f"Error with {name}: {e}")
        
        if results:
            # Performance comparison
            st.subheader("Performance Metrics")
            
            perf_data = pd.DataFrame([
                {'Retriever': name, 'Time (ms)': data['time_ms'], 'Results': data['count']}
                for name, data in results.items()
            ])
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.bar(perf_data, x='Retriever', y='Time (ms)', 
                            title='Search Time Comparison',
                            color='Retriever')
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.bar(perf_data, x='Retriever', y='Results',
                            title='Results Count',
                            color='Retriever')
                st.plotly_chart(fig, use_container_width=True)
            
            # Results comparison
            st.subheader("Top Results Comparison")
            
            tabs = st.tabs(list(results.keys()))
            for i, (name, data) in enumerate(results.items()):
                with tabs[i]:
                    for result in data['response'].results[:5]:
                        st.write(f"**{result.rank}. {result.title}** ({result.matching_score:.4f})")


def stats_page(index):
    """Display index statistics."""
    st.header("📈 Index Statistics")
    
    if index is None:
        st.error("Index not loaded.")
        return
    
    col1, col2, col3 = st.columns(3)
    
    total_docs = len(index.documents)
    vocab_size = len(index.term_to_index)
    
    # Count by language
    bangla_docs = sum(1 for d in index.documents.values() if d.language == 'bangla')
    english_docs = sum(1 for d in index.documents.values() if d.language == 'english')
    
    col1.metric("Total Documents", total_docs)
    col2.metric("Vocabulary Size", vocab_size)
    col3.metric("Avg Doc Length", f"{index.avg_doc_length:.1f}")
    
    # Language distribution
    fig = go.Figure(data=[go.Pie(
        labels=['Bangla', 'English'],
        values=[bangla_docs, english_docs],
        hole=.4,
        marker_colors=['#28a745', '#007bff']
    )])
    fig.update_layout(title_text="Document Distribution by Language")
    st.plotly_chart(fig, use_container_width=True)
    
    # Term frequency distribution (sample)
    st.subheader("Sample Term Statistics")
    
    term_stats = []
    for term in list(index.term_to_index.keys())[:20]:
        idx = index.term_to_index[term]
        doc_freq = len([p for p in index.postings.get(idx, [])])
        term_stats.append({'Term': term, 'Document Frequency': doc_freq})
    
    df = pd.DataFrame(term_stats)
    st.dataframe(df, use_container_width=True)


def about_page():
    """About page."""
    st.header("ℹ️ About CLIR System")
    
    st.markdown("""
    ## Cross-Lingual Information Retrieval System
    
    This system is developed as part of the CSE 4739 Data Mining course assignment.
    
    ### Features
    
    - **Multilingual Support**: Search in Bangla, English, or mixed language queries
    - **Multiple Retrieval Models**:
      - BM25 (lexical)
      - TF-IDF (lexical)
      - Fuzzy Matching (approximate)
      - Semantic Retrieval (embeddings)
      - Hybrid (weighted combination)
    - **Query Processing**:
      - Language detection
      - Cross-lingual translation
      - Query expansion
      - Named entity mapping
    - **Evaluation Metrics**:
      - Precision@K
      - Recall@K
      - nDCG@K
      - MRR (Mean Reciprocal Rank)
      - MAP (Mean Average Precision)
    
    ### Data Sources
    
    **Bangla News Sites**:
    - Prothom Alo
    - BD Pratidin
    - Ittefaq
    - Jugantor
    - Kaler Kantho
    
    **English News Sites**:
    - The Daily Star
    - Dhaka Tribune
    - New Age BD
    - BD News 24
    - The Business Standard
    
    ### Technical Stack
    
    - **Python 3.8+**
    - **NLP**: spaCy, NLTK, Stanza
    - **Embeddings**: sentence-transformers (LaBSE)
    - **Translation**: deep-translator, Google Translate
    - **Web Framework**: Streamlit
    - **Visualization**: Plotly
    """)


def main():
    """Main application."""
    st.sidebar.title("🔍 CLIR System")
    st.sidebar.markdown("Cross-Lingual IR for Bangla & English")
    
    # Load components
    index = load_index()
    
    if index is None:
        st.error("⚠️ Index not found!")
        st.info("Please run the following commands first:")
        st.code("python main.py crawl\npython main.py index")
        
        # Show about page
        about_page()
        return
    
    query_processor, ranker, retrievers = load_components(index)
    
    # Navigation
    page = st.sidebar.radio(
        "Navigation",
        ["🔍 Search", "📊 Compare Retrievers", "📈 Statistics", "ℹ️ About"]
    )
    
    # Sample queries
    st.sidebar.markdown("---")
    st.sidebar.subheader("Sample Queries")
    sample_queries = [
        "বাংলাদেশ ক্রিকেট টিম",
        "Bangladesh election 2024",
        "শিক্ষা নীতি",
        "climate change impact",
        "ঢাকা city development"
    ]
    
    for sq in sample_queries:
        st.sidebar.code(sq, language=None)
    
    # Render selected page
    if page == "🔍 Search":
        search_page(index, query_processor, ranker, retrievers)
    elif page == "📊 Compare Retrievers":
        comparison_page(index, query_processor, ranker, retrievers)
    elif page == "📈 Statistics":
        stats_page(index)
    else:
        about_page()


if __name__ == "__main__":
    main()
