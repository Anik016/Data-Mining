"""
Inverted Index - Core indexing data structure for document retrieval
"""

import json
import math
import pickle
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any
from dataclasses import dataclass, field, asdict

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import INDEX_DIR, INDEX_CONFIG
from src.preprocessing import TextCleaner, MultilingualTokenizer


@dataclass
class Document:
    """Document representation with metadata."""
    doc_id: str
    title: str
    body: str
    url: str
    date: str
    language: str
    source: str
    tokens: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PostingEntry:
    """Posting list entry for a term."""
    doc_id: str
    term_frequency: int
    positions: List[int] = field(default_factory=list)


class InvertedIndex:
    """
    Inverted index for multilingual document retrieval.
    
    Supports:
    - Term-to-document mapping
    - Term frequency storage
    - Position indexing (optional)
    - IDF computation
    - Separate indices for Bangla and English
    """
    
    def __init__(self, 
                 name: str = "main",
                 store_positions: bool = True,
                 store_frequencies: bool = True):
        """
        Initialize inverted index.
        
        Args:
            name: Index name for file storage
            store_positions: Whether to store term positions
            store_frequencies: Whether to store term frequencies
        """
        self.name = name
        self.store_positions = store_positions
        self.store_frequencies = store_frequencies
        
        # Core data structures
        self.index: Dict[str, List[PostingEntry]] = defaultdict(list)
        self.documents: Dict[str, Document] = {}
        self.doc_lengths: Dict[str, int] = {}
        self.doc_vectors: Dict[str, Dict[str, float]] = {}
        
        # Statistics
        self.total_docs = 0
        self.total_terms = 0
        self.avg_doc_length = 0.0
        self.vocabulary: Set[str] = set()
        
        # Document frequency for IDF
        self.doc_frequencies: Dict[str, int] = defaultdict(int)
        
        # Language-specific indices
        self.bangla_docs: Set[str] = set()
        self.english_docs: Set[str] = set()
        
        # Preprocessors
        self.cleaner = TextCleaner()
        self.tokenizer = MultilingualTokenizer()
        
        # Index directory
        self.index_dir = INDEX_DIR / name
        self.index_dir.mkdir(parents=True, exist_ok=True)
    
    def add_document(self, doc: Dict[str, Any]) -> str:
        """
        Add a document to the index.
        
        Args:
            doc: Document dictionary with required fields
            
        Returns:
            Document ID
        """
        doc_id = doc.get('id', str(len(self.documents)))
        
        # Create Document object
        document = Document(
            doc_id=doc_id,
            title=doc.get('title', ''),
            body=doc.get('body', ''),
            url=doc.get('url', ''),
            date=doc.get('date', ''),
            language=doc.get('language', 'english'),
            source=doc.get('source', ''),
            tokens=doc.get('tokens', 0),
            metadata=doc.get('metadata', {})
        )
        
        # Store document
        self.documents[doc_id] = document
        
        # Track by language
        if document.language == 'bangla':
            self.bangla_docs.add(doc_id)
        else:
            self.english_docs.add(doc_id)
        
        # Clean and tokenize
        text = f"{document.title} {document.body}"
        cleaned_text = self.cleaner.clean(text, document.language)
        tokens = self.tokenizer.tokenize(cleaned_text, document.language)
        
        # Store document length
        self.doc_lengths[doc_id] = len(tokens)
        
        # Build index
        term_positions: Dict[str, List[int]] = defaultdict(list)
        term_frequencies: Dict[str, int] = defaultdict(int)
        
        for position, token in enumerate(tokens):
            term_frequencies[token] += 1
            if self.store_positions:
                term_positions[token].append(position)
        
        # Update inverted index
        for term, freq in term_frequencies.items():
            # Create posting entry
            entry = PostingEntry(
                doc_id=doc_id,
                term_frequency=freq,
                positions=term_positions[term] if self.store_positions else []
            )
            
            self.index[term].append(entry)
            self.vocabulary.add(term)
            
            # Update document frequency
            self.doc_frequencies[term] += 1
        
        # Store document TF vector
        self.doc_vectors[doc_id] = dict(term_frequencies)
        
        self.total_docs += 1
        
        return doc_id
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> List[str]:
        """
        Add multiple documents to the index.
        
        Args:
            documents: List of document dictionaries
            
        Returns:
            List of document IDs
        """
        doc_ids = []
        for doc in documents:
            doc_id = self.add_document(doc)
            doc_ids.append(doc_id)
        
        # Update statistics
        self._update_statistics()
        
        return doc_ids
    
    def _update_statistics(self):
        """Update index statistics."""
        self.total_terms = len(self.vocabulary)
        if self.total_docs > 0:
            self.avg_doc_length = sum(self.doc_lengths.values()) / self.total_docs
    
    def get_posting_list(self, term: str) -> List[PostingEntry]:
        """
        Get posting list for a term.
        
        Args:
            term: Search term
            
        Returns:
            List of PostingEntry objects
        """
        return self.index.get(term, [])
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """Get document by ID."""
        return self.documents.get(doc_id)
    
    def get_documents_containing(self, term: str) -> List[str]:
        """
        Get all document IDs containing a term.
        
        Args:
            term: Search term
            
        Returns:
            List of document IDs
        """
        posting_list = self.get_posting_list(term)
        return [entry.doc_id for entry in posting_list]
    
    def get_term_frequency(self, term: str, doc_id: str) -> int:
        """
        Get term frequency in a document.
        
        Args:
            term: Term to look up
            doc_id: Document ID
            
        Returns:
            Term frequency (0 if not found)
        """
        posting_list = self.get_posting_list(term)
        for entry in posting_list:
            if entry.doc_id == doc_id:
                return entry.term_frequency
        return 0
    
    def get_document_frequency(self, term: str) -> int:
        """
        Get document frequency of a term (number of docs containing term).
        
        Args:
            term: Term to look up
            
        Returns:
            Document frequency
        """
        return self.doc_frequencies.get(term, 0)
    
    def get_idf(self, term: str) -> float:
        """
        Calculate IDF for a term.
        
        Args:
            term: Term to calculate IDF for
            
        Returns:
            IDF value
        """
        df = self.get_document_frequency(term)
        if df == 0:
            return 0.0
        return math.log((self.total_docs + 1) / (df + 1)) + 1
    
    def get_tfidf(self, term: str, doc_id: str) -> float:
        """
        Calculate TF-IDF for a term in a document.
        
        Args:
            term: Term
            doc_id: Document ID
            
        Returns:
            TF-IDF value
        """
        tf = self.get_term_frequency(term, doc_id)
        if tf == 0:
            return 0.0
        
        # Use log normalization for TF
        tf_normalized = 1 + math.log(tf)
        idf = self.get_idf(term)
        
        return tf_normalized * idf
    
    def get_documents_by_language(self, language: str) -> List[str]:
        """
        Get all document IDs for a language.
        
        Args:
            language: 'bangla' or 'english'
            
        Returns:
            List of document IDs
        """
        if language == 'bangla':
            return list(self.bangla_docs)
        else:
            return list(self.english_docs)
    
    def search(self, terms: List[str], 
               language: Optional[str] = None,
               operator: str = 'OR') -> List[str]:
        """
        Search for documents containing terms.
        
        Args:
            terms: List of search terms
            language: Optional language filter
            operator: 'AND' or 'OR'
            
        Returns:
            List of matching document IDs
        """
        if not terms:
            return []
        
        # Get documents for each term
        doc_sets = []
        for term in terms:
            doc_ids = set(self.get_documents_containing(term))
            if language:
                lang_docs = self.bangla_docs if language == 'bangla' else self.english_docs
                doc_ids = doc_ids.intersection(lang_docs)
            doc_sets.append(doc_ids)
        
        # Combine based on operator
        if operator == 'AND':
            result = doc_sets[0]
            for doc_set in doc_sets[1:]:
                result = result.intersection(doc_set)
        else:  # OR
            result = set()
            for doc_set in doc_sets:
                result = result.union(doc_set)
        
        return list(result)
    
    def save(self) -> str:
        """
        Save index to disk.
        
        Returns:
            Path to saved index
        """
        # Save main index
        index_file = self.index_dir / 'index.pkl'
        with open(index_file, 'wb') as f:
            pickle.dump({
                'index': dict(self.index),
                'doc_frequencies': dict(self.doc_frequencies),
                'vocabulary': self.vocabulary,
                'doc_lengths': self.doc_lengths,
                'doc_vectors': self.doc_vectors,
                'bangla_docs': self.bangla_docs,
                'english_docs': self.english_docs,
                'total_docs': self.total_docs,
                'total_terms': self.total_terms,
                'avg_doc_length': self.avg_doc_length,
            }, f)
        
        # Save documents separately (as JSON for readability)
        docs_file = self.index_dir / 'documents.json'
        docs_dict = {doc_id: doc.to_dict() for doc_id, doc in self.documents.items()}
        with open(docs_file, 'w', encoding='utf-8') as f:
            json.dump(docs_dict, f, ensure_ascii=False, indent=2)
        
        return str(self.index_dir)
    
    def load(self) -> bool:
        """
        Load index from disk.
        
        Returns:
            True if successful, False otherwise
        """
        index_file = self.index_dir / 'index.pkl'
        docs_file = self.index_dir / 'documents.json'
        
        if not index_file.exists() or not docs_file.exists():
            return False
        
        try:
            # Load main index
            with open(index_file, 'rb') as f:
                data = pickle.load(f)
            
            self.index = defaultdict(list, data['index'])
            self.doc_frequencies = defaultdict(int, data['doc_frequencies'])
            self.vocabulary = data['vocabulary']
            self.doc_lengths = data['doc_lengths']
            self.doc_vectors = data['doc_vectors']
            self.bangla_docs = data['bangla_docs']
            self.english_docs = data['english_docs']
            self.total_docs = data['total_docs']
            self.total_terms = data['total_terms']
            self.avg_doc_length = data['avg_doc_length']
            
            # Load documents
            with open(docs_file, 'r', encoding='utf-8') as f:
                docs_dict = json.load(f)
            
            self.documents = {
                doc_id: Document(**doc_data) 
                for doc_id, doc_data in docs_dict.items()
            }
            
            return True
            
        except Exception as e:
            print(f"Error loading index: {e}")
            return False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get index statistics."""
        return {
            'name': self.name,
            'total_documents': self.total_docs,
            'total_terms': self.total_terms,
            'vocabulary_size': len(self.vocabulary),
            'avg_document_length': self.avg_doc_length,
            'bangla_documents': len(self.bangla_docs),
            'english_documents': len(self.english_docs),
            'store_positions': self.store_positions,
        }
    
    def clear(self):
        """Clear the index."""
        self.index.clear()
        self.documents.clear()
        self.doc_lengths.clear()
        self.doc_vectors.clear()
        self.doc_frequencies.clear()
        self.vocabulary.clear()
        self.bangla_docs.clear()
        self.english_docs.clear()
        self.total_docs = 0
        self.total_terms = 0
        self.avg_doc_length = 0.0
