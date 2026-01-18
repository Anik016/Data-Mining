"""
Base Crawler - Abstract base class for web crawlers
"""

import os
import re
import json
import time
import logging
import hashlib
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
from fake_useragent import UserAgent
from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import CRAWL_CONFIG, RAW_DATA_DIR, PROCESSED_DATA_DIR

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseCrawler(ABC):
    """
    Abstract base class for web crawlers.
    Provides common functionality for crawling news websites.
    """
    
    def __init__(self, site_config: Dict[str, Any], language: str):
        """
        Initialize the crawler with site configuration.
        
        Args:
            site_config: Dictionary containing site-specific configuration
            language: 'bangla' or 'english'
        """
        self.site_config = site_config
        self.language = language
        self.base_url = site_config['base_url']
        self.site_name = site_config['name']
        self.news_sections = site_config.get('news_sections', [])
        self.encoding = site_config.get('encoding', 'utf-8')
        
        # Crawl settings
        self.delay = CRAWL_CONFIG['delay_between_requests']
        self.max_retries = CRAWL_CONFIG['max_retries']
        self.timeout = CRAWL_CONFIG['timeout']
        self.max_documents = CRAWL_CONFIG['max_documents_per_site']
        
        # Initialize session
        self.session = requests.Session()
        self.ua = UserAgent()
        
        # Storage
        self.crawled_urls = set()
        self.documents = []
        self.errors = []
        
        # Create output directories
        self.raw_dir = RAW_DATA_DIR / language / self._get_site_id()
        self.processed_dir = PROCESSED_DATA_DIR / language
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
    def _get_site_id(self) -> str:
        """Get a clean site identifier."""
        return re.sub(r'[^a-z0-9]', '_', self.site_name.lower())
    
    def _get_headers(self) -> Dict[str, str]:
        """Get request headers with rotating user agent."""
        return {
            'User-Agent': self.ua.random,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5,bn;q=0.3',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
    
    def _make_request(self, url: str) -> Optional[requests.Response]:
        """
        Make an HTTP request with retry logic.
        
        Args:
            url: URL to fetch
            
        Returns:
            Response object or None if failed
        """
        for attempt in range(self.max_retries):
            try:
                response = self.session.get(
                    url,
                    headers=self._get_headers(),
                    timeout=self.timeout
                )
                response.raise_for_status()
                response.encoding = self.encoding
                return response
            except requests.RequestException as e:
                logger.warning(f"Attempt {attempt + 1} failed for {url}: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.delay * (attempt + 1))
        
        self.errors.append({
            'url': url,
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        })
        return None
    
    def _get_url_hash(self, url: str) -> str:
        """Generate a unique hash for a URL."""
        return hashlib.md5(url.encode()).hexdigest()[:12]
    
    def _save_raw_html(self, url: str, html: str) -> str:
        """
        Save raw HTML to disk.
        
        Args:
            url: Source URL
            html: HTML content
            
        Returns:
            Path to saved file
        """
        filename = f"{self._get_url_hash(url)}.html"
        filepath = self.raw_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(html)
        
        return str(filepath)
    
    @abstractmethod
    def extract_article_links(self, soup: BeautifulSoup, section_url: str) -> List[str]:
        """
        Extract article links from a section page.
        Must be implemented by subclasses.
        
        Args:
            soup: BeautifulSoup object of the page
            section_url: URL of the section page
            
        Returns:
            List of article URLs
        """
        pass
    
    @abstractmethod
    def extract_article_content(self, soup: BeautifulSoup, url: str) -> Optional[Dict[str, Any]]:
        """
        Extract article content from an article page.
        Must be implemented by subclasses.
        
        Args:
            soup: BeautifulSoup object of the page
            url: URL of the article
            
        Returns:
            Dictionary with article data or None if extraction failed
        """
        pass
    
    def _count_tokens(self, text: str) -> int:
        """Count tokens in text (simple whitespace tokenization)."""
        return len(text.split())
    
    def _create_document(self, article_data: Dict[str, Any], url: str) -> Dict[str, Any]:
        """
        Create a standardized document from extracted article data.
        
        Args:
            article_data: Extracted article content
            url: Source URL
            
        Returns:
            Standardized document dictionary
        """
        body = article_data.get('body', '')
        
        return {
            'id': self._get_url_hash(url),
            'title': article_data.get('title', ''),
            'body': body,
            'url': url,
            'date': article_data.get('date', datetime.now().isoformat()),
            'language': self.language,
            'source': self.site_name,
            'tokens': self._count_tokens(body),
            'metadata': {
                'author': article_data.get('author'),
                'category': article_data.get('category'),
                'tags': article_data.get('tags', []),
                'crawl_timestamp': datetime.now().isoformat(),
            }
        }
    
    def crawl_section(self, section_path: str) -> List[Dict[str, Any]]:
        """
        Crawl a news section and extract articles.
        
        Args:
            section_path: Path to the section (e.g., '/bangladesh')
            
        Returns:
            List of extracted documents
        """
        section_url = urljoin(self.base_url, section_path)
        logger.info(f"Crawling section: {section_url}")
        
        response = self._make_request(section_url)
        if not response:
            return []
        
        soup = BeautifulSoup(response.text, 'lxml')
        article_links = self.extract_article_links(soup, section_url)
        
        logger.info(f"Found {len(article_links)} article links in {section_path}")
        
        section_documents = []
        for link in tqdm(article_links, desc=f"Processing {section_path}"):
            if link in self.crawled_urls:
                continue
            
            if len(self.documents) >= self.max_documents:
                break
            
            time.sleep(self.delay)  # Rate limiting
            
            article_response = self._make_request(link)
            if not article_response:
                continue
            
            # Save raw HTML
            if CRAWL_CONFIG['save_raw_html']:
                self._save_raw_html(link, article_response.text)
            
            article_soup = BeautifulSoup(article_response.text, 'lxml')
            article_data = self.extract_article_content(article_soup, link)
            
            if article_data and article_data.get('body'):
                document = self._create_document(article_data, link)
                section_documents.append(document)
                self.crawled_urls.add(link)
        
        return section_documents
    
    def crawl(self, max_documents: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Crawl all sections and collect documents.
        
        Args:
            max_documents: Maximum number of documents to collect
            
        Returns:
            List of all collected documents
        """
        if max_documents:
            self.max_documents = max_documents
        
        logger.info(f"Starting crawl for {self.site_name} ({self.language})")
        logger.info(f"Target: {self.max_documents} documents")
        
        for section in self.news_sections:
            if len(self.documents) >= self.max_documents:
                break
            
            section_docs = self.crawl_section(section)
            self.documents.extend(section_docs)
            
            logger.info(f"Total documents collected: {len(self.documents)}")
        
        logger.info(f"Crawl complete. Collected {len(self.documents)} documents.")
        
        # Save documents
        self.save_documents()
        
        return self.documents
    
    def save_documents(self) -> str:
        """
        Save collected documents to JSON file.
        
        Returns:
            Path to saved file
        """
        filename = f"{self._get_site_id()}_documents.json"
        filepath = self.processed_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.documents, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(self.documents)} documents to {filepath}")
        
        # Save errors log
        if self.errors:
            error_file = self.processed_dir / f"{self._get_site_id()}_errors.json"
            with open(error_file, 'w', encoding='utf-8') as f:
                json.dump(self.errors, f, ensure_ascii=False, indent=2)
        
        return str(filepath)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get crawling statistics."""
        return {
            'site': self.site_name,
            'language': self.language,
            'documents_collected': len(self.documents),
            'urls_crawled': len(self.crawled_urls),
            'errors': len(self.errors),
            'sections_crawled': len(self.news_sections),
        }
