"""
Bangla News Crawler - Crawler implementations for Bangla news sites
"""

import re
from datetime import datetime
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from .base_crawler import BaseCrawler


class BanglaCrawler(BaseCrawler):
    """
    Crawler for Bangla news websites.
    Handles Bangla-specific text extraction and encoding.
    """
    
    def __init__(self, site_config: Dict[str, Any]):
        super().__init__(site_config, language='bangla')
        
    def extract_article_links(self, soup: BeautifulSoup, section_url: str) -> List[str]:
        """
        Extract article links from section page.
        Generic implementation that works for most news sites.
        """
        links = []
        
        # Common patterns for article links
        article_selectors = [
            'article a[href]',
            '.news-item a[href]',
            '.story-card a[href]',
            '.headline a[href]',
            '.content-card a[href]',
            'h2 a[href]',
            'h3 a[href]',
            '.title a[href]',
        ]
        
        for selector in article_selectors:
            for link in soup.select(selector):
                href = link.get('href')
                if href:
                    full_url = urljoin(self.base_url, href)
                    if self._is_valid_article_url(full_url):
                        links.append(full_url)
        
        # Also find links with article patterns in href
        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(self.base_url, href)
            if self._is_valid_article_url(full_url) and full_url not in links:
                links.append(full_url)
        
        return list(set(links))[:100]  # Limit per section
    
    def _is_valid_article_url(self, url: str) -> bool:
        """Check if URL is likely an article page."""
        parsed = urlparse(url)
        
        # Must be from same domain
        if not url.startswith(self.base_url):
            return False
        
        # Exclude common non-article patterns
        exclude_patterns = [
            '/tag/', '/category/', '/author/', '/page/',
            '/search', '/login', '/register', '/about',
            '.jpg', '.png', '.gif', '.pdf', '.mp4',
            '/rss', '/feed', '/sitemap'
        ]
        
        for pattern in exclude_patterns:
            if pattern in url.lower():
                return False
        
        # Should have reasonable path depth (likely article)
        path_parts = [p for p in parsed.path.split('/') if p]
        if len(path_parts) < 2:
            return False
        
        return True
    
    def extract_article_content(self, soup: BeautifulSoup, url: str) -> Optional[Dict[str, Any]]:
        """
        Extract article content from page.
        Uses multiple extraction strategies.
        """
        try:
            # Extract title
            title = self._extract_title(soup)
            if not title:
                return None
            
            # Extract body
            body = self._extract_body(soup)
            if not body or len(body) < 100:
                return None
            
            # Extract date
            date = self._extract_date(soup)
            
            # Extract additional metadata
            author = self._extract_author(soup)
            category = self._extract_category(soup, url)
            
            return {
                'title': title,
                'body': body,
                'date': date,
                'author': author,
                'category': category,
                'tags': [],
            }
            
        except Exception as e:
            return None
    
    def _extract_title(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract article title."""
        # Try multiple selectors
        title_selectors = [
            'h1.title',
            'h1.headline',
            'h1.entry-title',
            'article h1',
            '.article-title h1',
            '.story-title',
            'h1',
        ]
        
        for selector in title_selectors:
            elem = soup.select_one(selector)
            if elem:
                title = elem.get_text(strip=True)
                if title and len(title) > 5:
                    return title
        
        # Try meta tags
        og_title = soup.find('meta', property='og:title')
        if og_title:
            return og_title.get('content', '').strip()
        
        return None
    
    def _extract_body(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract article body text."""
        # Remove unwanted elements
        for tag in soup.find_all(['script', 'style', 'nav', 'header', 'footer', 
                                   'aside', 'advertisement', 'iframe']):
            tag.decompose()
        
        # Try multiple content selectors
        content_selectors = [
            'article .content',
            '.article-body',
            '.story-content',
            '.entry-content',
            '.post-content',
            '.news-content',
            'article p',
            '.content-area',
        ]
        
        for selector in content_selectors:
            content = soup.select(selector)
            if content:
                if selector.endswith(' p'):
                    # Multiple paragraphs
                    paragraphs = [p.get_text(strip=True) for p in content]
                    text = '\n\n'.join(p for p in paragraphs if p)
                else:
                    # Single container
                    text = content[0].get_text(separator='\n', strip=True)
                
                if text and len(text) > 100:
                    return self._clean_text(text)
        
        # Fallback: get all paragraphs
        paragraphs = soup.find_all('p')
        text = '\n\n'.join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))
        
        if len(text) > 100:
            return self._clean_text(text)
        
        return None
    
    def _extract_date(self, soup: BeautifulSoup) -> str:
        """Extract publication date."""
        # Try meta tags first
        date_metas = [
            ('meta', {'property': 'article:published_time'}),
            ('meta', {'name': 'pubdate'}),
            ('meta', {'name': 'date'}),
            ('time', {'datetime': True}),
        ]
        
        for tag, attrs in date_metas:
            elem = soup.find(tag, attrs)
            if elem:
                date_str = elem.get('content') or elem.get('datetime')
                if date_str:
                    return date_str
        
        # Try common date patterns in text
        date_selectors = [
            '.date', '.published-date', '.post-date',
            '.article-date', 'time', '.timestamp'
        ]
        
        for selector in date_selectors:
            elem = soup.select_one(selector)
            if elem:
                return elem.get_text(strip=True)
        
        return datetime.now().isoformat()
    
    def _extract_author(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract author name."""
        author_selectors = [
            '.author-name', '.byline', '.author',
            'meta[name="author"]', 'meta[property="article:author"]'
        ]
        
        for selector in author_selectors:
            if selector.startswith('meta'):
                elem = soup.select_one(selector)
                if elem:
                    return elem.get('content')
            else:
                elem = soup.select_one(selector)
                if elem:
                    return elem.get_text(strip=True)
        
        return None
    
    def _extract_category(self, soup: BeautifulSoup, url: str) -> Optional[str]:
        """Extract article category."""
        # Try to get from URL path
        path_parts = urlparse(url).path.split('/')
        if len(path_parts) > 1:
            category = path_parts[1]
            if category and len(category) > 2:
                return category
        
        # Try meta tags
        category_elem = soup.select_one('.category, .section-name, meta[property="article:section"]')
        if category_elem:
            return category_elem.get('content') or category_elem.get_text(strip=True)
        
        return None
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep Bangla
        text = re.sub(r'[^\u0980-\u09FF\s\w.,!?।\-\'"()]', ' ', text)
        
        # Remove multiple spaces
        text = re.sub(r' +', ' ', text)
        
        return text.strip()


class ProthomAloCrawler(BanglaCrawler):
    """Specialized crawler for Prothom Alo."""
    
    def extract_article_content(self, soup: BeautifulSoup, url: str) -> Optional[Dict[str, Any]]:
        """Extract content with Prothom Alo specific selectors."""
        try:
            # Prothom Alo specific selectors
            title_elem = soup.select_one('h1.title, h1.story-title, .headline-title')
            if not title_elem:
                return super().extract_article_content(soup, url)
            
            title = title_elem.get_text(strip=True)
            
            # Body content
            body_elem = soup.select_one('.story-content, .article-content, .story-element-text')
            if body_elem:
                body = body_elem.get_text(separator='\n', strip=True)
            else:
                # Fallback to paragraphs
                paragraphs = soup.select('.story-content p, article p')
                body = '\n\n'.join(p.get_text(strip=True) for p in paragraphs)
            
            if not body or len(body) < 100:
                return None
            
            return {
                'title': title,
                'body': self._clean_text(body),
                'date': self._extract_date(soup),
                'author': self._extract_author(soup),
                'category': self._extract_category(soup, url),
                'tags': [],
            }
            
        except Exception:
            return super().extract_article_content(soup, url)


class KalerKanthoCrawler(BanglaCrawler):
    """Specialized crawler for Kaler Kantho."""
    
    def extract_article_content(self, soup: BeautifulSoup, url: str) -> Optional[Dict[str, Any]]:
        """Extract content with Kaler Kantho specific selectors."""
        try:
            title_elem = soup.select_one('h1.headline, .news-title h1, article h1')
            if not title_elem:
                return super().extract_article_content(soup, url)
            
            title = title_elem.get_text(strip=True)
            
            body_elem = soup.select_one('.news-content, .some_class, article .content')
            if body_elem:
                body = body_elem.get_text(separator='\n', strip=True)
            else:
                paragraphs = soup.select('article p, .news-content p')
                body = '\n\n'.join(p.get_text(strip=True) for p in paragraphs)
            
            if not body or len(body) < 100:
                return None
            
            return {
                'title': title,
                'body': self._clean_text(body),
                'date': self._extract_date(soup),
                'author': self._extract_author(soup),
                'category': self._extract_category(soup, url),
                'tags': [],
            }
            
        except Exception:
            return super().extract_article_content(soup, url)
