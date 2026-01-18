"""
English News Crawler - Crawler implementations for English news sites
"""

import re
from datetime import datetime
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup

from .base_crawler import BaseCrawler


class EnglishCrawler(BaseCrawler):
    """
    Crawler for English news websites.
    Handles English-specific text extraction.
    """
    
    def __init__(self, site_config: Dict[str, Any]):
        super().__init__(site_config, language='english')
        
    def extract_article_links(self, soup: BeautifulSoup, section_url: str) -> List[str]:
        """
        Extract article links from section page.
        """
        links = []
        
        # Common patterns for article links
        article_selectors = [
            'article a[href]',
            '.news-item a[href]',
            '.story-card a[href]',
            '.headline a[href]',
            '.card-content a[href]',
            'h2 a[href]',
            'h3 a[href]',
            '.post-title a[href]',
            '.entry-title a[href]',
        ]
        
        for selector in article_selectors:
            for link in soup.select(selector):
                href = link.get('href')
                if href:
                    full_url = urljoin(self.base_url, href)
                    if self._is_valid_article_url(full_url):
                        links.append(full_url)
        
        # Also search for links with news patterns
        for link in soup.find_all('a', href=True):
            href = link['href']
            full_url = urljoin(self.base_url, href)
            if self._is_valid_article_url(full_url) and full_url not in links:
                links.append(full_url)
        
        return list(set(links))[:100]
    
    def _is_valid_article_url(self, url: str) -> bool:
        """Check if URL is likely an article page."""
        parsed = urlparse(url)
        
        if not url.startswith(self.base_url):
            return False
        
        # Exclude common non-article patterns
        exclude_patterns = [
            '/tag/', '/category/', '/author/', '/page/',
            '/search', '/login', '/register', '/about',
            '.jpg', '.png', '.gif', '.pdf', '.mp4',
            '/rss', '/feed', '/sitemap', '/contact',
            '/video/', '/gallery/', '/photo/'
        ]
        
        for pattern in exclude_patterns:
            if pattern in url.lower():
                return False
        
        # Should have reasonable path depth
        path_parts = [p for p in parsed.path.split('/') if p]
        if len(path_parts) < 2:
            return False
        
        return True
    
    def extract_article_content(self, soup: BeautifulSoup, url: str) -> Optional[Dict[str, Any]]:
        """
        Extract article content from page.
        """
        try:
            title = self._extract_title(soup)
            if not title:
                return None
            
            body = self._extract_body(soup)
            if not body or len(body) < 100:
                return None
            
            date = self._extract_date(soup)
            author = self._extract_author(soup)
            category = self._extract_category(soup, url)
            
            return {
                'title': title,
                'body': body,
                'date': date,
                'author': author,
                'category': category,
                'tags': self._extract_tags(soup),
            }
            
        except Exception as e:
            return None
    
    def _extract_title(self, soup: BeautifulSoup) -> Optional[str]:
        """Extract article title."""
        title_selectors = [
            'h1.title',
            'h1.headline',
            'h1.entry-title',
            'h1.post-title',
            'h1.article-title',
            'article h1',
            '.story-title h1',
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
                                   'aside', 'advertisement', 'iframe', 'noscript']):
            tag.decompose()
        
        content_selectors = [
            'article .content',
            '.article-body',
            '.story-content',
            '.entry-content',
            '.post-content',
            '.news-body',
            '.article-content',
            'article',
        ]
        
        for selector in content_selectors:
            content = soup.select_one(selector)
            if content:
                # Get all paragraphs within content
                paragraphs = content.find_all('p')
                if paragraphs:
                    text = '\n\n'.join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))
                    if text and len(text) > 100:
                        return self._clean_text(text)
        
        # Fallback: all paragraphs
        paragraphs = soup.find_all('p')
        text = '\n\n'.join(p.get_text(strip=True) for p in paragraphs if p.get_text(strip=True))
        
        if len(text) > 100:
            return self._clean_text(text)
        
        return None
    
    def _extract_date(self, soup: BeautifulSoup) -> str:
        """Extract publication date."""
        date_metas = [
            ('meta', {'property': 'article:published_time'}),
            ('meta', {'name': 'pubdate'}),
            ('meta', {'name': 'publish-date'}),
            ('time', {'datetime': True}),
        ]
        
        for tag, attrs in date_metas:
            elem = soup.find(tag, attrs)
            if elem:
                date_str = elem.get('content') or elem.get('datetime')
                if date_str:
                    return date_str
        
        date_selectors = [
            '.date', '.published-date', '.post-date',
            '.article-date', 'time', '.timestamp', '.meta-date'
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
            '.writer-name', '.contributor'
        ]
        
        for selector in author_selectors:
            elem = soup.select_one(selector)
            if elem:
                return elem.get_text(strip=True)
        
        # Try meta tag
        author_meta = soup.find('meta', attrs={'name': 'author'})
        if author_meta:
            return author_meta.get('content')
        
        return None
    
    def _extract_category(self, soup: BeautifulSoup, url: str) -> Optional[str]:
        """Extract article category."""
        # From URL
        path_parts = urlparse(url).path.split('/')
        if len(path_parts) > 1:
            category = path_parts[1]
            if category and len(category) > 2 and category not in ['news', 'article', 'story']:
                return category
        
        # From page
        category_elem = soup.select_one('.category, .section-name, .breadcrumb a')
        if category_elem:
            return category_elem.get_text(strip=True)
        
        return None
    
    def _extract_tags(self, soup: BeautifulSoup) -> List[str]:
        """Extract article tags."""
        tags = []
        tag_elements = soup.select('.tags a, .tag-list a, .article-tags a')
        
        for elem in tag_elements:
            tag = elem.get_text(strip=True)
            if tag:
                tags.append(tag)
        
        return tags[:10]  # Limit tags
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation
        text = re.sub(r'[^\w\s.,!?\-\'"():;]', ' ', text)
        
        # Remove multiple spaces
        text = re.sub(r' +', ' ', text)
        
        return text.strip()


class DailyStarCrawler(EnglishCrawler):
    """Specialized crawler for The Daily Star."""
    
    def extract_article_content(self, soup: BeautifulSoup, url: str) -> Optional[Dict[str, Any]]:
        """Extract content with Daily Star specific selectors."""
        try:
            # Daily Star specific selectors
            title_elem = soup.select_one('h1.title, .article-header h1, .news-headline')
            if not title_elem:
                return super().extract_article_content(soup, url)
            
            title = title_elem.get_text(strip=True)
            
            # Body content
            body_elem = soup.select_one('.article-content, .news-content, .story-body')
            if body_elem:
                paragraphs = body_elem.find_all('p')
                body = '\n\n'.join(p.get_text(strip=True) for p in paragraphs)
            else:
                return super().extract_article_content(soup, url)
            
            if not body or len(body) < 100:
                return None
            
            return {
                'title': title,
                'body': self._clean_text(body),
                'date': self._extract_date(soup),
                'author': self._extract_author(soup),
                'category': self._extract_category(soup, url),
                'tags': self._extract_tags(soup),
            }
            
        except Exception:
            return super().extract_article_content(soup, url)


class DhakaTribuneCrawler(EnglishCrawler):
    """Specialized crawler for Dhaka Tribune."""
    
    def extract_article_content(self, soup: BeautifulSoup, url: str) -> Optional[Dict[str, Any]]:
        """Extract content with Dhaka Tribune specific selectors."""
        try:
            title_elem = soup.select_one('h1.title, article h1, .story-headline')
            if not title_elem:
                return super().extract_article_content(soup, url)
            
            title = title_elem.get_text(strip=True)
            
            body_elem = soup.select_one('.story-content, .article-body, .content-body')
            if body_elem:
                paragraphs = body_elem.find_all('p')
                body = '\n\n'.join(p.get_text(strip=True) for p in paragraphs)
            else:
                return super().extract_article_content(soup, url)
            
            if not body or len(body) < 100:
                return None
            
            return {
                'title': title,
                'body': self._clean_text(body),
                'date': self._extract_date(soup),
                'author': self._extract_author(soup),
                'category': self._extract_category(soup, url),
                'tags': self._extract_tags(soup),
            }
            
        except Exception:
            return super().extract_article_content(soup, url)
