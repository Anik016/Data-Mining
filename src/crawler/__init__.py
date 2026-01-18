"""
Crawler Package - Web crawling for Bangla and English news sites
"""

from .base_crawler import BaseCrawler
from .bangla_crawler import BanglaCrawler
from .english_crawler import EnglishCrawler
from .crawl_manager import CrawlManager

__all__ = ['BaseCrawler', 'BanglaCrawler', 'EnglishCrawler', 'CrawlManager']
