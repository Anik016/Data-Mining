"""
Crawl Manager - Orchestrates crawling across multiple sites
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from config import BANGLA_SITES, ENGLISH_SITES, PROCESSED_DATA_DIR

from .bangla_crawler import BanglaCrawler, ProthomAloCrawler, KalerKanthoCrawler
from .english_crawler import EnglishCrawler, DailyStarCrawler, DhakaTribuneCrawler

logger = logging.getLogger(__name__)


class CrawlManager:
    """
    Manages crawling operations across multiple news sites.
    """
    
    # Specialized crawlers for specific sites
    SPECIALIZED_CRAWLERS = {
        'prothomalo': ProthomAloCrawler,
        'kalerkantho': KalerKanthoCrawler,
        'dailystar': DailyStarCrawler,
        'dhakatribune': DhakaTribuneCrawler,
    }
    
    def __init__(self):
        self.bangla_sites = BANGLA_SITES
        self.english_sites = ENGLISH_SITES
        self.all_documents = {'bangla': [], 'english': []}
        self.crawl_stats = []
        
    def _get_crawler(self, site_id: str, site_config: Dict, language: str):
        """Get appropriate crawler for a site."""
        if site_id in self.SPECIALIZED_CRAWLERS:
            return self.SPECIALIZED_CRAWLERS[site_id](site_config)
        elif language == 'bangla':
            return BanglaCrawler(site_config)
        else:
            return EnglishCrawler(site_config)
    
    def crawl_site(self, site_id: str, site_config: Dict, language: str, 
                   max_documents: int = 500) -> List[Dict[str, Any]]:
        """
        Crawl a single site.
        
        Args:
            site_id: Site identifier
            site_config: Site configuration
            language: 'bangla' or 'english'
            max_documents: Maximum documents to collect
            
        Returns:
            List of collected documents
        """
        logger.info(f"Starting crawl for {site_config['name']} ({language})")
        
        try:
            crawler = self._get_crawler(site_id, site_config, language)
            documents = crawler.crawl(max_documents=max_documents)
            
            stats = crawler.get_stats()
            self.crawl_stats.append(stats)
            
            return documents
            
        except Exception as e:
            logger.error(f"Error crawling {site_config['name']}: {e}")
            return []
    
    def crawl_language(self, language: str, max_per_site: int = 500,
                       sites: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Crawl all sites for a language.
        
        Args:
            language: 'bangla' or 'english'
            max_per_site: Maximum documents per site
            sites: Specific sites to crawl (optional)
            
        Returns:
            List of all collected documents
        """
        site_configs = self.bangla_sites if language == 'bangla' else self.english_sites
        
        if sites:
            site_configs = {k: v for k, v in site_configs.items() if k in sites}
        
        all_docs = []
        
        for site_id, config in tqdm(site_configs.items(), desc=f"Crawling {language} sites"):
            docs = self.crawl_site(site_id, config, language, max_per_site)
            all_docs.extend(docs)
            logger.info(f"Collected {len(docs)} from {config['name']}")
        
        self.all_documents[language] = all_docs
        return all_docs
    
    def crawl_all(self, max_per_site: int = 500) -> Dict[str, List[Dict[str, Any]]]:
        """
        Crawl all configured sites for both languages.
        
        Args:
            max_per_site: Maximum documents per site
            
        Returns:
            Dictionary with 'bangla' and 'english' document lists
        """
        logger.info("Starting full crawl for all sites")
        
        # Crawl Bangla sites
        self.crawl_language('bangla', max_per_site)
        
        # Crawl English sites
        self.crawl_language('english', max_per_site)
        
        # Save combined dataset
        self.save_combined_dataset()
        
        return self.all_documents
    
    def save_combined_dataset(self) -> str:
        """
        Save all documents to a combined dataset file.
        
        Returns:
            Path to saved file
        """
        # Combine all documents
        all_docs = []
        for language, docs in self.all_documents.items():
            all_docs.extend(docs)
        
        # Save to file
        output_path = PROCESSED_DATA_DIR / 'all_documents.json'
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(all_docs, f, ensure_ascii=False, indent=2)
        
        # Save stats
        stats_path = PROCESSED_DATA_DIR / 'crawl_stats.json'
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump({
                'crawl_timestamp': datetime.now().isoformat(),
                'total_documents': len(all_docs),
                'bangla_documents': len(self.all_documents['bangla']),
                'english_documents': len(self.all_documents['english']),
                'site_stats': self.crawl_stats
            }, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(all_docs)} documents to {output_path}")
        
        return str(output_path)
    
    def load_existing_documents(self, language: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Load existing crawled documents.
        
        Args:
            language: Optional filter for language
            
        Returns:
            List of documents
        """
        all_docs_path = PROCESSED_DATA_DIR / 'all_documents.json'
        
        if all_docs_path.exists():
            with open(all_docs_path, 'r', encoding='utf-8') as f:
                docs = json.load(f)
            
            if language:
                docs = [d for d in docs if d.get('language') == language]
            
            return docs
        
        # Try loading individual files
        docs = []
        for lang in ['bangla', 'english']:
            if language and lang != language:
                continue
            
            lang_dir = PROCESSED_DATA_DIR / lang
            if lang_dir.exists():
                for file in lang_dir.glob('*_documents.json'):
                    with open(file, 'r', encoding='utf-8') as f:
                        docs.extend(json.load(f))
        
        return docs
    
    def get_dataset_stats(self) -> Dict[str, Any]:
        """Get statistics about the current dataset."""
        docs = self.load_existing_documents()
        
        if not docs:
            return {'error': 'No documents found'}
        
        bangla_docs = [d for d in docs if d.get('language') == 'bangla']
        english_docs = [d for d in docs if d.get('language') == 'english']
        
        # Category distribution
        categories = {}
        for doc in docs:
            cat = doc.get('metadata', {}).get('category', 'unknown')
            categories[cat] = categories.get(cat, 0) + 1
        
        # Source distribution
        sources = {}
        for doc in docs:
            src = doc.get('source', 'unknown')
            sources[src] = sources.get(src, 0) + 1
        
        return {
            'total_documents': len(docs),
            'bangla_documents': len(bangla_docs),
            'english_documents': len(english_docs),
            'avg_tokens_bangla': sum(d.get('tokens', 0) for d in bangla_docs) / max(len(bangla_docs), 1),
            'avg_tokens_english': sum(d.get('tokens', 0) for d in english_docs) / max(len(english_docs), 1),
            'categories': categories,
            'sources': sources,
        }


def main():
    """Main function for testing crawler."""
    import argparse
    
    parser = argparse.ArgumentParser(description='CLIR Crawler')
    parser.add_argument('--language', choices=['bangla', 'english', 'all'], default='all')
    parser.add_argument('--max-per-site', type=int, default=500)
    parser.add_argument('--sites', nargs='+', help='Specific sites to crawl')
    parser.add_argument('--stats', action='store_true', help='Show dataset statistics')
    
    args = parser.parse_args()
    
    manager = CrawlManager()
    
    if args.stats:
        stats = manager.get_dataset_stats()
        print(json.dumps(stats, indent=2))
        return
    
    if args.language == 'all':
        manager.crawl_all(args.max_per_site)
    else:
        manager.crawl_language(args.language, args.max_per_site, args.sites)
    
    # Print stats
    stats = manager.get_dataset_stats()
    print("\nCrawling Complete!")
    print(f"Total documents: {stats.get('total_documents', 0)}")
    print(f"Bangla: {stats.get('bangla_documents', 0)}")
    print(f"English: {stats.get('english_documents', 0)}")


if __name__ == '__main__':
    main()
