"""Test Tavily API - searches trusted fact-checking sources"""

import os
from tavily import AsyncTavilyClient
from sources import TRUSTED_SOURCES, get_source_bias, is_trusted_source
from typing import List, Dict

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

async def search_claim(query: str, max_results: int = 5) -> Dict:
    """
    Search a single claim/query across trusted sources
    Returns: {
        "query": str,
        "results_count": int,
        "results": [{"url": str, "title": str, "content": str, "source": str, "bias": str}, ...],
        "trusted_count": int
    }
    """
    print(f"INFO || TAVILY || Searching: {query}")
    try:
        client = AsyncTavilyClient(api_key=TAVILY_API_KEY)
        
        search_results = await client.search(
            query=query,
            search_depth="advanced",
            include_domains=TRUSTED_SOURCES,
            max_results=max_results
        )
        
        results = []
        trusted_count = 0
        
        for result in search_results.get('results', []):
            url = result['url']
            is_trusted = is_trusted_source(url)
            
            if is_trusted:
                trusted_count += 1
            
            results.append({
                "url": url,
                "title": result['title'],
                "content": result['content'],
                "source": url.split('/')[2].replace('www.', ''),
                "bias": get_source_bias(url),
                "is_trusted": is_trusted
            })
        
        print(f"INFO || TAVILY || Found {len(results)} results ({trusted_count} trusted)")
        return {
            "query": query,
            "results_count": len(results),
            "results": results,
            "trusted_count": trusted_count
        }
        
    except Exception as e:
        print(f"ERROR || TAVILY || Search failed: {e}")
        return {
            "query": query,
            "error": str(e),
            "results": [],
            "results_count": 0
        }

async def search_claim_with_entities(claim: str, queries: List[str], max_per_query: int = 3) -> Dict:
    """
    Search multiple entity-based queries from build_queries()
    Aggregates results across all queries
    """
    all_results = []
    all_sources = set()
    
    print(f"INFO || TAVILY || Starting search with {len(queries)} entity-based queries")
    
    for i, query in enumerate(queries, 1):
        search_result = await search_claim(query, max_results=max_per_query)
        
        if search_result.get('results'):
            all_results.extend(search_result['results'])
            all_sources.update([r['source'] for r in search_result['results']])
    
    # Remove duplicates by URL
    unique_results = {}
    for result in all_results:
        if result['url'] not in unique_results:
            unique_results[result['url']] = result
    
    deduped_results = list(unique_results.values())
    unique_domains = sorted(all_sources)
    trusted_count = sum(1 for r in deduped_results if r.get('is_trusted'))
    
    print(f"INFO || TAVILY || Aggregated {len(deduped_results)} unique sources ({trusted_count} trusted)")

    return {
        "claim": claim,
        "total_queries": len(queries),
        "unique_sources": unique_domains,
        "domain_count": len(unique_domains),
        "source_count": len(deduped_results),
        "result_count": len(deduped_results),
        "results": deduped_results,
        "trusted_count": sum(1 for r in deduped_results if r.get('is_trusted'))
    }

def print_search_results(search_result: Dict):
    """Pretty print search results"""
    print(f"\n{'━' * 70}")
    print(f"📰 Sources Found: {search_result.get('results_count', 0)}")
    print(f"✅ Trusted Sources: {search_result.get('trusted_count', 0)}")
    print(f"{'━' * 70}")
    
    for r in search_result.get('results', []):
        trusted_badge = "✅ TRUSTED" if r.get('is_trusted') else "⚠️  EXTERNAL"
        print(f"\n{trusted_badge}")
        print(f"📌 Source: {r['source']} ({r['bias']})")
        print(f"📝 Title: {r['title']}")
        print(f"📄 Content: {r['content']}")
        print(f"🔗 URL: {r['url']}")

