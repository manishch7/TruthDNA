"""Fetch Top-10 latest headlines via Tavily and run them through the pipeline."""
import asyncio
from typing import List, Dict

from tavily_client import search_claim
from pipeline import MisinformationTracker


async def fetch_top_headlines(limit: int = 10) -> List[Dict]:
    """Use Tavily searches to collect recent headlines from trusted sources."""
    queries = [
        "latest news",
        "top headlines",
        "breaking news",
        "today's news",
        "news today",
    ]

    seen_titles = set()
    headlines = []

    for q in queries:
        res = await search_claim(q, max_results=20)
        for r in res.get("results", []):
            title = r.get("title") or r.get("url")
            if not title:
                continue
            if title in seen_titles:
                continue
            seen_titles.add(title)
            headlines.append({"title": title, "url": r.get("url"), "source": r.get("source")})
            if len(headlines) >= limit:
                return headlines[:limit]

    return headlines[:limit]


async def main():
    print("INFO || TOP10 || Fetching top headlines via Tavily")
    headlines = await fetch_top_headlines(10)
    if not headlines:
        print("WARNING || TOP10 || No headlines found")
        return

    print(f"INFO || TOP10 || Retrieved {len(headlines)} headlines")

    tracker = MisinformationTracker()
    await tracker.connect()

    results = []
    for i, h in enumerate(headlines, 1):
        print(f"\n=== [{i}/{len(headlines)}] {h['title']} ({h.get('source')}) ===")
        result = await tracker.process_text_claim(h["title"], verbose=False)
        results.append(result)

    learning_report = await tracker.generate_learning_report()
    tracker.generate_html_report(results, "top10_news_report.html", learning_report=learning_report)
    print("INFO || TOP10 || Report saved to top10_news_report.html")

    await tracker.close()


if __name__ == "__main__":
    asyncio.run(main())
