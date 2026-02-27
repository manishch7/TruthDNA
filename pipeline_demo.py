"""Run complete TruthDNA pipeline end-to-end"""

import asyncio
from pipeline import MisinformationTracker


def print_learning_update(learning_report: dict):
    """Print concise learning insights after claim processing."""
    print("\n" + "=" * 80)
    print("🧠 System Learning Update")
    print("=" * 80)

    total_claims = learning_report.get("total_claims_analyzed", 0)
    avg_score = learning_report.get("average_score", 0.0)
    print(f"Knowledge growth: {total_claims} total claims analyzed | Avg score: {avg_score:.2f}%")

    top_types = learning_report.get("top_misinformation_entity_types", [])
    if top_types:
        print("\nEntity types flagged most aggressively:")
        for row in top_types[:5]:
            entity_type = row.get("entity_type", "unknown")
            weight_score = float(row.get("weight_score", 0.0))
            mis_count = row.get("misinformation_count", 0)
            true_count = row.get("true_count", 0)
            print(f"  • {entity_type}: weight={weight_score:.3f} (misinfo={mis_count}, true={true_count})")
    else:
        print("\nEntity types flagged most aggressively: No data available yet")

    top_queries = learning_report.get("top_effective_queries", [])
    if top_queries:
        print("\nBest performing queries:")
        for row in top_queries[:3]:
            query_text = row.get("query_text", "")
            success_rate = float(row.get("success_rate", 0.0))
            times_used = row.get("times_used", 0)
            avg_sources = float(row.get("avg_sources_found", 0.0))
            print(
                f"  • {query_text} | success_rate={success_rate:.3f}, "
                f"times_used={times_used}, avg_sources={avg_sources:.2f}"
            )
    else:
        print("\nBest performing queries: No data available yet")


async def run_pipeline_demo():
    """Run complete pipeline demo with sample claims"""
    
    print("\n🧬 TruthDNA - Complete Pipeline Test\n")
    print("=" * 80)
    
    # Initialize tracker
    tracker = MisinformationTracker()
    await tracker.connect()
    
    # Test claims - various types
    test_claims = [
        "Bill Gates created COVID-19 to sell 5G microchips",
        "Vaccines cause autism",
        "The Earth is flat"
    ]
    
    print(f"\nTesting with {len(test_claims)} sample claims:\n")
    for i, claim in enumerate(test_claims, 1):
        print(f"{i}. {claim}")
    
    print("\n" + "=" * 80)
    
    # Ask user to select or test all
    choice = input("\nEnter claim number to test (or 'all' for all, 'custom' for your own): ").strip().lower()
    
    if choice == 'all':
        results = []
        for i, claim in enumerate(test_claims, 1):
            print(f"\n\n{'🔄' * 40}")
            print(f"Processing claim {i}/{len(test_claims)}")
            print(f"{'🔄' * 40}")

            result = await tracker.process_text_claim(claim, verbose=True)
            results.append(result)

            if result.get("success"):
                learning_report = await tracker.generate_learning_report()
                print_learning_update(learning_report)
        
        # Generate HTML report
        final_learning_report = await tracker.generate_learning_report()
        tracker.generate_html_report(results, "pipeline_test_report.html", learning_report=final_learning_report)
        print("\n✅ All claims processed and report generated")
        
    elif choice == 'custom':
        custom_claim = input("\nEnter your claim: ").strip()
        if custom_claim:
            result = await tracker.process_text_claim(custom_claim, verbose=True)
            if result.get("success"):
                learning_report = await tracker.generate_learning_report()
                print_learning_update(learning_report)
                tracker.generate_html_report(result, "pipeline_test_report.html", learning_report=learning_report)
        else:
            print("❌ No claim provided")
    
    elif choice.isdigit() and 1 <= int(choice) <= len(test_claims):
        claim = test_claims[int(choice) - 1]
        result = await tracker.process_text_claim(claim, verbose=True)
        
        if result.get("success"):
            learning_report = await tracker.generate_learning_report()
            print_learning_update(learning_report)
            tracker.generate_html_report(result, "pipeline_test_report.html", learning_report=learning_report)
            
            # Display summary
            print("\n" + "=" * 80)
            print("📊 PIPELINE TEST SUMMARY")
            print("=" * 80)
            print(f"Claim: {claim}")
            print(f"Entities Found: {len(result.get('entities', []))}")
            print(f"Search Queries: {len(result.get('search_queries', []))}")
            print(f"Sources Found: {result.get('search_results', {}).get('source_count', 0)}")
            print(f"Verdict: {result.get('analysis', {}).get('verdict', 'N/A')}")
            print(f"Score: {result.get('analysis', {}).get('score', 0)}%")
            print(f"Confidence: {result.get('analysis', {}).get('confidence', 'N/A')}")
            
            print("\n✅ Pipeline Status:")
            for component, status in result.get('pipeline_status', {}).items():
                print(f"  {component}: {status}")
    else:
        print("❌ Invalid choice")
    
    # Cleanup
    await tracker.close()
    print("\n✅ Test complete\n")


if __name__ == "__main__":
    asyncio.run(run_pipeline_demo())
