"""
TruthDNA Pipeline - Full misinformation tracking orchestration

Flow:
  Input (text or image)
  → Reka (image to text) [optional]
  → GLiNER (extract entities)
  → build_queries() (entity-based targeted queries)
  → Tavily (search trusted sources)
  → OpenAI (score + analyze)
  → Neo4j (store claim, entities, sources, relationships)
  → Output (verdict + visualization data)
"""

import asyncio
import json
from typing import Dict, List, Union

# Import all components
from gliner_client import extract_entities, build_queries
from tavily_client import search_claim_with_entities
from openai_scorer import score_claim, generate_verdict_summary
from neo4j_graph import TruthDNAGraph
from learning import LearningSystem
from seed_data import seed_historical_data


class MisinformationTracker:
    """Main orchestration class for the full pipeline"""
    
    def __init__(self):
        """Initialize pipeline components"""
        self.graph = TruthDNAGraph()
        self.learning = LearningSystem()
        self.execution_log = []
    
    async def connect(self):
        """Establish async connections"""
        await self.graph.connect()
        self.learning.connect()

        # Seed historical data into Neo4j (sync seeding using the learning system's sync driver)
        try:
            seed_historical_data(self.learning.driver)
        except Exception as e:
            # Never crash startup due to seeding issues
            print(f"WARNING || SEED || Historical seeding skipped or failed: {e}")
    
    async def process_text_claim(self, claim: str, verbose: bool = True) -> Dict:
        """
        Process a text-based claim through full pipeline
        
        Returns complete analysis result with verdict and graph storage
        """
        
        print("\n" + "=" * 80)
        print(f"🧬 TRUTHDNA - ANALYZING: {claim}")
        print("=" * 80)
        
        result = {
            "input": claim,
            "input_type": "text",
            "timestamp": None,
            "pipeline_status": {},
            "final_verdict": None,
            "execution_log": []
        }
        
        try:
            # STEP 1: Extract entities using GLiNER
            if verbose:
                print("\n[1/5] 🔍 Extracting entities...")
            
            entities = await extract_entities(claim)
            result["entities"] = entities
            result["pipeline_status"]["gliner"] = "✅ SUCCESS"
            
            if verbose:
                print(f"      Found {len(entities)} entities")
                for e in entities:
                    print(f"      • {e['text']} ({e['label']})")
            
            # Update confidence weights based on past analyses
            entity_confidence_weights = self.learning.update_confidence_weights()
            result["entity_weights"] = entity_confidence_weights
            
            # STEP 2: Build targeted search queries
            if verbose:
                print("\n[2/5] 🎯 Building search queries...")
            
            queries = await build_queries(claim, entities, weights=entity_confidence_weights)
            result["search_queries"] = queries
            result["pipeline_status"]["query_builder"] = "✅ SUCCESS"
            
            if verbose:
                for i, q in enumerate(queries, 1):
                    print(f"      {i}. {q}")
            
            # STEP 3: Search trusted sources with Tavily
            if verbose:
                print(f"\n[3/5] 🌐 Searching {len(queries)} queries across trusted sources...")
            
            search_result = await search_claim_with_entities(claim, queries)
            result["search_results"] = search_result
            result["pipeline_status"]["tavily"] = "✅ SUCCESS"
            
            if verbose:
                print(f"      Found {search_result['source_count']} sources")
                print(f"      {search_result['trusted_count']} from trusted sources")
                print(f"      Sources: {', '.join(search_result['unique_sources'])}")
            
            # STEP 3.5: Apply learning from past claims
            if verbose:
                print("\n[3.5/5] 🧠 Learning from similar past claims...")
            
            learning_suggestions = self.learning.get_improvement_suggestions(claim, entities)
            result["learning_suggestions"] = learning_suggestions
            
            if verbose and learning_suggestions.get("similar_past_claims"):
                print(f"      Found {len(learning_suggestions['similar_past_claims'])} similar past claims")
                for sim_claim in learning_suggestions["similar_past_claims"]:
                    print(f"      • Similar: '{sim_claim['claim']}' (Verdict: {sim_claim['verdict']})")
            
            # STEP 4: Score and analyze with OpenAI
            if verbose:
                print("\n[4/5] 🤖 OpenAI scoring and analysis...")
            
            analysis = await score_claim(claim, search_result['results'])
            result["analysis"] = analysis
            result["pipeline_status"]["openai"] = "✅ SUCCESS"
            
            # Apply learning system adjustments
            score_adjustments = []
            original_score = analysis.get("score", 50)
            
            if learning_suggestions["recommended_boost"] > 0:
                analysis["score"] = min(100, original_score + learning_suggestions["recommended_boost"])
                score_adjustments.append(f"Similar false claim boost: +{learning_suggestions['recommended_boost']}%")
                if verbose:
                    print(f"      📈 Similar claim boost applied: {original_score}% → {analysis['score']}%")
            
            # Apply entity type confidence weights boost
            current_score = analysis.get("score", 50)
            entity_boost = 0
            boosted_entities = []
            
            for entity in entities:
                entity_type = entity.get("label", "").lower()
                weight_score = entity_confidence_weights.get(entity_type, 0.5)
                
                if weight_score > 0.7:
                    boost = weight_score * 15
                    entity_boost += boost
                    boosted_entities.append(f"{entity['text']} ({entity_type}: score={weight_score})")
            
            if entity_boost > 0:
                analysis["score"] = min(100, current_score + entity_boost)
                score_adjustments.append(f"High-risk entity types boost: +{round(entity_boost, 1)}%")
                if verbose:
                    print(f"      🚨 Entity type boost applied: {current_score}% → {analysis['score']}%")
                    for entity_info in boosted_entities:
                        print(f"         • {entity_info}")
            
            if verbose:
                if score_adjustments:
                    print(f"      Score adjustments: {', '.join(score_adjustments)}")
                print(f"      Final Score: {analysis.get('score', 0)}%")
                print(f"      Verdict: {analysis.get('verdict', 'UNKNOWN')}")
                print(f"      Confidence: {analysis.get('confidence', 'UNKNOWN')}")
            
            # STEP 5: Store in Neo4j graph
            if verbose:
                print("\n[5/5] 💾 Storing in knowledge graph...")
            
            success = await self.graph.create_claim(claim, analysis, entities)
            result["pipeline_status"]["neo4j"] = "✅ SUCCESS" if success else "⚠️  WARNING"
            
            if verbose:
                print("      Claim and entities stored" if success else "      Warning: Graph storage issue")
            
            # Log for continuous learning
            self.learning.log_learning_event(
                claim,
                analysis.get("verdict", "UNKNOWN"),
                analysis.get("score", 50),
                entities
            )
            
            # Generate final verdict summary
            result["final_verdict"] = generate_verdict_summary(analysis, search_result['results'])
            result["success"] = True
            
            if verbose:
                print("\n" + result["final_verdict"])
            
            return result
            
        except Exception as e:
            print(f"\n❌ Pipeline Error: {str(e)}")
            result["success"] = False
            result["error"] = str(e)
            return result
    
    async def process_multiple_claims(self, claims: List[str]) -> List[Dict]:
        """
        Process multiple claims in sequence
        Useful for batch analysis
        """
        results = []
        
        for i, claim in enumerate(claims, 1):
            print(f"\n\n{'🔄' * 40}")
            print(f"Processing claim {i}/{len(claims)}")
            print(f"{'🔄' * 40}")
            
            result = await self.process_text_claim(claim)
            results.append(result)
        
        return results

    async def generate_learning_report(self) -> Dict:
        """
        Generate learning insights from Neo4j.

        Returns a dict with:
        - top_misinformation_entity_types (top 5 by weight_score)
        - top_effective_queries (top 3 by success_rate)
        - claims_over_time (daily totals and average score)
        - summary totals (total_claims_analyzed, average_score)
        """
        print("INFO || PIPELINE || Generating learning report from Neo4j")

        report = {
            "top_misinformation_entity_types": [],
            "top_effective_queries": [],
            "claims_over_time": [],
            "total_claims_analyzed": 0,
            "average_score": 0.0,
        }

        if not self.graph or not self.graph.driver:
            print("WARNING || PIPELINE || Neo4j driver unavailable for learning report")
            return report

        try:
            async with self.graph.driver.session() as session:
                labels_result = await session.run("""
                    CALL db.labels() YIELD label
                    RETURN collect(label) AS labels
                """)
                labels_record = await labels_result.single()
                existing_labels = set(labels_record.get("labels", [])) if labels_record else set()

                if "Weight" in existing_labels:
                    entity_rows = await session.run("""
                        MATCH (w:Weight)
                        RETURN
                            coalesce(w[$entity_type_key], 'unknown') AS entity_type,
                            coalesce(w[$misinfo_key], 0) AS misinformation_count,
                            coalesce(w[$true_key], 0) AS true_count,
                            coalesce(w[$weight_key], 0.0) AS weight_score
                        ORDER BY coalesce(w[$weight_key], 0.0) DESC
                        LIMIT 5
                    """, {
                        "entity_type_key": "entity_type",
                        "misinfo_key": "misinformation_count",
                        "true_key": "true_count",
                        "weight_key": "weight_score",
                    })
                    report["top_misinformation_entity_types"] = [dict(row) async for row in entity_rows]

                if "QueryPattern" in existing_labels:
                    query_rows = await session.run("""
                        MATCH (q:QueryPattern)
                        RETURN
                            coalesce(q[$query_text_key], '') AS query_text,
                            coalesce(q[$times_used_key], 0) AS times_used,
                            coalesce(q[$avg_sources_key], 0.0) AS avg_sources_found,
                            coalesce(q[$success_rate_key], 0.0) AS success_rate
                        ORDER BY coalesce(q[$success_rate_key], 0.0) DESC, coalesce(q[$times_used_key], 0) DESC
                        LIMIT 3
                    """, {
                        "query_text_key": "query_text",
                        "times_used_key": "times_used",
                        "avg_sources_key": "avg_sources_found",
                        "success_rate_key": "success_rate",
                    })
                    report["top_effective_queries"] = [dict(row) async for row in query_rows]

                if "Claim" in existing_labels:
                    trend_rows = await session.run("""
                        MATCH (c:Claim)
                        WITH date(coalesce(c.timestamp, c.created_at)) AS claim_date, c.score AS score
                        RETURN
                            toString(claim_date) AS date,
                            count(*) AS claims_count,
                            avg(score) AS avg_score
                        ORDER BY date ASC
                    """)
                    report["claims_over_time"] = [dict(row) async for row in trend_rows]

                    totals_row = await session.run("""
                        MATCH (c:Claim)
                        RETURN
                            count(c) AS total_claims_analyzed,
                            coalesce(avg(c.score), 0.0) AS average_score
                    """)
                    totals = await totals_row.single()
                    if totals:
                        report["total_claims_analyzed"] = totals.get("total_claims_analyzed", 0)
                        report["average_score"] = round(float(totals.get("average_score", 0.0)), 2)

            print("INFO || PIPELINE || Learning report generated successfully")
            return report
        except Exception as e:
            print(f"ERROR || PIPELINE || Failed to generate learning report: {e}")
            return report
    
    def generate_html_report(
        self,
        results: Union[Dict, List[Dict]],
        output_file: str = "report.html",
        learning_report: Dict = None,
    ):
        """
        Generate an HTML report with visualizations
        """
        if isinstance(results, dict):
            results = [results]
        learning_report = learning_report or {}
        
        html = """<!DOCTYPE html>
<html>
<head>
    <title>TruthDNA - Misinformation Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
        .container { max-width: 1000px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; }
        .claim { border-left: 4px solid #2196F3; padding: 15px; margin: 20px 0; background: #f9f9f9; }
        .verdict { font-size: 24px; margin: 10px 0; }
        .score { color: #d32f2f; font-weight: bold; font-size: 18px; }
        .entities { display: flex; flex-wrap: wrap; gap: 10px; margin: 10px 0; }
        .entity-tag { background: #e3f2fd; padding: 5px 10px; border-radius: 15px; }
        .sources { margin: 15px 0; }
        .source { background: #f5f5f5; padding: 10px; margin: 5px 0; border-radius: 4px; }
        .success { color: #4caf50; }
        .warning { color: #ff9800; }
        .error { color: #d32f2f; }
        pre { background: #f5f5f5; padding: 10px; border-radius: 4px; overflow-x: auto; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🧬 TruthDNA - Misinformation Analysis Report</h1>
"""
        
        for result in results:
            if result.get("success"):
                html += f"""
        <div class="claim">
            <h2>Claim Analysis</h2>
            <blockquote>{result.get('input', 'N/A')}</blockquote>
            
            <div class="verdict">
                {result.get('analysis', {}).get('verdict', 'UNKNOWN')}
                <span class="score">{result.get('analysis', {}).get('score', 0)}%</span>
            </div>
            
            <p><strong>Confidence:</strong> {result.get('analysis', {}).get('confidence', 'UNKNOWN')}</p>
            
            <h3>Entities Found</h3>
            <div class="entities">
"""
                for entity in result.get("entities", []):
                    html += f"""<span class="entity-tag">{entity['text']} <small>({entity['label']})</small></span>"""
                
                html += """</div>
            
            <h3>Sources Checked</h3>
            <div class="sources">
"""
                for source in result.get('search_results', {}).get('unique_sources', []):
                    html += f"""<div class="source">✓ {source}</div>"""
                
                html += f"""
            </div>
            
            <h3>Analysis</h3>
            <pre>{json.dumps(result.get('analysis', {}), indent=2)}</pre>
        </div>
"""

        top_types = learning_report.get("top_misinformation_entity_types", [])
        top_queries = learning_report.get("top_effective_queries", [])
        claims_over_time = learning_report.get("claims_over_time", [])

        html += f"""
        <div class="claim">
            <h2>🧠 Learning Insights</h2>
            <p><strong>Total Claims Analyzed:</strong> {learning_report.get('total_claims_analyzed', 0)}</p>
            <p><strong>Average Score:</strong> {learning_report.get('average_score', 0.0):.2f}%</p>
            
            <h3>Top 5 Misinformation-Prone Entity Types</h3>
            <div class="sources">
"""

        if top_types:
            for row in top_types:
                html += (
                    f"<div class=\"source\">"
                    f"{row.get('entity_type', 'unknown')} | "
                    f"weight_score={float(row.get('weight_score', 0.0)):.3f} | "
                    f"misinfo={row.get('misinformation_count', 0)} | true={row.get('true_count', 0)}"
                    f"</div>"
                )
        else:
            html += "<div class=\"source\">No entity weight data available.</div>"

        html += """
            </div>
            
            <h3>Top 3 Most Effective Queries</h3>
            <div class="sources">
"""

        if top_queries:
            for row in top_queries:
                html += (
                    f"<div class=\"source\">"
                    f"{row.get('query_text', '')}<br>"
                    f"success_rate={float(row.get('success_rate', 0.0)):.3f}, "
                    f"times_used={row.get('times_used', 0)}, "
                    f"avg_sources_found={float(row.get('avg_sources_found', 0.0)):.2f}"
                    f"</div>"
                )
        else:
            html += "<div class=\"source\">No query effectiveness data available.</div>"

        html += """
            </div>
            
            <h3>Claims & Average Score Over Time</h3>
            <div class="sources">
"""

        if claims_over_time:
            for row in claims_over_time:
                html += (
                    f"<div class=\"source\">"
                    f"{row.get('date', 'unknown date')} | "
                    f"claims={row.get('claims_count', 0)} | "
                    f"avg_score={float(row.get('avg_score', 0.0)):.2f}%"
                    f"</div>"
                )
        else:
            html += "<div class=\"source\">No historical claim trend data available.</div>"

        html += """
            </div>
        </div>
"""
        
        html += """
    </div>
</body>
</html>
"""
        
        with open(output_file, 'w') as f:
            f.write(html)
        
        print(f"\n✅ HTML report saved to {output_file}")
    
    async def close(self):
        """Clean up resources (async)"""
        if self.graph:
            await self.graph.close()
        if self.learning:
            self.learning.close()


if __name__ == "__main__":
    async def main():
        tracker = MisinformationTracker()
        await tracker.connect()

        print("\n🚀 TruthDNA Pipeline")
        user_claim = input("Enter claim text to analyze: ").strip()
        if not user_claim:
            print("❌ No claim provided. Exiting.")
            await tracker.close()
            return

        results = await tracker.process_text_claim(user_claim, verbose=True)

        if results.get("success"):
            learning_report = await tracker.generate_learning_report()
            tracker.generate_html_report(results, learning_report=learning_report)

        await tracker.close()

    asyncio.run(main())
