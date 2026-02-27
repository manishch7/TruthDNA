"""Test Neo4j - Store misinformation knowledge graph"""

import os
from neo4j import AsyncGraphDatabase
from typing import Dict, List

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")

if not NEO4J_PASSWORD:
    raise ValueError("NEO4J_PASSWORD environment variable is required. Please set it in your .env file.")

class TruthDNAGraph:
    def __init__(self):
        """Initialize Neo4j async connection"""
        self.driver = None
        self.connected = False
    
    async def connect(self):
        """Establish async connection to Neo4j"""
        print("INFO || NEO4J || Connecting to Neo4j database")
        try:
            self.driver = AsyncGraphDatabase.driver(
                NEO4J_URI,
                auth=(NEO4J_USER, NEO4J_PASSWORD),
                database="neo4j"
            )
            # Test connection
            async with self.driver.session() as session:
                await session.run("RETURN 1")
            print("INFO || NEO4J || Successfully connected to database")
            self.connected = True
        except Exception as e:
            print(f"ERROR || NEO4J || Connection failed: {e}")
            self.driver = None
            self.connected = False
    
    async def close(self):
        """Close async database connection"""
        if self.driver:
            await self.driver.close()
    
    async def create_claim(self, claim: str, analysis: Dict, entities: List[Dict]) -> bool:
        """
        Create a claim node with score and analysis (async)
        
        Node structure:
        (:Claim {
            text: str,
            score: int (0-100),
            verdict: str,
            timestamp: datetime,
            embedding: vector (for similarity search),
            confidence: str,
            reasoning: str
        })
        """
        print(f"INFO || NEO4J || Storing claim and {len(entities)} entities in knowledge graph")
        if not self.driver:
            return False
        
        try:
            async with self.driver.session() as session:
                # Create or update claim node (avoid duplicates)
                await session.run("""
                    MERGE (c:Claim {text: $claim_text})
                    ON CREATE SET
                        c.score = $score,
                        c.verdict = $verdict,
                        c.confidence = $confidence,
                        c.reasoning = $reasoning,
                        c.created_at = datetime(),
                        c.timestamp = datetime(),
                        c.analysis_count = 1
                    ON MATCH SET
                        c.score = $score,
                        c.verdict = $verdict,
                        c.confidence = $confidence,
                        c.reasoning = $reasoning,
                        c.timestamp = datetime(),
                        c.analysis_count = coalesce(c.analysis_count, 0) + 1,
                        c.last_updated = datetime()
                    RETURN c
                """, {
                    "claim_text": claim,
                    "score": analysis.get("score", 0),
                    "verdict": analysis.get("verdict", "UNVERIFIABLE"),
                    "confidence": analysis.get("confidence", "LOW"),
                    "reasoning": analysis.get("reasoning", "")
                })
                
                # Create and link entities (avoid duplicate relationships)
                for entity in entities:
                    await session.run("""
                        MERGE (e:Entity {
                            text: $entity_text,
                            type: $entity_type
                        })
                        WITH e
                        MATCH (c:Claim {text: $claim_text})
                        MERGE (c)-[r:MENTIONS]->(e)
                        SET r.confidence = $confidence
                    """, {
                        "entity_text": entity["text"],
                        "entity_type": entity["label"],
                        "claim_text": claim,
                        "confidence": entity.get("confidence", 0.0)
                    })
                
                # Link debunking sources (avoid duplicate relationships)
                for source in analysis.get("debunking_sources", []):
                    await session.run("""
                        MERGE (src:FactCheck {
                            name: $source_name,
                            verdict: 'DEBUNKED'
                        })
                        WITH src
                        MATCH (c:Claim {text: $claim_text})
                        MERGE (c)-[:CONTRADICTS]->(src)
                    """, {
                        "source_name": source,
                        "claim_text": claim
                    })
                
                print(f"INFO || NEO4J || Successfully stored claim with verdict '{analysis.get('verdict', 'UNKNOWN')}'")
                return True
                
        except Exception as e:
            print(f"ERROR || NEO4J || Failed to store claim: {e}")
            return False
    
    async def find_similar_claims(self, claim: str, threshold: float = 0.7) -> List[Dict]:
        """
        Find similar past claims using text similarity (async)
        Returns list of similar claims with mutation detection
        """
        if not self.driver:
            return []
        
        try:
            async with self.driver.session() as session:
                results = await session.run("""
                    MATCH (c:Claim)
                    WHERE c.text <> $claim
                    RETURN c.text as text, c.score as score, c.verdict as verdict

                """, {"claim": claim})
                
                similar = []
                async for record in results:
                    # Calculate simple similarity (in production, use vector embeddings)
                    similarity = calculate_text_similarity(claim, record["text"])
                    if similarity >= threshold:
                        similar.append({
                            "text": record["text"],
                            "score": record["score"],
                            "verdict": record["verdict"],
                            "similarity": similarity
                        })
                
                return sorted(similar, key=lambda x: x["similarity"], reverse=True)
                
        except Exception as e:
            print(f"❌ Error finding similar claims: {e}")
            return []
    
    async def get_claim_stats(self) -> Dict:
        """Get statistics about stored claims (async)"""
        if not self.driver:
            return {}
        
        try:
            async with self.driver.session() as session:
                stats = await session.run("""
                    MATCH (c:Claim)
                    RETURN 
                        count(DISTINCT c) as total_claims,
                        avg(c.score) as avg_misinformation_score
                """).single()
                
                if stats:
                    return {
                        "total_claims": stats.get("total_claims", 0),
                        "avg_score": stats.get("avg_misinformation_score", 0),
                        "total_entities": stats.get("total_entities", 0),
                        "fact_checks": stats.get("fact_checks", 0)
                    }
                return {}
                
        except Exception as e:
            print(f"⚠️  Error getting stats: {e}")
            return {}

    async def log_query_effectiveness(self, query: str, source_count: int, verdict: str) -> bool:
        """
        Log effectiveness metrics for a query pattern.

        Creates or updates a QueryPattern node with:
        - query_text
        - times_used
        - avg_sources_found
        - success_rate

        success_rate = successful_runs / times_used
        where successful_runs counts verdicts that are not UNVERIFIABLE.
        """
        print(f"INFO || NEO4J || Logging query effectiveness for query: {query}")
        if not self.driver:
            return False

        normalized_verdict = (verdict or "").upper()
        is_success = normalized_verdict != "UNVERIFIABLE"

        try:
            async with self.driver.session() as session:
                await session.run("""
                    MERGE (q:QueryPattern {query_text: $query_text})
                    ON CREATE SET
                        q.times_used = 1,
                        q.avg_sources_found = toFloat($source_count),
                        q.successful_runs = CASE WHEN $is_success THEN 1 ELSE 0 END,
                        q.success_rate = CASE WHEN $is_success THEN 1.0 ELSE 0.0 END,
                        q.last_verdict = $verdict,
                        q.created_at = datetime(),
                        q.updated_at = datetime()
                    ON MATCH SET
                        q.avg_sources_found = ((coalesce(q.avg_sources_found, 0.0) * coalesce(q.times_used, 0)) + toFloat($source_count)) / (coalesce(q.times_used, 0) + 1),
                        q.times_used = coalesce(q.times_used, 0) + 1,
                        q.successful_runs = coalesce(q.successful_runs, 0) + CASE WHEN $is_success THEN 1 ELSE 0 END,
                        q.success_rate = toFloat(coalesce(q.successful_runs, 0) + CASE WHEN $is_success THEN 1 ELSE 0 END) / toFloat(coalesce(q.times_used, 0) + 1),
                        q.last_verdict = $verdict,
                        q.updated_at = datetime()
                    RETURN q
                """, {
                    "query_text": query,
                    "source_count": int(source_count),
                    "verdict": normalized_verdict,
                    "is_success": is_success,
                })

                print("INFO || NEO4J || Query effectiveness logged successfully")
                return True
        except Exception as e:
            print(f"ERROR || NEO4J || Failed to log query effectiveness: {e}")
            return False
    
    async def clear_all(self) -> bool:
        """Clear all data (use with caution) (async)"""
        if not self.driver:
            return False
        
        try:
            async with self.driver.session() as session:
                await session.run("MATCH (n) DETACH DELETE n")
                print("⚠️  Cleared all nodes")
                return True
        except Exception as e:
            print(f"❌ Error clearing database: {e}")
            return False

def calculate_text_similarity(text1: str, text2: str) -> float:
    """
    Simple text similarity using word overlap
    In production, use sentence embeddings or vector similarity
    """
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = len(words1.intersection(words2))
    union = len(words1.union(words2))
    
    return intersection / union if union > 0 else 0.0


