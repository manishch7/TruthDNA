"""Self-improving learning system for TruthDNA - learns from past analyses"""

from neo4j import GraphDatabase
import os
from typing import Dict, List
from difflib import SequenceMatcher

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


class LearningSystem:
    """Lightweight learning system that improves with each claim analyzed"""
    
    def __init__(self):
        self.driver = None
    
    def connect(self):
        """Initialize sync driver"""
        print("INFO || LEARNING || Initializing learning system")
        try:
            self.driver = GraphDatabase.driver(
                NEO4J_URI,
                auth=(NEO4J_USER, NEO4J_PASSWORD)
            )
            print("INFO || LEARNING || Learning system initialized")
        except Exception as e:
            print(f"ERROR || LEARNING || Failed to initialize: {e}")
            self.driver = None
    
    def close(self):
        """Close connection"""
        if self.driver:
            self.driver.close()
    
    def get_improvement_suggestions(self, claim: str, entities: List[Dict]) -> Dict:
        """Find similar claims and return improvement suggestions"""
        print("INFO || LEARNING || Searching for similar past claims")
        suggestions = {
            "similar_past_claims": [],
            "recommended_boost": 0,
        }
        
        if not self.driver:
            return suggestions
        
        try:
            with self.driver.session() as session:
                # Find similar past claims
                past_claims = session.run("""
                    MATCH (c:Claim)
                    RETURN c.text as text, c.verdict as verdict, c.score as score
                """).data()
                
                for record in past_claims:
                    past_claim_text = record.get("text", "")
                    similarity = self._calculate_similarity(claim, past_claim_text)
                    
                    if similarity > 0.7:  # Similar claim found
                        suggestions["similar_past_claims"].append({
                            "claim": past_claim_text,
                            "similarity": round(similarity, 2),
                            "verdict": record.get("verdict"),
                            "past_score": record.get("score")
                        })
                        
                        # If similar claim was false, boost suspicion
                        if record.get("verdict") in ["MISINFORMATION", "MISLEADING"]:
                            suggestions["recommended_boost"] = 10
                
                if suggestions["similar_past_claims"]:
                    print(f"INFO || LEARNING || Found {len(suggestions['similar_past_claims'])} similar past claims")
        except Exception as e:
            print(f"INFO || LEARNING || Unable to find similar claims: {e}")
        
        return suggestions
    
    def _calculate_similarity(self, text1: str, text2: str) -> float:
        """Simple text similarity"""
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()
    
    def log_learning_event(self, claim: str, verdict: str, score: int, entities: List[Dict]):
        """Log analysis for future learning"""
        print(f"INFO || LEARNING || Logging analysis - Verdict: {verdict}, Score: {score}%")
        if not self.driver:
            return
        
        try:
            with self.driver.session() as session:
                for entity in entities:
                    session.run("""
                        MATCH (e:Entity)
                        WHERE lower(e.text) = $entity_text
                        SET e.analysis_count = coalesce(e.analysis_count, 0) + 1
                    """, {"entity_text": entity.get("text", "").lower()})
            print(f"INFO || LEARNING || Successfully logged learning event")
        except Exception as e:
            print(f"INFO || LEARNING || Could not log event: {e}")
    
    def update_confidence_weights(self) -> Dict[str, float]:
        """
        Track how often each entity type appears in MISINFORMATION vs TRUE verdicts
        Stores weights in Neo4j and returns confidence weight scores
        
        Returns: {
            "person": weight_score,
            "technology": weight_score,
            "disease": weight_score,
            ...
        }
        where weight_score = misinformation_count / (misinformation_count + true_count)
        """
        print("INFO || LEARNING || Updating confidence weights for entity types")
        
        entity_type_weights = {
            "person": {"misinformation": 0, "true": 0},
            "organization": {"misinformation": 0, "true": 0},
            "disease": {"misinformation": 0, "true": 0},
            "technology": {"misinformation": 0, "true": 0},
            "chemical": {"misinformation": 0, "true": 0},
            "statistic": {"misinformation": 0, "true": 0},
            "event": {"misinformation": 0, "true": 0},
            "location": {"misinformation": 0, "true": 0},
            "platform": {"misinformation": 0, "true": 0},
            "date": {"misinformation": 0, "true": 0},
            "media_outlet": {"misinformation": 0, "true": 0},
            "website": {"misinformation": 0, "true": 0},
        }
        
        if not self.driver:
            print("ERROR || LEARNING || Driver not initialized")
            return {}
        
        try:
            with self.driver.session() as session:
                # Query all claims with their entities and verdicts
                results = session.run("""
                    MATCH (c:Claim)-[:MENTIONS]->(e:Entity)
                    WITH c.verdict as verdict, e.type as entity_type, COUNT(*) as count
                    RETURN verdict, entity_type, count
                """).data()
                
                # Track counts by verdict
                for record in results:
                    verdict = record.get("verdict", "").upper()
                    entity_type = record.get("entity_type", "").lower()
                    count = record.get("count", 0)
                    
                    if entity_type in entity_type_weights:
                        if verdict in ["MISINFORMATION", "MISLEADING", "SATIRE"]:
                            entity_type_weights[entity_type]["misinformation"] += count
                        elif verdict == "TRUE":
                            entity_type_weights[entity_type]["true"] += count
                
                # Calculate weight scores and update Neo4j
                weight_scores = {}
                for entity_type, counts in entity_type_weights.items():
                    total = counts["misinformation"] + counts["true"]
                    
                    if total > 0:
                        weight_score = counts["misinformation"] / total
                    else:
                        weight_score = 0.5  # Default neutral weight if no data
                    
                    weight_scores[entity_type] = round(weight_score, 3)
                    
                    # Store/update weight in Neo4j
                    session.run("""
                        MERGE (w:Weight {entity_type: $entity_type})
                        SET w.misinformation_count = $misinformation_count,
                            w.true_count = $true_count,
                            w.weight_score = $weight_score,
                            w.total_count = $total,
                            w.updated_at = datetime()
                        RETURN w
                    """, {
                        "entity_type": entity_type,
                        "misinformation_count": counts["misinformation"],
                        "true_count": counts["true"],
                        "weight_score": weight_score,
                        "total": total
                    })
                
                print(f"INFO || LEARNING || Updated confidence weights for {len([s for s in weight_scores.values() if s > 0])} entity types")
                
                # Log the weight summary
                for entity_type, weight in weight_scores.items():
                    if weight != 0.5:  # Only log if meaningful data exists
                        misinformation_count = entity_type_weights[entity_type]["misinformation"]
                        true_count = entity_type_weights[entity_type]["true"]
                        print(f"INFO || LEARNING || {entity_type.upper()}: weight_score={weight} (misinfo={misinformation_count}, true={true_count})")
                
                return weight_scores
                
        except Exception as e:
            print(f"ERROR || LEARNING || Failed to update confidence weights: {e}")
            return {}

