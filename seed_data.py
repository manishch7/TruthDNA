from typing import Any
from datetime import datetime


def seed_historical_data(driver: Any) -> None:
    """Seed Neo4j with realistic historical claims, entities and query patterns.

    Skips seeding if there are any existing Claim nodes.
    The function uses the sync Neo4j driver and `session.run()` with MERGE statements.
    """
    if not driver:
        print("INFO || SEED || No driver provided, skipping seeding.")
        return

    try:
        with driver.session() as session:
            # Check existing claims
            result = session.run("MATCH (c:Claim) RETURN count(c) as count")
            row = result.single()
            count = int(row["count"]) if row and row["count"] is not None else 0
            if count > 0:
                print(f"INFO || SEED || Skipping seed — database already has {count} Claim nodes.")
                return

            print("INFO || SEED || Seeding historical claims, entities and query patterns...")

            claims = [
                {"text": "Vaccines cause autism", "verdict": "MISINFORMATION", "score": 92, "entities": [("vaccines", "technology"), ("autism", "disease")]},
                {"text": "5G towers spread COVID-19", "verdict": "MISINFORMATION", "score": 88, "entities": [("5G", "technology"), ("COVID-19", "disease")]},
                {"text": "Bill Gates microchips in vaccines", "verdict": "MISINFORMATION", "score": 95, "entities": [("Bill Gates", "person"), ("microchips", "technology"), ("vaccines", "technology")]},
                {"text": "Drinking bleach cures COVID", "verdict": "MISINFORMATION", "score": 98, "entities": [("bleach", "chemical")]},
                {"text": "The moon landing was faked", "verdict": "MISINFORMATION", "score": 85, "entities": [("NASA", "organization"), ("moon landing", "event")]},
                {"text": "Climate change is a hoax", "verdict": "MISINFORMATION", "score": 91, "entities": [("climate change", "event")]},
                {"text": "COVID vaccines alter DNA", "verdict": "MISINFORMATION", "score": 89, "entities": [("COVID vaccines", "technology"), ("DNA", "technology")]},
                {"text": "Earth is flat", "verdict": "MISINFORMATION", "score": 87, "entities": [("Earth", "location")]},
                {"text": "Ivermectin cures COVID-19", "verdict": "MISLEADING", "score": 71, "entities": [("ivermectin", "chemical"), ("COVID-19", "disease")]},
                {"text": "Masks don't work against COVID", "verdict": "MISLEADING", "score": 68, "entities": [("masks", "technology"), ("COVID", "disease")]},
                {"text": "NASA confirmed water on Mars", "verdict": "TRUE", "score": 8, "entities": [("NASA", "organization"), ("Mars", "location")]},
                {"text": "WHO declared COVID a pandemic in 2020", "verdict": "TRUE", "score": 5, "entities": [("WHO", "organization"), ("COVID", "disease")]},
            ]

            for c in claims:
                # Basic confidence mapping: high score -> HIGH, medium -> MEDIUM, low -> LOW
                score = int(c.get("score", 0))
                if score >= 85:
                    confidence = "HIGH"
                elif score >= 60:
                    confidence = "MEDIUM"
                else:
                    confidence = "LOW"

                session.run(
                    """
                    MERGE (cl:Claim {text: $text})
                    SET cl.verdict = $verdict,
                        cl.score = $score,
                        cl.confidence = $confidence,
                        cl.created_at = datetime(),
                        cl.timestamp = datetime()
                    """,
                    {"text": c["text"], "verdict": c["verdict"], "score": score, "confidence": confidence},
                )

                for ent_text, ent_type in c.get("entities", []):
                    session.run(
                        """
                        MATCH (cl:Claim {text: $claim_text})
                        MERGE (e:Entity {text: $entity_text})
                        SET e.type = $entity_type
                        MERGE (cl)-[r:MENTIONS]->(e)
                        """,
                        {"claim_text": c["text"], "entity_text": ent_text, "entity_type": ent_type},
                    )

            # Seed QueryPattern nodes
            queries = [
                {"query_text": "vaccines cause autism fact check", "times_used": 8, "successful_runs": 7, "success_rate": 0.875, "avg_sources_found": 4.2},
                {"query_text": "5G COVID misinformation debunked", "times_used": 6, "successful_runs": 6, "success_rate": 1.0, "avg_sources_found": 3.8},
                {"query_text": "Bill Gates microchip fact check debunked", "times_used": 5, "successful_runs": 5, "success_rate": 1.0, "avg_sources_found": 3.1},
                {"query_text": "climate change hoax fact check", "times_used": 4, "successful_runs": 4, "success_rate": 1.0, "avg_sources_found": 5.0},
                {"query_text": "ivermectin COVID verified report", "times_used": 3, "successful_runs": 2, "success_rate": 0.667, "avg_sources_found": 2.5},
            ]

            for q in queries:
                session.run(
                    """
                    MERGE (qp:QueryPattern {query_text: $query_text})
                    SET qp.times_used = $times_used,
                        qp.successful_runs = $successful_runs,
                        qp.success_rate = $success_rate,
                        qp.avg_sources_found = $avg_sources_found,
                        qp.updated_at = datetime(),
                        qp.created_at = coalesce(qp.created_at, datetime())
                    """,
                    {
                        "query_text": q["query_text"],
                        "times_used": int(q["times_used"]),
                        "successful_runs": int(q["successful_runs"]),
                        "success_rate": float(q["success_rate"]),
                        "avg_sources_found": float(q["avg_sources_found"]),
                    },
                )

            print("INFO || SEED || Seeding completed successfully.")

    except Exception as exc:
        print(f"ERROR || SEED || Failed to seed historical data: {exc}")
