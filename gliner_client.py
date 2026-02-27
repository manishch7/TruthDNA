"""Test GLiNER2 - Named Entity Recognition for misinformation tracking"""

import asyncio
import os
from typing import List, Dict, Optional

import httpx
try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

from labels import MISINFORMATION_LABELS

load_dotenv()

PIONEER_API_URL = "https://api.pioneer.ai/gliner-2"
PIONEER_API_KEY = os.getenv("PIONEER_API_KEY") or os.getenv("GLINER2_API_KEY")

async def extract_entities(text: str) -> List[Dict]:
    """
    Extract entities from text using Pioneer GLiNER2 cloud API (async)
    Returns list of dicts: [{"text": "...", "label": "...", "confidence": 0.0-1.0}, ...]
    """
    print("INFO || GLiNER || Extracting entities from text")
    try:
        if not PIONEER_API_KEY:
            print("❌ Missing PIONEER_API_KEY in environment")
            return []

        payload = {
            "task": "extract_entities",
            "text": text,
            "schema": MISINFORMATION_LABELS,
            "threshold": 0.5
        }
        headers = {
            "Content-Type": "application/json",
            "X-API-Key": PIONEER_API_KEY
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(PIONEER_API_URL, json=payload, headers=headers)
            response.raise_for_status()
            result = response.json()

        # Accept common response shapes and normalize to list format
        entities_list = []
        # Pioneer returns {"result": {"entities": {...}}} structure
        if isinstance(result, dict) and "result" in result:
            entities_obj = result["result"].get("entities", result["result"])
        else:
            entities_obj = result.get("entities", result) if isinstance(result, dict) else result

        if isinstance(entities_obj, dict):
            for label, values in entities_obj.items():
                if isinstance(values, list):
                    for item in values:
                        if isinstance(item, dict):
                            entity_text = item.get("text") or item.get("value") or item.get("entity")
                            confidence = item.get("score", item.get("confidence", 0.95))
                        else:
                            entity_text = str(item)
                            confidence = 0.95

                        if entity_text:
                            entities_list.append({
                                "text": entity_text,
                                "label": label,
                                "confidence": float(confidence) if isinstance(confidence, (int, float)) else 0.95
                            })

        elif isinstance(entities_obj, list):
            for item in entities_obj:
                if not isinstance(item, dict):
                    continue
                entity_text = item.get("text") or item.get("value") or item.get("entity")
                label = item.get("label") or item.get("type")
                confidence = item.get("score", item.get("confidence", 0.95))
                if entity_text and label:
                    entities_list.append({
                        "text": entity_text,
                        "label": str(label),
                        "confidence": float(confidence) if isinstance(confidence, (int, float)) else 0.95
                    })

        # De-duplicate while preserving order
        seen = set()
        deduped = []
        for entity in entities_list:
            key = (entity["text"].strip().lower(), entity["label"].strip().lower())
            if key not in seen:
                seen.add(key)
                deduped.append(entity)
        
        print(f"INFO || GLiNER || Successfully extracted {len(deduped)} entities")
        return deduped
    except Exception as e:
        print(f"ERROR || GLiNER || Failed to extract entities: {e}")
        return []

async def build_queries(claim: str, entities: List[Dict], weights: Optional[Dict[str, float]] = None) -> List[str]:
    """
    Build targeted search queries from claim and extracted entities (async)
    
    Strategy:
    1. Base query: claim + "fact check"
    2. Per-person queries: person + technology combinations
    3. Per-technology queries: technology + "debunked"
    4. Org queries: organization + "fact check"
    
    Returns: Top 5 most relevant queries
    """
    # Run in executor to avoid blocking
    loop = asyncio.get_event_loop()
    
    def _build():
        queries = []
        prioritized_queries = []
        normalized_weights = {k.lower(): v for k, v in (weights or {}).items()}
        prioritized_types = {
            entity_type for entity_type, score in normalized_weights.items()
            if isinstance(score, (int, float)) and score > 0.6
        }
        
        def add_query(query: str, related_types: Optional[List[str]] = None):
            related_types = related_types or []
            normalized_types = [item.lower() for item in related_types]
            is_prioritized = any(item in prioritized_types for item in normalized_types)

            if is_prioritized and "misinformation" not in query.lower():
                query = f"{query} misinformation"

            if is_prioritized:
                prioritized_queries.append(query)
            else:
                queries.append(query)
        
        # Base queries focused on direct claim verification
        add_query(f"\"{claim}\" fact check")
        add_query(f"{claim} fact check")
        add_query(f"{claim} verified report")
        
        # Extract entity groups
        persons = [e["text"] for e in entities if e["label"] == "person"]
        technologies = [e["text"] for e in entities if e["label"] == "technology"]
        diseases = [e["text"] for e in entities if e["label"] == "disease"]
        organizations = [e["text"] for e in entities if e["label"] == "organization"]
        statistics = [e["text"] for e in entities if e["label"] == "statistic"]
        
        # Person + technology combinations (high priority for misinformation)
        for person in persons:
            for tech in technologies:
                add_query(f"{person} {tech} fact check debunked", ["person", "technology"])
            for disease in diseases:
                add_query(f"{person} {disease} misinformation debunked", ["person", "disease"])
            add_query(f"{person} misinformation debunked", ["person"])
        
        # Standalone technology queries
        for tech in technologies:
            add_query(f"{tech} debunked fact check", ["technology"])
            add_query(f"{tech} false claims", ["technology"])
        
        # Organization verification
        for org in organizations:
            add_query(f"{org} statement fact check verify", ["organization"])
        
        # Disease-related
        for disease in diseases:
            add_query(f"{disease} misinformation debunked", ["disease"])
        
        # Prioritize high-risk entity-type queries first, then remove duplicates while preserving order
        combined_queries = prioritized_queries + queries
        deduped_queries = list(dict.fromkeys(combined_queries))
        
        if prioritized_types:
            print(f"INFO || GLiNER || Prioritized query types: {sorted(prioritized_types)}")
        print(f"INFO || GLiNER || Generated {len(deduped_queries)} search queries")
        return deduped_queries
    
    return await loop.run_in_executor(None, _build)

async def analyze_claim(claim: str) -> Dict:
    """
    Complete entity extraction + query building pipeline (async)
    Returns: {
        "claim": str,
        "entities": List[Dict],
        "queries": List[str],
        "entity_summary": Dict
    }
    """
    # Extract entities
    entities = await extract_entities(claim)
    
    # Build queries
    queries = await build_queries(claim, entities)
    
    # Summarize entities by type
    entity_summary = {}
    for entity in entities:
        label = entity["label"]
        if label not in entity_summary:
            entity_summary[label] = []
        entity_summary[label].append(entity["text"])
    
    return {
        "claim": claim,
        "entities": entities,
        "queries": queries,
        "entity_summary": entity_summary,
        "entity_count": len(entities)
    }
