"""Test OpenAI GPT-4o - Score and analyze misinformation claims"""

import os
import json
import re
from openai import AsyncOpenAI
from typing import Dict, List

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client = AsyncOpenAI(api_key=OPENAI_API_KEY)

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "did", "does", "do", "into", "using"
}


def _tokenize(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [word for word in words if len(word) > 2 and word not in STOPWORDS]


def _has_direct_claim_evidence(claim: str, search_results: List[Dict]) -> bool:
    claim_terms = set(_tokenize(claim))
    if not claim_terms:
        return False

    for result in search_results:
        combined = f"{result.get('title', '')} {result.get('content', '')}"
        source_terms = set(_tokenize(combined))
        if not source_terms:
            continue

        overlap = len(claim_terms.intersection(source_terms))
        overlap_ratio = overlap / max(len(claim_terms), 1)

        if overlap >= 3 and overlap_ratio >= 0.45:
            return True

    return False


def _calibrate_analysis_result(claim: str, search_results: List[Dict], result: Dict) -> Dict:
    has_direct_evidence = _has_direct_claim_evidence(claim, search_results)
    verdict = str(result.get("verdict", "UNVERIFIABLE")).upper()
    confidence = str(result.get("confidence", "MEDIUM")).upper()
    score = int(result.get("score", 50))

    if not has_direct_evidence:
        if verdict in {"MISINFORMATION", "TRUE", "SATIRE"}:
            result["verdict"] = "UNVERIFIABLE"

        result["confidence"] = "MEDIUM" if confidence == "HIGH" else confidence

        if score < 35 or score > 65:
            result["score"] = 50

        existing_reasoning = result.get("reasoning", "")
        qualifier = "Direct evidence for this exact claim is limited across retrieved sources."
        if qualifier not in existing_reasoning:
            result["reasoning"] = f"{existing_reasoning} {qualifier}".strip()

    return result

async def score_claim(claim: str, search_results: List[Dict]) -> Dict:
    """
    Use GPT-4o to analyze claim against search results
    
    Returns: {
        "claim": str,
        "score": (0-100),
        "verdict": "MISINFORMATION|SATIRE|MISLEADING|MIXED|TRUE|UNVERIFIABLE",
        "reasoning": str,
        "key_findings": [str],
        "debunking_sources": [str],
        "confidence": "HIGH|MEDIUM|LOW"
    }
    """
    print(f"INFO || OPENAI || Scoring claim against {len(search_results)} sources")
    
    # Format search results for analysis
    sources_text = ""
    for i, result in enumerate(search_results, 1):
        sources_text += f"\n{i}. Source: {result['source']}\n"
        sources_text += f"   Title: {result['title']}\n"
        sources_text += f"   Content: {result.get('content', '')}\n"
        sources_text += f"   Bias: {result.get('bias', 'unknown')}\n"
    
    # Create analysis prompt
    prompt = f"""You are an expert misinformation analyst. Analyze this claim against the provided fact-check sources.

CLAIM: "{claim}"

FACT-CHECK SOURCES:
{sources_text}

Rules for evidence handling:
- Do NOT infer facts that are not explicitly supported by sources.
- If sources are only tangentially related and do not verify the exact claim, return verdict as UNVERIFIABLE.
- Use HIGH confidence only when multiple sources directly address the exact claim.

Provide a detailed analysis in JSON format with these fields:
1. score (0-100): Misinformation probability. 0 = definitely true, 100 = definitely false
2. verdict (string): MISINFORMATION | SATIRE | MISLEADING | MIXED | TRUE | UNVERIFIABLE
3. reasoning (string): Brief explanation of your assessment
4. key_findings (array): 3-5 main findings from the sources
5. debunking_sources (array): Which sources debunk this claim
6. confidence (string): HIGH | MEDIUM | LOW confidence in assessment

Respond ONLY with valid JSON, no markdown or extra text."""

    try:
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert fact-checker analyzing misinformation. Provide concise, data-driven analysis."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0,
            max_completion_tokens=500
        )
        
        # Parse JSON response
        result_text = response.choices[0].message.content.strip()
        
        # Extract JSON if wrapped in markdown
        if result_text.startswith("```"):
            result_text = result_text.split("```")[1]
            if result_text.startswith("json"):
                result_text = result_text[4:]
        
        result = json.loads(result_text)
        
        # Ensure all required fields
        result.setdefault("claim", claim)
        result.setdefault("score", 50)
        result.setdefault("verdict", "UNVERIFIABLE")
        result.setdefault("reasoning", "")
        result.setdefault("key_findings", [])
        result.setdefault("debunking_sources", [])
        result.setdefault("confidence", "MEDIUM")

        result = _calibrate_analysis_result(claim, search_results, result)
        print(f"INFO || OPENAI || Analysis complete - Verdict: {result.get('verdict', 'UNKNOWN')}, Score: {result.get('score', 0)}%")
        
        return result
        
    except json.JSONDecodeError as e:
        print(f"ERROR || OPENAI || JSON parsing error: {e}")
        return {
            "claim": claim,
            "score": 50,
            "verdict": "ERROR",
            "reasoning": f"Failed to parse OpenAI response: {str(e)}",
            "key_findings": [],
            "debunking_sources": [],
            "confidence": "LOW"
        }
    except Exception as e:
        print(f"ERROR || OPENAI || API error: {e}")
        return {
            "claim": claim,
            "score": 0,
            "verdict": "ERROR",
            "reasoning": str(e),
            "key_findings": [],
            "debunking_sources": [],
            "confidence": "LOW"
        }

def generate_verdict_summary(analysis: Dict, search_results: List[Dict]) -> str:
    """
    Generate human-readable verdict summary
    """
    emoji_map = {
        "MISINFORMATION": "🚨",
        "SATIRE": "😂",
        "MISLEADING": "⚠️ ",
        "MIXED": "🟡",
        "TRUE": "✅",
        "UNVERIFIABLE": "❓"
    }
    
    emoji = emoji_map.get(analysis.get("verdict", "UNVERIFIABLE"), "❓")
    
    summary = f"""
{emoji} MISINFORMATION SCORE: {analysis.get('score', 0)}%
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Verdict: {analysis.get('verdict', 'UNKNOWN')}
Confidence: {analysis.get('confidence', 'UNKNOWN')}

Reasoning:
{analysis.get('reasoning', 'No reasoning provided')}

Key Findings:
"""
    
    for finding in analysis.get('key_findings', []):
        summary += f"  • {finding}\n"
    
    summary += f"""
Debunking Sources:
"""
    for source in analysis.get('debunking_sources', []):
        summary += f"  • {source}\n"
    
    summary += f"""
Sources Analyzed: {len(search_results)}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
    
    return summary
