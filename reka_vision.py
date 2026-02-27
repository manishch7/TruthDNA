"""Test Reka Vision API - converts images/screenshots to text for misinformation analysis"""

import os
import base64
from pathlib import Path
from typing import Any
import requests

try:
    from reka.client import Reka
    REKA_SDK_AVAILABLE = True
except ImportError:
    Reka = None
    REKA_SDK_AVAILABLE = False

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*args, **kwargs):
        return False

load_dotenv()

REKA_API_KEY = os.getenv("REKA_API_KEY")
REKA_MODEL = "reka-flash"
REKA_API_URL = "https://api.reka.ai/v1/chat/completions"

if not REKA_API_KEY:
    print("⚠️  WARNING: REKA_API_KEY not found in environment variables")
    print("   Make sure .env file exists and contains REKA_API_KEY=<your_key>")


def _extract_text_from_content(content: Any) -> str:
    """Normalize Reka response content into plain text."""
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        chunks = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item.strip())
            elif isinstance(item, dict):
                text_value = item.get("text") or item.get("content")
                if text_value:
                    chunks.append(str(text_value).strip())
        return "\n".join([chunk for chunk in chunks if chunk]).strip()

    if isinstance(content, dict):
        text_value = content.get("text") or content.get("content")
        if text_value:
            return str(text_value).strip()

    return str(content).strip() if content is not None else ""

def encode_image_to_base64(image_path: str) -> str:
    """Convert image file to base64 string"""
    with open(image_path, "rb") as image_file:
        return base64.standard_b64encode(image_file.read()).decode("utf-8")

def get_image_mime_type(image_path: str) -> str:
    """Determine MIME type from file extension"""
    ext = Path(image_path).suffix.lower()
    mime_types = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp"
    }
    return mime_types.get(ext, "image/jpeg")

async def extract_text_from_image(image_path: str) -> dict:
    """
    Use Reka to extract text from image
    Returns: {
        "extracted_text": str,
        "confidence": float,
        "entities_found": list,
        "context": str
    }
    """
    print(f"INFO || REKA AI || Extracting text from image")
    if not REKA_API_KEY:
        print("ERROR || REKA AI || REKA_API_KEY not configured")
        return {
            "error": "REKA_API_KEY not configured. Please add REKA_API_KEY to .env file",
            "extracted_text": "",
            "confidence": "low"
        }
    
    try:
        # Encode local image into data URL for SDK
        image_data = encode_image_to_base64(image_path)
        mime_type = get_image_mime_type(image_path)
        data_url = f"data:{mime_type};base64,{image_data}"

        if REKA_SDK_AVAILABLE:
            client = Reka(api_key=REKA_API_KEY)
            response = client.chat.create(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": data_url},
                            {
                                "type": "text",
                                "text": "Extract ALL visible text from this image exactly as written. Include headlines, captions, and watermarks. Return plain text only."
                            },
                        ],
                    }
                ],
                model=REKA_MODEL,
            )
            content = response.responses[0].message.content
        else:
            headers = {
                "Authorization": f"Bearer {REKA_API_KEY}",
                "Content-Type": "application/json"
            }
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": data_url},
                            {
                                "type": "text",
                                "text": "Extract ALL visible text from this image exactly as written. Include headlines, captions, and watermarks. Return plain text only."
                            }
                        ]
                    }
                ],
                "model": REKA_MODEL,
            }
            response = requests.post(REKA_API_URL, json=payload, headers=headers, timeout=30)
            response.raise_for_status()
            response_json = response.json()
            content = response_json["choices"][0]["message"]["content"]

        normalized_text = _extract_text_from_content(content)
        
        # Parse response
        extracted_text = ""
        confidence = "medium"
        context = ""
        
        # Handle both formatted and raw responses
        if "EXTRACTED_TEXT:" in normalized_text:
            for line in normalized_text.split("\n"):
                if line.startswith("EXTRACTED_TEXT:"):
                    extracted_text = line.replace("EXTRACTED_TEXT:", "").strip()
                elif line.startswith("CONFIDENCE:"):
                    confidence = line.replace("CONFIDENCE:", "").strip().lower()
                elif line.startswith("CONTEXT:"):
                    context = line.replace("CONTEXT:", "").strip()
        else:
            # If response doesn't follow expected format, use entire content as extracted text
            extracted_text = normalized_text
            confidence = "medium"
        
        return {
            "extracted_text": extracted_text,
            "confidence": confidence,
            "context": context,
            "raw_response": normalized_text
        }
        
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        return {
            "error": error_msg,
            "extracted_text": "",
            "confidence": "low"
        }

async def extract_text_from_url(image_url: str) -> dict:
    """Extract text from image URL"""
    if not REKA_API_KEY:
        return {
            "error": "REKA_API_KEY not configured. Please add REKA_API_KEY to .env file",
            "extracted_text": "",
            "confidence": "low"
        }
    
    try:
        if REKA_SDK_AVAILABLE:
            client = Reka(api_key=REKA_API_KEY)
            response = client.chat.create(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": image_url},
                            {
                                "type": "text",
                                "text": "Extract ALL visible text from this image exactly as written. Return plain text only."
                            },
                        ],
                    }
                ],
                model=REKA_MODEL,
            )
            content = response.responses[0].message.content
        else:
            headers = {
                "Authorization": f"Bearer {REKA_API_KEY}",
                "Content-Type": "application/json"
            }
            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": image_url},
                            {
                                "type": "text",
                                "text": "Extract ALL visible text from this image exactly as written. Return plain text only."
                            }
                        ]
                    }
                ],
                "model": REKA_MODEL,
            }
            response = requests.post(REKA_API_URL, json=payload, headers=headers, timeout=30)
            response.raise_for_status()
            response_json = response.json()
            content = response_json["choices"][0]["message"]["content"]

        extracted_text = _extract_text_from_content(content)
        
        return {
            "extracted_text": extracted_text,
            "confidence": "medium",
            "source_url": image_url
        }
        
    except Exception as e:
        import traceback
        error_msg = f"{str(e)}\n{traceback.format_exc()}"
        return {
            "error": error_msg,
            "extracted_text": ""
        }

if __name__ == "__main__":
    import asyncio
    
    print("🧬 TruthDNA - Reka Vision API Test")
    print("=" * 50)

    image_url = input("Enter image URL to extract text from: ").strip()
    if not image_url:
        print("❌ No URL provided. Exiting.")
        raise SystemExit(1)

    print(f"\n📸 Testing image extraction from URL...")
    print(f"URL: {image_url}")

    result = asyncio.run(extract_text_from_url(image_url))
    
    print(f"\n✅ Extracted Text:")
    print(f"─" * 50)
    print(result.get("extracted_text", "No text extracted"))
    print(f"─" * 50)
    print(f"Confidence: {result.get('confidence', 'unknown')}")
    
    if "error" in result:
        print(f"⚠️  Error: {result['error']}")
