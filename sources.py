"""Trusted sources and bias mapping for fact-checking"""

TRUSTED_SOURCES = [
    # Fact Checkers
    "snopes.com",
    "politifact.com",
    "factcheck.org",
    "fullfact.org",
    "africacheck.org",
    # Wire Services (most neutral)
    "apnews.com",
    "reuters.com",
    # Scientific/Government
    "who.int",
    "cdc.gov",
    "nih.gov",
    "nasa.gov",
    # International News
    "bbc.com",
    "dw.com",
]

# Bias classifications for sources
SOURCE_BIAS = {
    # Fact Checkers
    "snopes.com": "center-left",
    "politifact.com": "center-left",
    "factcheck.org": "center",
    "fullfact.org": "center",
    "africacheck.org": "center",
    # Wire Services (most neutral)
    "apnews.com": "center",
    "reuters.com": "center",
    # Scientific/Government
    "who.int": "neutral",
    "cdc.gov": "neutral",
    "nih.gov": "neutral",
    "nasa.gov": "neutral",
    # International News
    "bbc.com": "center-left",
    "dw.com": "center",
}

def get_source_bias(url: str) -> str:
    """Extract domain and return bias classification"""
    from urllib.parse import urlparse
    domain = urlparse(url).netloc.replace("www.", "")
    return SOURCE_BIAS.get(domain, "unknown")

def is_trusted_source(url: str) -> bool:
    """Check if URL comes from a trusted source"""
    from urllib.parse import urlparse
    domain = urlparse(url).netloc.replace("www.", "")
    return any(domain.endswith(source) for source in TRUSTED_SOURCES)
