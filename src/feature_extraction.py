"""Phase 4: Single source of truth for offline URL lexical feature extraction."""

from pathlib import Path
from urllib.parse import urlparse
import ipaddress
import re
import sys
from typing import Iterable

import pandas as pd
import tldextract

# Allow running either as `python src/feature_extraction.py` or `python -m src.feature_extraction`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BASE_FEATURE_COLUMNS

# Fixed feature order for the 9 baseline dataset features
FEATURE_ORDER: list[str] = list(BASE_FEATURE_COLUMNS)

# Fixed order for the 7 offline extended lexical features (16 total when combined)
EXTENDED_EXTRA_FEATURES: list[str] = [
    "has_https",
    "nb_subdomains",
    "suspicious_keyword_count",
    "is_shortener",
    "digit_count",
    "has_double_slash_in_path",
    "path_length",
]
EXTENDED_FEATURE_ORDER: list[str] = FEATURE_ORDER + EXTENDED_EXTRA_FEATURES

MAX_URL_LENGTH = 4096
ALLOWED_SCHEMES = {"http", "https"}

# Dataset-aligned IP / hex pattern observed in dataset_phishing.csv:
# matches dotted IPv4 addresses, 0x-prefixed hex bytes, or 7+ hex character tokens.
_DATASET_IP_PATTERN = re.compile(
    r"(?:^|(?<=[^\d.]))(?:(?:2[0-4]\d|25[0-5]|1\d\d|\d\d?)\.){3}"
    r"(?:2[0-4]\d|25[0-5]|1\d\d|\d\d?)(?=$|[^\d.])"
    r"|(?<![0-9a-zA-Z])0x[0-9a-fA-F]{2}"
    r"|[0-9a-fA-F]{7,}"
)

# Strictly offline Public Suffix List extractor (never performs network calls)
_OFFLINE_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

SUSPICIOUS_KEYWORDS = (
    "login",
    "signin",
    "verify",
    "update",
    "secure",
    "account",
    "bank",
    "paypal",
    "confirm",
    "password",
    "webscr",
    "support",
)

URL_SHORTENER_DOMAINS = {
    "bit.ly",
    "tinyurl.com",
    "t.co",
    "goo.gl",
    "ow.ly",
    "is.gd",
    "buff.ly",
    "rebrand.ly",
    "cutt.ly",
    "shorturl.at",
    "app.link",
    "tiny.cc",
    "rb.gy",
}


def validate_and_normalize_url(raw_url: str) -> str:
    """Validate user/dataset URL text and normalize missing schemes safely.

    Never performs network calls, DNS lookups, or HTTP requests.
    """
    if not isinstance(raw_url, str):
        raise ValueError("URL must be a text string.")

    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")

    if len(cleaned) > MAX_URL_LENGTH:
        raise ValueError(f"URL exceeds maximum allowed length of {MAX_URL_LENGTH} characters.")

    if any(ch in "\r\n\t" for ch in cleaned):
        raise ValueError("URL cannot contain newline or tab characters.")

    if "://" in cleaned:
        scheme_part = cleaned.split("://", 1)[0].lower()
        if scheme_part not in ALLOWED_SCHEMES:
            raise ValueError(f"Unsupported URL scheme '{scheme_part}'. Use http or https.")
        normalized = cleaned
    else:
        if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", cleaned):
            # Reject non-http schemes like javascript:alert(1) or data:text/html
            raise ValueError("Unsupported URL scheme. Use http or https.")
        normalized = f"http://{cleaned}"

    parsed = urlparse(normalized)
    if any(ch.isspace() for ch in parsed.netloc):
        raise ValueError("URL hostname cannot contain spaces.")
    hostname = parsed.hostname or ""
    if not hostname:
        raise ValueError("URL must contain a valid hostname.")

    # Require either a literal IP address or a dot-separated domain (or localhost)
    is_literal_ip = False
    try:
        ipaddress.ip_address(hostname)
        is_literal_ip = True
    except ValueError:
        is_literal_ip = False

    if not is_literal_ip and "." not in hostname and hostname != "localhost":
        raise ValueError("URL hostname must contain a valid domain or IP address.")

    return normalized


def _detect_dataset_ip_flag(normalized_url: str, hostname: str) -> int:
    """Compute the dataset's `ip` indicator using IPv6 check + dataset regex."""
    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        pass
    return 1 if _DATASET_IP_PATTERN.search(normalized_url) else 0


def extract_features(url: str) -> dict[str, int]:
    """Extract the 9 baseline lexical features from a URL string.

    Uses the dataset's verified definitions so training and prediction match.
    """
    normalized = validate_and_normalize_url(url)
    parsed = urlparse(normalized)
    hostname = parsed.hostname or ""

    return {
        "length_url": len(normalized),
        "length_hostname": len(hostname),
        "ip": _detect_dataset_ip_flag(normalized, hostname),
        "nb_dots": normalized.count("."),
        "nb_hyphens": normalized.count("-"),
        "nb_at": normalized.count("@"),
        "nb_qm": normalized.count("?"),
        "nb_and": normalized.count("&"),
        "nb_or": normalized.count("|"),
    }


def extract_extended_features(url: str) -> dict[str, int]:
    """Extract the 9 baseline features plus 7 offline extended lexical features."""
    normalized = validate_and_normalize_url(url)
    base_features = extract_features(normalized)

    parsed = urlparse(normalized)
    lower_url = normalized.lower()
    ext = _OFFLINE_TLD_EXTRACTOR(normalized)

    # Count all subdomain labels uniformly so 'web.' or 'mail.' is not penalized against 'www.'
    subdomain_parts = [p for p in ext.subdomain.split(".") if p]
    registered_domain = f"{ext.domain}.{ext.suffix}".lower() if ext.suffix else ext.domain.lower()
    after_scheme = normalized.split("://", 1)[1] if "://" in normalized else normalized
    path_text = parsed.path.lstrip("/")
    path_and_query_len = len(path_text) + (len(parsed.query) + 1 if parsed.query else 0)

    extra = {
        "has_https": 1 if parsed.scheme.lower() == "https" else 0,
        "nb_subdomains": len(subdomain_parts),
        "suspicious_keyword_count": sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in lower_url),
        "is_shortener": 1 if registered_domain in URL_SHORTENER_DOMAINS else 0,
        "digit_count": sum(ch.isdigit() for ch in normalized),
        "has_double_slash_in_path": 1 if "//" in after_scheme else 0,
        "path_length": path_and_query_len,
    }

    return {**base_features, **extra}


def features_to_vector(
    features: dict[str, int],
    feature_order: list[str] = FEATURE_ORDER,
) -> list[int]:
    """Convert a feature dictionary into an ordered list matching feature_order."""
    return [int(features[name]) for name in feature_order]


def extract_features_dataframe(
    urls: Iterable[str],
    extended: bool = False,
) -> pd.DataFrame:
    """Extract features for an iterable of URLs into a DataFrame with fixed column order."""
    order = EXTENDED_FEATURE_ORDER if extended else FEATURE_ORDER
    extractor = extract_extended_features if extended else extract_features
    rows = [extractor(str(u)) for u in urls]
    return pd.DataFrame(rows, columns=order)


if __name__ == "__main__":
    sample_url = "  https://support-appleld.com.secureupdate.duilawyeryork.com/ap/login?id=123  "
    base = extract_features(sample_url)
    ext = extract_extended_features(sample_url)
    print("Baseline features (9):", base)
    print("Extended features (15):", ext)
