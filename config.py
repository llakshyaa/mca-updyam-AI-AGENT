"""Environment and application configuration for Business Compliance Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
PLACEHOLDER_KEYS = {"", "your_gemini_api_key_here", "YOUR_GEMINI_API_KEY"}

SERVICE_CATEGORIES: Dict[str, Dict[str, object]] = {
    "Business Compliance": {
        "short_title": "Business Compliance",
        "description": (
            "GST registration & returns, Income Tax & TDS filing, annual compliance, "
            "accounting & bookkeeping, audit support, and labour law compliance."
        ),
        "examples": [
            "GST registration and returns",
            "Income tax and TDS filing",
            "Annual compliance",
            "Accounting and bookkeeping",
            "Audit-related assistance",
            "Labour law compliance",
        ],
        "official_sources": [
            ("GST Portal", "https://www.gst.gov.in"),
            ("CBIC GST", "https://cbic-gst.gov.in"),
            ("Income Tax e-Filing", "https://www.incometax.gov.in"),
        ],
    },
    "MCA Services": {
        "short_title": "MCA Services",
        "description": (
            "Private Limited, LLP, and OPC registration, DIN/DSC assistance, "
            "company name approval, annual ROC filing, director compliance, and company closure."
        ),
        "examples": [
            "Private Limited Company registration",
            "LLP registration",
            "One Person Company registration",
            "DIN and DSC assistance",
            "Company name approval",
            "Annual ROC filing",
            "Director-related compliance",
            "Company closure",
        ],
        "official_sources": [
            ("Ministry of Corporate Affairs (MCA)", "https://www.mca.gov.in"),
        ],
    },
    "Udyam Registration": {
        "short_title": "Udyam Registration",
        "description": (
            "New MSME Udyam registration, existing certificate assistance, "
            "Udyam updates, certificate verification, and MSME eligibility guidance."
        ),
        "examples": [
            "New MSME registration",
            "Existing Udyam certificate assistance",
            "Udyam registration updates",
            "Udyam certificate verification",
            "MSME eligibility guidance",
        ],
        "official_sources": [
            ("Official Udyam Registration Portal", "https://udyamregistration.gov.in"),
            ("Ministry of MSME", "https://msme.gov.in"),
        ],
    },
}


def _read_streamlit_secret(key: str) -> Optional[str]:
    """Read a secret from Streamlit secrets when running inside Streamlit."""
    try:
        import streamlit as st

        if key in st.secrets:
            val = st.secrets[key]
            return str(val).strip() if val is not None else None
    except Exception:
        # Outside Streamlit runtime or no secrets.toml configured.
        return None
    return None


@dataclass(frozen=True)
class AppConfig:
    """Typed runtime configuration resolved from .env / environment / Streamlit secrets."""

    gemini_api_key: str
    gemini_model: str
    professional_fee_note: Optional[str] = None

    @property
    def is_api_key_configured(self) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        return self.gemini_api_key.strip() not in PLACEHOLDER_KEYS


def get_config() -> AppConfig:
    """Load configuration from environment variables and Streamlit secrets."""
    load_dotenv(override=False)

    api_key = (
        os.getenv("GEMINI_API_KEY")
        or _read_streamlit_secret("GEMINI_API_KEY")
        or ""
    ).strip()

    model = (
        os.getenv("GEMINI_MODEL")
        or _read_streamlit_secret("GEMINI_MODEL")
        or DEFAULT_GEMINI_MODEL
    ).strip()

    fee_note = (
        os.getenv("PROFESSIONAL_FEE_NOTE")
        or _read_streamlit_secret("PROFESSIONAL_FEE_NOTE")
    )

    return AppConfig(
        gemini_api_key=api_key,
        gemini_model=model or DEFAULT_GEMINI_MODEL,
        professional_fee_note=fee_note.strip() if fee_note else None,
    )


def get_category_names() -> List[str]:
    """Return the ordered list of supported service categories."""
    return list(SERVICE_CATEGORIES.keys())
