"""Conversation state management, structured profile tracking, and privacy guards."""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

# Ordered human-readable labels and prompts for each tracked field.
FIELD_LABELS: Dict[str, str] = {
    "service_category": "Service Category",
    "service_type": "Specific Service",
    "customer_name": "Customer Name",
    "business_name": "Business / Enterprise Name",
    "state": "State / Business Location",
    "requirement_summary": "Requirement Summary",
    # Business Compliance
    "business_type": "Business Type",
    "is_registered": "Business Registration Status",
    "gst_available": "GST Registration Status",
    "compliance_service": "Compliance Service Needed",
    "registration_or_existing": "New Registration or Existing Compliance",
    "financial_year_or_period": "Financial Year / Filing Period",
    "previous_returns_filed": "Previous Returns Filed",
    "pending_notices_or_issues": "Pending Notices or Compliance Issues",
    # MCA Services
    "new_or_existing": "New Business or Existing Company",
    "entity_type": "Entity Type",
    "proposed_company_name": "Proposed Company Name",
    "directors_or_partners_count": "Number of Directors / Partners",
    "nature_of_business": "Nature of Business",
    "din_available": "DIN Availability",
    "dsc_available": "DSC Availability",
    "identity_address_docs_available": "Identity & Address Documents Availability",
    # Udyam Registration
    "organization_type": "Organization Type",
    "ownership_structure": "Ownership Structure (Individual vs Partners/Directors)",
    "business_activity": "Business Activity (Manufacturing / Services)",
    "aadhaar_available": "Aadhaar Availability",
    "pan_available": "PAN Availability",
    "investment": "Investment in Plant, Machinery, or Equipment",
    "turnover": "Annual Turnover",
}

FIELD_QUESTIONS: Dict[str, str] = {
    "service_category": "Which service category do you need help with: Business Compliance, MCA Services, or Udyam Registration?",
    "business_name": "What is your business or enterprise name?",
    "business_type": "What type of business do you operate (for example, Proprietorship, Partnership, LLP, or Private Limited)?",
    "is_registered": "Is your business currently registered? If yes, under what structure?",
    "state": "Which state is your business (or registered office) located in? This helps determine state-specific rules such as GST thresholds or stamp duty.",
    "gst_available": "Do you currently have GST registration (Yes/No)?",
    "compliance_service": "Which specific compliance service do you need (such as GST registration/returns, Income Tax/TDS, bookkeeping, audit, or labour law compliance)?",
    "registration_or_existing": "Is this a new registration or an existing compliance requirement?",
    "financial_year_or_period": "Which financial year or filing period is involved?",
    "previous_returns_filed": "Have you filed your previous tax or compliance returns on time?",
    "pending_notices_or_issues": "Are there any pending government notices or overdue compliance issues?",
    "new_or_existing": "Are you starting a new business or managing an existing company?",
    "entity_type": "What type of entity are you registering or managing (Private Limited Company, LLP, or One Person Company)?",
    "proposed_company_name": "What is your proposed company or LLP name?",
    "directors_or_partners_count": "How many directors or partners will be involved?",
    "nature_of_business": "What is the main nature of your business activity?",
    "din_available": "Do the proposed directors or designated partners already have a DIN (Director Identification Number)?",
    "dsc_available": "Do the proposed directors or partners have a valid DSC (Digital Signature Certificate)?",
    "identity_address_docs_available": "Do you have the required identity, address, and registered office proof documents ready?",
    "service_type": "Could you confirm the exact service you need (for example, new registration, update, or verification)?",
    "organization_type": "What is the type of your organization (e.g., Proprietorship, Partnership, LLP, or Private Limited)?",
    "ownership_structure": "Is the enterprise owned by an individual or by multiple partners/directors?",
    "business_activity": "What is your primary business activity: Manufacturing, Services, or both?",
    "aadhaar_available": "Do you have an Aadhaar card available? (Please reply Yes or No only—do not enter your Aadhaar number in the chat.)",
    "pan_available": "Do you have a PAN available for yourself or the business? (Please reply Yes or No only—do not share the PAN number here.)",
    "investment": "What is your approximate investment in plant, machinery, or equipment? This is used to check the MSME Micro/Small/Medium tier.",
    "turnover": "What is your approximate annual turnover? Together with investment, this determines MSME classification.",
}

_SENSITIVE_PATTERNS: Tuple[Tuple[str, re.Pattern[str], str], ...] = (
    (
        "aadhaar",
        re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
        "[REDACTED_AADHAAR]",
    ),
    (
        "pan",
        re.compile(r"\b[A-Za-z]{5}\d{4}[A-Za-z]\b"),
        "[REDACTED_PAN]",
    ),
    (
        "otp",
        re.compile(r"(?i)\botp\s*(?:is|:|=)?\s*\d{4,8}\b"),
        "[REDACTED_OTP]",
    ),
)


def create_empty_profile(service_category: Optional[str] = None) -> Dict[str, Any]:
    """Return a clean initial customer profile JSON structure."""
    profile: Dict[str, Any] = {
        "service_category": service_category,
        "service_type": None,
        "customer_name": None,
        "business_name": None,
        "state": None,
        "requirement_summary": None,
        # Business Compliance
        "business_type": None,
        "is_registered": None,
        "gst_available": None,
        "compliance_service": None,
        "registration_or_existing": None,
        "financial_year_or_period": None,
        "previous_returns_filed": None,
        "pending_notices_or_issues": None,
        # MCA Services
        "new_or_existing": None,
        "entity_type": None,
        "proposed_company_name": None,
        "directors_or_partners_count": None,
        "nature_of_business": None,
        "din_available": None,
        "dsc_available": None,
        "identity_address_docs_available": None,
        # Udyam Registration
        "organization_type": None,
        "ownership_structure": None,
        "business_activity": None,
        "aadhaar_available": None,
        "pan_available": None,
        "investment": None,
        "turnover": None,
        # Tracking
        "missing_information": [],
    }
    profile["missing_information"] = compute_missing_information(profile)
    return profile


def sanitize_user_input(text: str) -> Tuple[str, Dict[str, bool], List[str]]:
    """
    Redact raw Aadhaar, PAN, or OTP values before storing/sending to LLM.

    Returns (sanitized_text, detected_availability_flags, warnings).
    """
    sanitized = text
    detected_flags: Dict[str, bool] = {}
    warnings: List[str] = []

    for kind, pattern, replacement in _SENSITIVE_PATTERNS:
        if pattern.search(sanitized):
            sanitized = pattern.sub(replacement, sanitized)
            if kind == "aadhaar":
                detected_flags["aadhaar_available"] = True
                warnings.append(
                    "For your security, raw Aadhaar numbers are not stored in chat. "
                    "We noted that Aadhaar is available; please enter your actual number only on the official government portal."
                )
            elif kind == "pan":
                detected_flags["pan_available"] = True
                warnings.append(
                    "For your security, raw PAN numbers are not stored in chat. "
                    "We noted that PAN is available; please enter your actual PAN only on official government portals."
                )
            elif kind == "otp":
                warnings.append(
                    "Please never share OTPs in chat. Enter OTPs only directly on official government portals."
                )

    return sanitized, detected_flags, warnings


def _is_filled(value: Any) -> bool:
    """Return True when a profile field holds a meaningful user-provided value."""
    if value is None:
        return False
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, str):
        return value.strip().lower() not in {"", "null", "none", "unknown", "n/a"}
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def get_required_fields_for_profile(profile: Dict[str, Any]) -> List[str]:
    """Return the ordered list of relevant fields for the current service."""
    category = profile.get("service_category")
    service_type = str(profile.get("service_type") or "").lower()

    if category == "Business Compliance":
        fields = [
            "compliance_service",
            "registration_or_existing",
            "business_name",
            "business_type",
            "is_registered",
            "state",
            "gst_available",
        ]
        reg_or_existing = str(profile.get("registration_or_existing") or "").lower()
        # Only ask filing history questions when handling existing compliance/returns.
        if "new" not in reg_or_existing or any(
            kw in service_type for kw in ("return", "filing", "itr", "tds", "annual", "audit")
        ):
            fields.extend(["financial_year_or_period", "previous_returns_filed"])
        fields.append("pending_notices_or_issues")
        return fields

    if category == "MCA Services":
        new_or_existing = str(profile.get("new_or_existing") or "").lower()
        is_existing_service = (
            "existing" in new_or_existing
            or any(
                kw in service_type
                for kw in ("roc", "annual", "director", "closure", "strike")
            )
        )
        if is_existing_service:
            return [
                "new_or_existing",
                "entity_type",
                "business_name",
                "state",
                "directors_or_partners_count",
                "din_available",
                "dsc_available",
                "identity_address_docs_available",
            ]
        return [
            "new_or_existing",
            "entity_type",
            "proposed_company_name",
            "directors_or_partners_count",
            "state",
            "nature_of_business",
            "din_available",
            "dsc_available",
            "identity_address_docs_available",
        ]

    if category == "Udyam Registration":
        fields = [
            "service_type",
            "business_name",
            "organization_type",
            "ownership_structure",
            "business_activity",
            "aadhaar_available",
            "pan_available",
            "gst_available",
            "investment",
            "turnover",
            "state",
        ]
        # Verification / existing certificate assistance doesn't strictly require investment/turnover
        # unless user wants eligibility classification, though keeping them in checklist is fine;
        # we still omit nothing unless clearly irrelevant.
        if any(kw in service_type for kw in ("verification", "existing")):
            fields = [
                f for f in fields if f not in {"investment", "turnover"}
            ]
        return fields

    return ["service_category"]


def compute_missing_information(profile: Dict[str, Any]) -> List[str]:
    """Compute missing required field keys for the active service."""
    required = get_required_fields_for_profile(profile)
    return [field for field in required if not _is_filled(profile.get(field))]


def apply_profile_updates(
    profile: Dict[str, Any],
    updates: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge non-empty updates (including user corrections) into a copy of profile."""
    updated = copy.deepcopy(profile)
    valid_keys = set(updated.keys()) - {"missing_information"}

    for key, value in updates.items():
        if key not in valid_keys:
            continue
        if value is None:
            continue
        if isinstance(value, str) and value.strip().lower() in {"", "null", "none"}:
            continue
        # Guard against accidentally storing raw Aadhaar/PAN in updates
        if isinstance(value, str):
            sanitized_val, flags, _ = sanitize_user_input(value)
            updated[key] = sanitized_val.strip()
            for flag_key, flag_val in flags.items():
                updated[flag_key] = flag_val
        else:
            updated[key] = value

    # Keep organization_type / business_type / entity_type gently synchronized when helpful
    if updated.get("service_category") == "Udyam Registration":
        if not _is_filled(updated.get("organization_type")) and _is_filled(updated.get("business_type")):
            updated["organization_type"] = updated["business_type"]
    elif updated.get("service_category") == "Business Compliance":
        if not _is_filled(updated.get("compliance_service")) and _is_filled(updated.get("service_type")):
            updated["compliance_service"] = updated["service_type"]

    updated["missing_information"] = compute_missing_information(updated)
    return updated


def get_collected_summary(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Return only populated fields (plus missing_information) for clean display."""
    summary: Dict[str, Any] = {}
    for key, value in profile.items():
        if key == "missing_information":
            continue
        if _is_filled(value):
            summary[key] = value
    summary["missing_information"] = list(profile.get("missing_information", []))
    return summary


def is_sufficient_for_report(profile: Dict[str, Any]) -> bool:
    """Return True when category is set and all required fields are collected."""
    if not _is_filled(profile.get("service_category")):
        return False
    return len(compute_missing_information(profile)) == 0


def format_missing_labels(missing_keys: List[str]) -> List[str]:
    """Convert field keys into readable labels."""
    return [FIELD_LABELS.get(k, k.replace("_", " ").title()) for k in missing_keys]
