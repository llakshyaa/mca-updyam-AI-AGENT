"""Service category and specific service identification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from prompts import CLASSIFIER_SYSTEM_PROMPT

ServiceCategory = Literal[
    "Business Compliance",
    "MCA Services",
    "Udyam Registration",
]


class ClassificationSchema(BaseModel):
    """Structured Gemini output for service classification."""

    service_category: Optional[ServiceCategory] = Field(
        default=None,
        description="One of Business Compliance, MCA Services, Udyam Registration, or null if unclear.",
    )
    service_type: Optional[str] = Field(
        default=None,
        description="Specific requested service such as GST Registration or Private Limited Company Registration.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        default="medium",
        description="Confidence level of classification.",
    )
    reasoning: str = Field(
        default="",
        description="Short explanation of why this category was chosen.",
    )


@dataclass
class ClassificationResult:
    """Result returned by the service classifier."""

    service_category: Optional[str]
    service_type: Optional[str]
    confidence: str
    reasoning: str
    used_fallback: bool = False


_UDYAM_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("udyam update", "Udyam Registration Update"),
    ("update udyam", "Udyam Registration Update"),
    ("verify udyam", "Udyam Certificate Verification"),
    ("udyam verification", "Udyam Certificate Verification"),
    ("existing udyam", "Existing Udyam Certificate Assistance"),
    ("udyam certificate", "Existing Udyam Certificate Assistance"),
    ("msme eligibility", "MSME Eligibility Guidance"),
    ("udyam", "New MSME Registration"),
    ("udyog aadhaar", "Existing Udyam Certificate Assistance"),
    ("msme", "New MSME Registration"),
)

_MCA_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("private limited", "Private Limited Company Registration"),
    ("pvt ltd", "Private Limited Company Registration"),
    ("pvt. ltd", "Private Limited Company Registration"),
    ("one person company", "One Person Company Registration"),
    ("opc", "One Person Company Registration"),
    ("limited liability partnership", "LLP Registration"),
    ("llp", "LLP Registration"),
    ("name approval", "Company Name Approval"),
    ("spice+", "Company Registration (SPICe+)"),
    ("din", "DIN and DSC Assistance"),
    ("dsc", "DIN and DSC Assistance"),
    ("roc", "Annual ROC Filing"),
    ("aoc-4", "Annual ROC Filing"),
    ("mgt-7", "Annual ROC Filing"),
    ("director", "Director-Related Compliance"),
    ("closure", "Company Closure"),
    ("strike off", "Company Closure"),
    ("mca", "MCA Services"),
    ("incorporate", "Company Incorporation"),
    ("company registration", "Company Registration"),
)

_COMPLIANCE_KEYWORDS: Tuple[Tuple[str, str], ...] = (
    ("gst registration", "GST Registration"),
    ("gst return", "GST Returns Filing"),
    ("gstr", "GST Returns Filing"),
    ("gst", "GST Registration and Returns"),
    ("tds", "Income Tax and TDS Filing"),
    ("income tax", "Income Tax and TDS Filing"),
    ("itr", "Income Tax and TDS Filing"),
    ("bookkeeping", "Accounting and Bookkeeping"),
    ("accounting", "Accounting and Bookkeeping"),
    ("audit", "Audit-Related Assistance"),
    ("labour", "Labour Law Compliance"),
    ("labor", "Labour Law Compliance"),
    ("epf", "Labour Law Compliance"),
    ("esic", "Labour Law Compliance"),
    ("esi", "Labour Law Compliance"),
    ("pf ", "Labour Law Compliance"),
    ("annual compliance", "Annual Compliance"),
    ("business compliance", "Business Compliance"),
)


def classify_with_keywords(text: str) -> ClassificationResult:
    """Fast deterministic keyword classification used as pre-check and API fallback."""
    lowered = f" {text.lower().strip()} "

    for kw, specific in _UDYAM_KEYWORDS:
        if kw in lowered:
            return ClassificationResult(
                service_category="Udyam Registration",
                service_type=specific,
                confidence="high",
                reasoning=f"Matched Udyam/MSME keyword '{kw.strip()}'.",
                used_fallback=True,
            )

    for kw, specific in _MCA_KEYWORDS:
        if kw in lowered:
            return ClassificationResult(
                service_category="MCA Services",
                service_type=specific,
                confidence="high",
                reasoning=f"Matched MCA/corporate keyword '{kw.strip()}'.",
                used_fallback=True,
            )

    for kw, specific in _COMPLIANCE_KEYWORDS:
        if kw in lowered:
            return ClassificationResult(
                service_category="Business Compliance",
                service_type=specific,
                confidence="high",
                reasoning=f"Matched compliance/tax keyword '{kw.strip()}'.",
                used_fallback=True,
            )

    return ClassificationResult(
        service_category=None,
        service_type=None,
        confidence="low",
        reasoning="No specific service category keyword detected yet.",
        used_fallback=True,
    )


def classify_service(
    user_message: str,
    client: Optional[genai.Client] = None,
    model: Optional[str] = None,
    current_category: Optional[str] = None,
) -> ClassificationResult:
    """Classify the user's message using Gemini with keyword fallback."""
    keyword_result = classify_with_keywords(user_message)

    if client is None or not model:
        return keyword_result

    prompt = (
        f"Current active service category: {current_category or 'None'}\n"
        f"User message: {user_message}\n\n"
        "Identify the requested service category and specific service type."
    )

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=CLASSIFIER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=ClassificationSchema,
                temperature=0.1,
            ),
        )
        parsed = ClassificationSchema.model_validate_json(response.text)
        if parsed.service_category:
            return ClassificationResult(
                service_category=parsed.service_category,
                service_type=parsed.service_type or keyword_result.service_type,
                confidence=parsed.confidence,
                reasoning=parsed.reasoning,
                used_fallback=False,
            )
        return keyword_result
    except Exception:
        return keyword_result
