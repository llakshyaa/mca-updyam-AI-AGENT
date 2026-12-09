
"""Gemini-powered Business Compliance & Registration Consultant."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

from backend.conversation import (
    FIELD_QUESTIONS,
    apply_profile_updates,
    compute_missing_information,
    format_missing_labels,
    get_collected_summary,
    is_sufficient_for_report,
    sanitize_user_input,
)
from backend.report_generator import generate_report
from backend.service_classifier import classify_service
from config import AppConfig, get_config
from prompts import CONSULTANT_SYSTEM_PROMPT


# ---------------------------------------------------------------------
# Gemini structured output schemas
# ---------------------------------------------------------------------

class ExtractedProfileUpdates(BaseModel):
    """Fields Gemini may extract or update from a user's message."""

    service_category: Optional[str] = Field(
        default=None,
        description="Business Compliance, MCA Services, or Udyam Registration.",
    )
    service_type: Optional[str] = None
    customer_name: Optional[str] = None
    business_name: Optional[str] = None
    state: Optional[str] = None
    requirement_summary: Optional[str] = None

    # Business Compliance
    business_type: Optional[str] = None
    is_registered: Optional[str] = None
    gst_available: Optional[str] = None
    compliance_service: Optional[str] = None
    registration_or_existing: Optional[str] = None
    financial_year_or_period: Optional[str] = None
    previous_returns_filed: Optional[str] = None
    pending_notices_or_issues: Optional[str] = None

    # MCA Services
    new_or_existing: Optional[str] = None
    entity_type: Optional[str] = None
    proposed_company_name: Optional[str] = None
    directors_or_partners_count: Optional[str] = None
    nature_of_business: Optional[str] = None
    din_available: Optional[str] = None
    dsc_available: Optional[str] = None
    identity_address_docs_available: Optional[str] = None

    # Udyam Registration
    organization_type: Optional[str] = None
    ownership_structure: Optional[str] = None
    business_activity: Optional[str] = None
    aadhaar_available: Optional[bool] = None
    pan_available: Optional[bool] = None
    investment: Optional[str] = None
    turnover: Optional[str] = None


class ConsultantTurnSchema(BaseModel):
    """Structured response produced by Gemini on each turn."""

    updated_fields: ExtractedProfileUpdates = Field(
        default_factory=ExtractedProfileUpdates
    )

    assistant_reply: str = Field(
        description=(
            "A natural consultant reply. Acknowledge the user's answer "
            "and ask at most one relevant follow-up question."
        )
    )

    user_wants_report_now: bool = Field(default=False)


@dataclass
class AgentTurnResult:
    """Result returned to the Streamlit frontend."""

    assistant_message: str
    updated_profile: Dict[str, Any]
    sanitized_user_message: str
    warnings: List[str]
    ready_for_report: bool
    user_requested_report: bool = False
    error_message: Optional[str] = None


# ---------------------------------------------------------------------
# Main agent
# ---------------------------------------------------------------------

class ComplianceAgent:
    """Orchestrates classification, intake, Gemini responses and reports."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
    ) -> None:

        self.config = config or get_config()
        self._client: Optional[genai.Client] = None

        if self.config.is_api_key_configured:
            self._client = genai.Client(
                api_key=self.config.gemini_api_key
            )

    @property
    def has_client(self) -> bool:
        return self._client is not None

    # -----------------------------------------------------------------
    # Input sanitization
    # -----------------------------------------------------------------

    def sanitize_question(self, question: str):
        """Compatibility method expected by app.py."""

        cleaned, flags, warnings = sanitize_user_input(
            (question or "").strip()
        )

        return cleaned, warnings, flags

    # -----------------------------------------------------------------
    # Dynamic intake and profile extraction
    # -----------------------------------------------------------------

    def handle_turn(
        self,
        user_message: str,
        chat_history: List[Dict[str, str]],
        current_profile: Dict[str, Any],
    ) -> AgentTurnResult:

        cleaned = (user_message or "").strip()

        if not cleaned:
            return AgentTurnResult(
                assistant_message="Please describe what business compliance or registration help you need.",
                updated_profile=current_profile,
                sanitized_user_message="",
                warnings=["Input cannot be empty."],
                ready_for_report=is_sufficient_for_report(
                    current_profile
                ),
            )

        sanitized_text, detected_flags, privacy_warnings = (
            sanitize_user_input(cleaned)
        )

        working_profile = apply_profile_updates(
            current_profile,
            detected_flags,
        )

        # Handle missing API key.
        if self._client is None:

            if not working_profile.get("service_category"):
                clf = classify_service(
                    sanitized_text,
                    client=None,
                    model=None,
                )

                if clf.service_category:
                    working_profile = apply_profile_updates(
                        working_profile,
                        {
                            "service_category": clf.service_category,
                            "service_type": clf.service_type,
                        },
                    )

            return AgentTurnResult(
                assistant_message=(
                    "Gemini API key is not configured. Please add "
                    "GEMINI_API_KEY to your .env file and restart "
                    "the application."
                ),
                updated_profile=working_profile,
                sanitized_user_message=sanitized_text,
                warnings=privacy_warnings,
                ready_for_report=is_sufficient_for_report(
                    working_profile
                ),
                error_message="Missing GEMINI_API_KEY configuration.",
            )

        # Classify service.
        if not working_profile.get("service_category"):

            clf = classify_service(
                sanitized_text,
                client=self._client,
                model=self.config.gemini_model,
                current_category=working_profile.get(
                    "service_category"
                ),
            )

            if clf.service_category:
                working_profile = apply_profile_updates(
                    working_profile,
                    {
                        "service_category": clf.service_category,
                        "service_type": clf.service_type,
                        "requirement_summary": sanitized_text,
                    },
                )

        # Calculate missing information.
        missing_keys = compute_missing_information(
            working_profile
        )

        missing_labels = format_missing_labels(
            missing_keys
        )

        suggested_next_field = (
            missing_keys[0] if missing_keys else None
        )

        suggested_next_question = (
            FIELD_QUESTIONS.get(suggested_next_field, "")
            if suggested_next_field
            else ""
        )

        recent_history = chat_history[-10:]

        history_text = "\n".join(
            f"{msg['role'].upper()}: {msg['content']}"
            for msg in recent_history
        )

        turn_prompt = f"""
Recent Conversation:
{history_text}

Latest User Message:
{sanitized_text}

Current Collected Customer Profile:
{json.dumps(get_collected_summary(working_profile), indent=2, default=str)}

Missing Required Fields:
{missing_labels}

Suggested Next Question:
{suggested_next_question or "None - all key intake fields collected."}

Instructions:
1. Extract new or corrected information from the latest user message.
2. Use only the defined profile fields.
3. Recognize changes in service category.
4. Acknowledge what the user shared.
5. Ask AT MOST ONE relevant follow-up question.
6. Skip questions whose answers are already available.
7. Do not ask for actual Aadhaar or PAN numbers.
8. Avoid unnecessary questions.
9. If all required information is collected, tell the user they can generate the final report.
10. If the user explicitly asks for a report, set user_wants_report_now to true.
11. Never invent government fees, rules or eligibility conditions.
"""

        try:
            response = self._client.models.generate_content(
                model=self.config.gemini_model,
                contents=turn_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=CONSULTANT_SYSTEM_PROMPT,
                    response_mime_type="application/json",
                    response_schema=ConsultantTurnSchema,
                    temperature=0.3,
                ),
            )

            parsed = ConsultantTurnSchema.model_validate_json(
                response.text
            )

        except errors.APIError as exc:

            return AgentTurnResult(
                assistant_message=(
                    "I encountered a Gemini API error while processing "
                    "your request. Please check your API key, model "
                    "name and quota, then try again."
                ),
                updated_profile=working_profile,
                sanitized_user_message=sanitized_text,
                warnings=privacy_warnings,
                ready_for_report=is_sufficient_for_report(
                    working_profile
                ),
                error_message=(
                    f"Gemini APIError ({exc.code}): {exc.message}"
                ),
            )

        except Exception as exc:

            return AgentTurnResult(
                assistant_message=(
                    "Sorry, I encountered a temporary issue while "
                    "processing your request. Please try again."
                ),
                updated_profile=working_profile,
                sanitized_user_message=sanitized_text,
                warnings=privacy_warnings,
                ready_for_report=is_sufficient_for_report(
                    working_profile
                ),
                error_message=f"Unexpected error: {exc}",
            )

        # Apply extracted profile updates.
        updates_dict = parsed.updated_fields.model_dump(
            exclude_none=True
        )

        updated_profile = apply_profile_updates(
            working_profile,
            updates_dict,
        )

        ready = is_sufficient_for_report(
            updated_profile
        )

        reply_text = parsed.assistant_reply.strip()

        if privacy_warnings:
            warning_block = "\n".join(
                f"> **Privacy Note:** {warning}"
                for warning in privacy_warnings
            )

            reply_text = (
                f"{warning_block}\n\n{reply_text}"
            )

        return AgentTurnResult(
            assistant_message=reply_text,
            updated_profile=updated_profile,
            sanitized_user_message=sanitized_text,
            warnings=privacy_warnings,
            ready_for_report=ready,
            user_requested_report=parsed.user_wants_report_now,
        )

    # -----------------------------------------------------------------
    # Fast streaming Q&A
    # -----------------------------------------------------------------

    def stream_answer(
        self,
        question: str,
        history: List[Dict[str, str]],
        profile: Dict[str, Any],
        use_cache: bool = False,
    ):
        """Stream answers for normal questions without structured extraction."""

        if self._client is None:
            yield (
                "Please configure GEMINI_API_KEY in your .env file "
                "to enable AI responses."
            )
            return

        history_text = "\n".join(
            f"{msg['role'].upper()}: {msg['content']}"
            for msg in history[-6:]
        )

        prompt = f"""
Customer profile:
{json.dumps(get_collected_summary(profile), default=str)}

Recent conversation:
{history_text}

User question:
{question}

Instructions:
- Answer as a helpful Indian business compliance consultant.
- Explain MCA services, Udyam registration and business compliance.
- Use simple, practical language.
- Keep answers concise and relevant.
- Do not invent government rules, fees or deadlines.
- Mention official verification where necessary.
- Ask a follow-up only when genuinely needed.
"""

        try:
            response = self._client.models.generate_content_stream(
                model=self.config.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=CONSULTANT_SYSTEM_PROMPT,
                    temperature=0.3,
                ),
            )

            for chunk in response:
                if chunk.text:
                    yield chunk.text

        except errors.APIError as exc:
            yield (
                f"Gemini API error ({exc.code}): {exc.message}"
            )

        except Exception as exc:
            yield f"Unable to process your question: {exc}"

    # -----------------------------------------------------------------
    # Report generation
    # -----------------------------------------------------------------

    def build_report(
        self,
        profile: Dict[str, Any],
    ) -> Dict[str, Any]:

        """Generate the structured compliance and registration report."""

        return generate_report(
            profile=profile,
            client=self._client,
            model=self.config.gemini_model,
            app_config=self.config,
        )
