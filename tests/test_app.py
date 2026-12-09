"""Automated unit and integration tests for Business Compliance Assistant."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from streamlit.testing.v1 import AppTest

from agent import ComplianceAgent, ConsultantTurnSchema, ExtractedProfileUpdates
from backend.conversation import (
    apply_profile_updates,
    compute_missing_information,
    create_empty_profile,
    is_sufficient_for_report,
    sanitize_user_input,
)
from backend.report_generator import (
    format_report_text,
    generate_report,
    generate_report_pdf,
)
from backend.service_classifier import classify_service, classify_with_keywords
from config import AppConfig
from prompts import INITIAL_GREETING


def test_initial_greeting_exact() -> None:
    assert INITIAL_GREETING == (
        "Hello! Welcome to Business Compliance Assistant. "
        "I can help you with Business Compliance, MCA Services, and Udyam Registration. "
        "What service are you looking for?"
    )


def test_keyword_classifier_all_categories() -> None:
    assert classify_with_keywords("I want GST registration for my shop").service_category == "Business Compliance"
    assert classify_with_keywords("Need to incorporate a Private Limited company").service_category == "MCA Services"
    assert classify_with_keywords("Help me apply for Udyam MSME registration").service_category == "Udyam Registration"


def test_classifier_falls_back_on_client_error() -> None:
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = RuntimeError("network error")
    res = classify_service("I need LLP registration", client=mock_client, model="gemini-3.5-flash-lite")
    assert res.service_category == "MCA Services"
    assert res.used_fallback is True


def test_sensitive_data_sanitization() -> None:
    raw = "My Aadhaar is 1234 5678 9012, PAN is ABCDE1234F, and OTP is 445566"
    sanitized, flags, warnings = sanitize_user_input(raw)
    assert "1234 5678 9012" not in sanitized
    assert "ABCDE1234F" not in sanitized
    assert "445566" not in sanitized
    assert flags["aadhaar_available"] is True
    assert flags["pan_available"] is True
    assert len(warnings) == 3


def test_udyam_profile_lifecycle_and_correction() -> None:
    profile = create_empty_profile("Udyam Registration")
    assert not is_sufficient_for_report(profile)
    assert "business_name" in profile["missing_information"]

    profile = apply_profile_updates(
        profile,
        {
            "service_type": "New MSME Registration",
            "business_name": "Sunrise Textiles",
            "organization_type": "Proprietorship",
            "ownership_structure": "Individual",
            "business_activity": "Manufacturing",
            "aadhaar_available": True,
            "pan_available": True,
            "gst_available": "No",
            "investment": "1.2 crore",
            "turnover": "4 crore",
            "state": "Gujarat",
        },
    )
    assert profile["missing_information"] == []
    assert is_sufficient_for_report(profile)

    # User corrects state
    profile = apply_profile_updates(profile, {"state": "Maharashtra"})
    assert profile["state"] == "Maharashtra"
    assert is_sufficient_for_report(profile)


def test_mca_existing_company_skips_proposed_name() -> None:
    profile = create_empty_profile("MCA Services")
    profile = apply_profile_updates(
        profile,
        {
            "service_type": "Annual ROC Filing",
            "new_or_existing": "Existing company",
        },
    )
    missing = compute_missing_information(profile)
    assert "proposed_company_name" not in missing
    assert "business_name" in missing


def test_report_generation_and_pdf_export_udyam() -> None:
    profile = apply_profile_updates(
        create_empty_profile("Udyam Registration"),
        {
            "service_type": "New MSME Registration",
            "business_name": "Sunrise Textiles — Unit 1",
            "organization_type": "Proprietorship",
            "ownership_structure": "Individual",
            "business_activity": "Manufacturing",
            "aadhaar_available": True,
            "pan_available": True,
            "gst_available": "No",
            "investment": "₹1.5 Crore",
            "turnover": "₹8 Crore",
            "state": "Maharashtra",
        },
    )
    report = generate_report(profile)
    assert "Micro Enterprise" in report["eligibility_assessment"]["summary"]
    assert "Rs. 0" in report["estimated_charges"]["government_fees"]
    assert len(report["required_documents"]) >= 4

    text_out = format_report_text(report)
    assert "1. CUSTOMER INFORMATION" in text_out
    assert "7. FINAL STATUS" in text_out

    pdf_bytes = generate_report_pdf(report)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000


def test_agent_handles_missing_key_and_empty_input() -> None:
    cfg = AppConfig(gemini_api_key="your_gemini_api_key_here", gemini_model="gemini-3.5-flash-lite")
    agent = ComplianceAgent(config=cfg)
    assert not agent.has_client

    empty_res = agent.handle_turn("   ", [], create_empty_profile())
    assert "Please enter a message" in empty_res.assistant_message

    no_key_res = agent.handle_turn("I want Udyam registration", [], create_empty_profile())
    assert no_key_res.updated_profile["service_category"] == "Udyam Registration"
    assert no_key_res.error_message is not None


def test_agent_mocked_gemini_turn_and_error_recovery() -> None:
    cfg = AppConfig(gemini_api_key="fake-test-key", gemini_model="gemini-3.5-flash-lite")
    agent = ComplianceAgent(config=cfg)

    turn_payload = ConsultantTurnSchema(
        updated_fields=ExtractedProfileUpdates(
            service_category="Business Compliance",
            service_type="GST Registration",
            compliance_service="GST Registration",
            business_name="Acme Traders",
        ),
        assistant_reply="Got it, Acme Traders! Which state is your business located in?",
        user_wants_report_now=False,
    )

    mock_client = MagicMock()
    # First call: classifier, Second call: consultant turn
    clf_resp = SimpleNamespace(
        text=json.dumps(
            {
                "service_category": "Business Compliance",
                "service_type": "GST Registration",
                "confidence": "high",
                "reasoning": "User asked for GST registration.",
            }
        )
    )
    turn_resp = SimpleNamespace(text=turn_payload.model_dump_json())
    mock_client.models.generate_content.side_effect = [clf_resp, turn_resp]
    agent._client = mock_client

    res = agent.handle_turn(
        "I need GST registration for Acme Traders",
        [{"role": "assistant", "content": INITIAL_GREETING}],
        create_empty_profile(),
    )
    assert res.error_message is None
    assert res.updated_profile["service_category"] == "Business Compliance"
    assert res.updated_profile["business_name"] == "Acme Traders"
    assert "Which state" in res.assistant_message

    # Verify graceful recovery when Gemini raises an unexpected error
    mock_client.models.generate_content.side_effect = RuntimeError("Service unavailable")
    err_res = agent.handle_turn("Karnataka", [], res.updated_profile)
    assert err_res.error_message is not None
    assert "temporary issue" in err_res.assistant_message


def test_streamlit_app_renders_initial_state_and_report() -> None:
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path).run(timeout=15)
    assert not at.exception
    assert any(t.value == "Business Compliance Assistant" for t in at.title)
    assert len(at.chat_message) >= 1
    assert INITIAL_GREETING in at.chat_message[0].markdown[0].value

    # Populate a complete Udyam profile in session_state and generate report via button
    at.session_state["profile"] = apply_profile_updates(
        create_empty_profile("Udyam Registration"),
        {
            "service_type": "New MSME Registration",
            "business_name": "Kiran Foods",
            "organization_type": "Proprietorship",
            "ownership_structure": "Individual",
            "business_activity": "Manufacturing",
            "aadhaar_available": True,
            "pan_available": True,
            "gst_available": "No",
            "investment": "50 lakh",
            "turnover": "2 crore",
            "state": "Karnataka",
        },
    )
    gen_btn = next(b for b in at.button if b.label == "Generate Final Report")
    gen_btn.click().run(timeout=15)
    assert not at.exception
    assert at.session_state["report"] is not None
    assert "Micro Enterprise" in at.session_state["report"]["eligibility_assessment"]["summary"]
