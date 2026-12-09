"""Streamlit frontend: step-by-step guided intake + AI chat + report generation."""

from __future__ import annotations

import json

import streamlit as st

from agent import ComplianceAgent
from backend.conversation import (
    apply_profile_updates,
    compute_missing_information,
    create_empty_profile,
    format_missing_labels,
    get_collected_summary,
    get_required_fields_for_profile,
    is_sufficient_for_report,
)
from backend.report_generator import format_report_text, generate_report_pdf
from config import SERVICE_CATEGORIES, get_config
from prompts import INITIAL_GREETING


st.set_page_config(
    page_title="Business Compliance Assistant",
    page_icon="📋",
    layout="wide",
)

MAX_HISTORY = 8

SUGGESTED_QUESTIONS = [
    "What documents do I need for Udyam registration?",
    "Pvt Ltd vs LLP: which is better for me?",
    "What annual filings does a private company need?",
    "Is Udyam registration free?",
]

INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
    "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan",
    "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal", "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu", "Delhi",
    "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
]

YES_NO = ["Yes", "No"]

ENTITY_OPTIONS = [
    "Proprietorship",
    "Partnership",
    "LLP",
    "Private Limited",
    "Public Limited",
    "One Person Company (OPC)",
    "Section 8 Company",
    "Other",
]

# Field format: (profile_key, label, widget_type, options)
# widget_type: text | select | yesno | bool
COMMON_FIELDS = [
    ("customer_name", "Your name", "text", None),
    ("business_name", "Business name (if any)", "text", None),
    ("state", "State / UT", "select", INDIAN_STATES),
]

CATEGORY_FIELDS = {
    "compliance": [
        ("business_type", "Business type", "select", ENTITY_OPTIONS),
        ("is_registered", "Is the business already registered?", "yesno", YES_NO),
        ("gst_available", "Do you have a GST registration?", "yesno", YES_NO),
        (
            "compliance_service",
            "Which compliance service do you need?",
            "select",
            [
                "GST registration / returns",
                "Income tax return",
                "TDS",
                "ROC / annual filing",
                "Licence / registration",
                "Other",
            ],
        ),
        (
            "registration_or_existing",
            "New registration or existing compliance?",
            "select",
            ["New registration", "Existing compliance"],
        ),
        ("financial_year_or_period", "Financial year / period (e.g. FY 2025-26)", "text", None),
        (
            "previous_returns_filed",
            "Were previous returns filed?",
            "select",
            ["Yes", "No", "Not applicable"],
        ),
        ("pending_notices_or_issues", "Any pending notices or issues?", "text", None),
    ],
    "mca": [
        (
            "new_or_existing",
            "Starting a new business or managing an existing company?",
            "select",
            ["Starting a new business", "Managing an existing company"],
        ),
        (
            "entity_type",
            "Entity type",
            "select",
            [
                "Private Limited",
                "LLP",
                "One Person Company (OPC)",
                "Section 8 Company",
                "Public Limited",
            ],
        ),
        ("proposed_company_name", "Proposed company / LLP name", "text", None),
        (
            "directors_or_partners_count",
            "Number of directors / partners",
            "select",
            ["1", "2", "3", "4", "5", "6 or more"],
        ),
        ("nature_of_business", "Main business activity", "text", None),
        ("din_available", "Do directors already hold a DIN?", "yesno", YES_NO),
        ("dsc_available", "Do directors already hold a DSC?", "yesno", YES_NO),
        (
            "identity_address_docs_available",
            "Are identity & address proofs available?",
            "yesno",
            YES_NO,
        ),
    ],
    "udyam": [
        (
            "organization_type",
            "Organisation type",
            "select",
            [
                "Proprietorship",
                "Partnership",
                "LLP",
                "Private Limited",
                "Public Limited",
                "HUF",
                "Co-operative Society",
                "Other",
            ],
        ),
        (
            "ownership_structure",
            "Ownership",
            "select",
            ["Individual owner", "Multiple partners / directors"],
        ),
        ("business_activity", "Business activity", "select", ["Manufacturing", "Services", "Both"]),
        ("aadhaar_available", "Does the owner/authorised person have Aadhaar?", "bool", None),
        ("pan_available", "Is PAN available?", "bool", None),
        ("investment", "Investment in plant, machinery & equipment (e.g. ₹15 lakh)", "text", None),
        ("turnover", "Annual turnover (e.g. ₹60 lakh)", "text", None),
    ],
}


def _category_key(category: str) -> str:
    low = (category or "").lower()
    if "mca" in low:
        return "mca"
    if "udyam" in low:
        return "udyam"
    return "compliance"


# ---------------------------------------------------------------------------
# Session state and agent
# ---------------------------------------------------------------------------

@st.cache_resource
def get_agent() -> ComplianceAgent:
    """Build the agent (and Gemini client) once, not on every Streamlit rerun."""
    return ComplianceAgent(config=get_config())


def _init_session_state() -> None:
    st.session_state.setdefault(
        "messages",
        [{"role": "assistant", "content": INITIAL_GREETING}],
    )
    st.session_state.setdefault("profile", create_empty_profile())
    st.session_state.setdefault("report", None)
    st.session_state.setdefault("last_error", None)
    st.session_state.setdefault("form_version", 0)
    st.session_state.setdefault("intake_step", 0)
    st.session_state.setdefault("intake_complete", False)


def _reset_conversation() -> None:
    """Reset chat, profile, report and guided intake."""
    st.session_state.messages = [{"role": "assistant", "content": INITIAL_GREETING}]
    st.session_state.profile = create_empty_profile()
    st.session_state.report = None
    st.session_state.last_error = None
    st.session_state.form_version = st.session_state.get("form_version", 0) + 1
    st.session_state.intake_step = 0
    st.session_state.intake_complete = False

    for key in list(st.session_state.keys()):
        if key.startswith(("form_", "doc_")) or key == "category_radio":
            del st.session_state[key]


def _start_category(name: str) -> None:
    _reset_conversation()
    st.session_state.profile = apply_profile_updates(
        st.session_state.profile,
        {"service_category": name},
    )
    st.session_state["category_radio"] = name


def _on_category_change() -> None:
    category = st.session_state.get("category_radio")
    if category:
        st.session_state.profile = apply_profile_updates(
            st.session_state.profile,
            {"service_category": category},
        )
        st.session_state.intake_step = 0
        st.session_state.intake_complete = False
        st.session_state.form_version += 1
        st.session_state.report = None


# ---------------------------------------------------------------------------
# Guided intake widgets
# ---------------------------------------------------------------------------

def _render_field(profile: dict, key: str, label: str, kind: str, options, scope: str):
    """Render one widget, pre-filled from the current profile."""
    widget_key = f"form_{st.session_state.form_version}_{scope}_{key}"
    current = profile.get(key)
    has_current = current not in (None, "")

    if kind == "text":
        return st.text_input(
            label,
            value=str(current) if has_current else "",
            key=widget_key,
        )

    if kind in ("yesno", "bool"):
        if isinstance(current, bool):
            index = 0 if current else 1
        elif has_current and str(current).strip().title() in YES_NO:
            index = YES_NO.index(str(current).strip().title())
        else:
            index = None

        choice = st.radio(
            label,
            YES_NO,
            index=index,
            horizontal=True,
            key=widget_key,
        )

        if choice is None:
            return None

        return (choice == "Yes") if kind == "bool" else choice

    # Select field
    choices = list(options or [])
    if has_current and str(current) not in choices:
        choices.append(str(current))

    index = choices.index(str(current)) if has_current else None

    return st.selectbox(
        label,
        choices,
        index=index,
        placeholder="Select...",
        key=widget_key,
    )


def _render_guided_intake() -> None:
    """Render a short wizard, showing up to three related fields per step."""
    profile = st.session_state.profile
    categories = list(SERVICE_CATEGORIES.keys())

    # Keep category radio synchronized with profile.
    profile_category = profile.get("service_category")
    if (
        profile_category in categories
        and st.session_state.get("category_radio") != profile_category
    ):
        st.session_state["category_radio"] = profile_category

    st.markdown("### Guided Registration Assessment")

    st.radio(
        "What do you need help with?",
        categories,
        index=None,
        horizontal=True,
        key="category_radio",
        on_change=_on_category_change,
        label_visibility="collapsed",
    )

    category = st.session_state.get("category_radio")
    if not category:
        st.info("Select a service to begin your assessment.")
        return

    scope = _category_key(category)
    service_details = SERVICE_CATEGORIES[category]

    st.caption(service_details["description"])

    # Combine service-specific and common questions.
    all_fields = [
        (
            "service_type",
            "Which specific service do you need?",
            "select",
            service_details["examples"],
        )
    ]
    all_fields.extend(COMMON_FIELDS)
    all_fields.extend(CATEGORY_FIELDS[scope])
    all_fields.append(
        (
            "requirement_summary",
            "Anything else we should know? (Optional)",
            "text",
            None,
        )
    )

    # Show at most three fields per screen.
    steps = [
        all_fields[index:index + 3]
        for index in range(0, len(all_fields), 3)
    ]

    total_steps = len(steps)
    step = min(st.session_state.intake_step, total_steps - 1)
    st.session_state.intake_step = step

    if st.session_state.intake_complete:
        st.success("Your guided assessment is complete!")

        with st.expander("Review your collected information", expanded=True):
            _render_collected_summary(st.session_state.profile)

        st.info("Generate your report when you are ready.")
        if st.button("Edit my answers", key="edit_guided_answers"):
            st.session_state.intake_complete = False
            st.session_state.intake_step = 0
            st.session_state.form_version += 1
            st.rerun()
        return

    st.progress((step + 1) / total_steps)
    st.caption(f"Step {step + 1} of {total_steps}")

    values = {}
    back_clicked = False
    next_clicked = False

    form_key = f"guided_step_{scope}_{step}_{st.session_state.form_version}"

    with st.form(form_key):
        for key, label, kind, options in steps[step]:
            values[key] = _render_field(
                profile,
                key,
                label,
                kind,
                options,
                scope,
            )

        back_col, next_col = st.columns(2)

        with back_col:
            if step > 0:
                back_clicked = st.form_submit_button(
                    "← Back",
                    use_container_width=True,
                )

        with next_col:
            button_label = (
                "Finish assessment"
                if step == total_steps - 1
                else "Next →"
            )
            next_clicked = st.form_submit_button(
                button_label,
                type="primary",
                use_container_width=True,
            )

    if back_clicked or next_clicked:
        updates = {
            key: value
            for key, value in values.items()
            if value not in (None, "")
        }
        updates["service_category"] = category

        st.session_state.profile = apply_profile_updates(
            st.session_state.profile,
            updates,
        )

        if back_clicked:
            st.session_state.intake_step = max(0, step - 1)
        elif next_clicked:
            if step == total_steps - 1:
                st.session_state.intake_complete = True
            else:
                st.session_state.intake_step = step + 1

        # New widget keys ensure the next page uses the latest saved profile.
        st.session_state.form_version += 1
        st.rerun()


# ---------------------------------------------------------------------------
# AI chat
# ---------------------------------------------------------------------------

def _get_natural_reply(response) -> str:
    """Return only the user-facing text, never internal JSON/profile data."""
    if isinstance(response, dict):
        data = response
    else:
        raw = str(response or "").strip()
        if not raw:
            return "I'm sorry, I couldn't generate a response. Please try again."

        # Handle JSON wrapped in Markdown code fences.
        cleaned = raw
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`").strip()
            if cleaned.lower().startswith("json"):
                cleaned = cleaned[4:].strip()

        try:
            data = json.loads(cleaned)
        except (json.JSONDecodeError, TypeError):
            # Ordinary natural-language response: display it unchanged.
            return raw

    if isinstance(data, dict):
        reply = (
            data.get("assistant_reply")
            or data.get("assistant_message")
            or data.get("reply")
            or data.get("response")
        )
        next_question = data.get("next_question")

        if reply is not None:
            reply = str(reply).strip()
            if next_question:
                next_question = str(next_question).strip()
                if next_question and next_question not in reply:
                    reply = f"{reply}\n\n{next_question}" if reply else next_question
            return reply or "Let's continue. Could you tell me a little more?"

    # Do not expose an unrecognized structured object to the user.
    return "I understood your message. Could you tell me a little more about what you need help with?"


def _render_collected_summary(profile: dict) -> None:
    """Show collected details as readable labels instead of raw JSON."""
    summary = get_collected_summary(profile)
    if not isinstance(summary, dict) or not summary:
        st.caption("No details have been collected yet.")
        return

    for key, value in summary.items():
        if value in (None, "", [], {}):
            continue
        label = str(key).replace("_", " ").strip().capitalize()
        if isinstance(value, (dict, list)):
            value = ", ".join(str(item) for item in value) if isinstance(value, list) else "; ".join(
                f"{nested_key.replace('_', ' ')}: {nested_value}"
                for nested_key, nested_value in value.items()
            )
        st.markdown(f"- **{label}:** {value}")


def _handle_question(
    agent: ComplianceAgent,
    raw_question: str,
    chat_box,
    *,
    autofill: bool,
    use_cache: bool,
) -> None:
    clean, warnings, flags = agent.sanitize_question(raw_question)
    if not clean:
        return

    # Never send or store sensitive values: only sanitized text is used below.
    if flags:
        st.session_state.profile = apply_profile_updates(
            st.session_state.profile,
            flags,
        )

    history = list(st.session_state.messages)[-MAX_HISTORY:]
    st.session_state.messages.append({"role": "user", "content": clean})
    privacy_block = "\n".join(f"> **Privacy Note:** {warning}" for warning in warnings)

    with chat_box:
        with st.chat_message("user"):
            st.markdown(clean)

        with st.chat_message("assistant"):
            if autofill:
                with st.spinner("Thinking..."):
                    result = agent.handle_turn(
                        user_message=clean,
                        chat_history=history,
                        current_profile=st.session_state.profile,
                    )

                answer = _get_natural_reply(result.assistant_message)
                st.session_state.profile = result.updated_profile
                st.session_state.last_error = result.error_message
                st.session_state.form_version += 1
                st.markdown(answer)
            else:
                if privacy_block:
                    st.markdown(privacy_block)

                # Collect the generated text first so a JSON response can be
                # converted into a normal chat reply before it reaches the UI.
                raw_answer = "".join(
                    str(chunk)
                    for chunk in agent.stream_answer(
                        clean,
                        history,
                        st.session_state.profile,
                        use_cache=use_cache,
                    )
                )
                answer = _get_natural_reply(raw_answer)
                st.markdown(answer)

                if privacy_block:
                    answer = f"{privacy_block}\n\n{answer}"

    st.session_state.messages.append({"role": "assistant", "content": answer})

    if autofill:
        if result.user_requested_report:
            with st.spinner("Building your report..."):
                st.session_state.report = agent.build_report(
                    st.session_state.profile
                )
        st.rerun()


def _render_chat(agent: ComplianceAgent) -> None:
    autofill = st.toggle(
        "Fill in my details from this chat (a bit slower)",
        value=False,
        help=(
            "Off: fast streaming answers to your questions. "
            "On: the AI also extracts details from your messages and asks follow-ups."
        ),
    )

    chat_box = st.container()
    with chat_box:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    st.caption("Quick questions:")
    columns = st.columns(len(SUGGESTED_QUESTIONS))
    clicked = None

    for column, question in zip(columns, SUGGESTED_QUESTIONS):
        if column.button(
            question,
            key=f"sq_{question}",
            use_container_width=True,
        ):
            clicked = question

    typed = st.chat_input(
        "Ask anything about MCA, Udyam or business registration..."
    )

    if clicked:
        _handle_question(
            agent,
            clicked,
            chat_box,
            autofill=False,
            use_cache=True,
        )
    elif typed and typed.strip():
        _handle_question(
            agent,
            typed,
            chat_box,
            autofill=autofill,
            use_cache=False,
        )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _render_sidebar(agent: ComplianceAgent) -> None:
    with st.sidebar:
        st.header("Supported Services")

        for index, (name, details) in enumerate(
            SERVICE_CATEGORIES.items(),
            start=1,
        ):
            with st.expander(
                f"{index}. {name}",
                expanded=(index == 1),
            ):
                st.caption(details["description"])
                st.markdown(
                    "\n".join(f"- {example}" for example in details["examples"])
                )
                st.button(
                    f"Start {name}",
                    key=f"quick_start_{name}",
                    use_container_width=True,
                    on_click=_start_category,
                    args=(name,),
                )

        st.divider()
        st.subheader("Intake Progress")

        profile = st.session_state.profile
        st.write(
            f"**Category:** {profile.get('service_category') or 'Not selected yet'}"
        )

        if profile.get("service_type"):
            st.write(f"**Service:** {profile['service_type']}")

        required = get_required_fields_for_profile(profile)
        missing = compute_missing_information(profile)
        completed = max(0, len(required) - len(missing))
        total = max(1, len(required))

        st.progress(completed / total)
        st.caption(f"{completed} of {total} key details collected")

        with st.expander("Review collected details", expanded=False):
            _render_collected_summary(profile)

        st.divider()
        config = agent.config

        if config.is_api_key_configured:
            st.success(f"Gemini connected (`{config.gemini_model}`)")
        else:
            st.warning(
                "Add `GEMINI_API_KEY` to `.env` or Streamlit Secrets "
                "to enable live AI replies."
            )


# ---------------------------------------------------------------------------
# Report rendering
# ---------------------------------------------------------------------------

def _render_report_section(report: dict) -> None:
    """Display the generated report and downloadable files."""
    st.divider()
    st.subheader("Structured Compliance & Registration Report")

    customer_info = report["customer_information"]
    selected_service = report["selected_service"]
    eligibility = report["eligibility_assessment"]
    registration_process = report["registration_process"]
    estimated_charges = report["estimated_charges"]
    final_status = report["final_status"]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 1. Customer Information")
        st.markdown(
            f"- **Customer Name:** {customer_info['customer_name']}\n"
            f"- **Business Name:** {customer_info['business_name']}\n"
            f"- **Business / Entity Type:** {customer_info['business_type']}\n"
            f"- **Business Location:** {customer_info['business_location']}"
        )

    with col2:
        st.markdown("#### 2. Selected Service")
        st.markdown(
            f"- **Main Category:** {selected_service['category']}\n"
            f"- **Specific Service:** {selected_service['specific_service']}\n"
            f"- **Requirements:** {selected_service['requirements']}"
        )

    st.markdown("#### 3. Eligibility Assessment")
    st.info(eligibility["summary"])

    with st.expander("Eligibility Conditions & Verification Notes", expanded=True):
        st.markdown("**Relevant Conditions & Guidance:**")
        for condition in eligibility["conditions"]:
            st.markdown(f"- {condition}")

        st.markdown("**Information Requiring Verification:**")
        for item in eligibility["missing_for_verification"]:
            st.markdown(f"- {item}")

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### 4. Required Documents Checklist")
        documents = report["required_documents"]
        ticked = sum(
            bool(st.checkbox(document, key=f"doc_{index}"))
            for index, document in enumerate(documents)
        )
        st.progress(ticked / max(1, len(documents)))
        st.caption(f"{ticked} of {len(documents)} documents ready")

    with col4:
        st.markdown("#### 5. Registration / Compliance Process")
        for index, step in enumerate(registration_process["steps"], start=1):
            st.markdown(f"{index}. {step}")

        if registration_process["official_sources"]:
            st.markdown("**Official Portals:**")
            for name, url in registration_process["official_sources"]:
                st.markdown(f"- [{name}]({url})")

    st.markdown("#### 6. Estimated Charges")
    st.markdown(
        f"- **Government Fees:** {estimated_charges['government_fees']}\n"
        f"- **Professional Service Charges:** {estimated_charges['professional_charges']}\n"
        f"- **Additional Costs:** {estimated_charges['additional_costs']}"
    )

    st.markdown("#### 7. Final Status")
    status_col1, status_col2 = st.columns(2)

    with status_col1:
        st.markdown("**Information Collected:**")
        for item in final_status["information_collected"]:
            st.markdown(f"- {item}")

        st.markdown("**Information Pending:**")
        for item in final_status["information_pending"]:
            st.markdown(f"- {item}")

    with status_col2:
        st.markdown("**Recommended Next Steps:**")
        for item in final_status["recommended_next_steps"]:
            st.markdown(f"- {item}")

    st.caption(f"Disclaimer: {final_status['disclaimer']}")

    download_col1, download_col2 = st.columns(2)

    with download_col1:
        st.download_button(
            "Download Report (PDF)",
            data=generate_report_pdf(report),
            file_name="business_compliance_report.pdf",
            mime="application/pdf",
            use_container_width=True,
            type="primary",
        )

    with download_col2:
        st.download_button(
            "Download Report (Text)",
            data=format_report_text(report).encode("utf-8"),
            file_name="business_compliance_report.txt",
            mime="text/plain",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------

def main() -> None:
    _init_session_state()

    agent = get_agent()
    config = agent.config

    _render_sidebar(agent)

    st.title("Business Compliance Assistant")
    st.caption(
        "Complete a short guided assessment, review your details, "
        "and ask the AI questions about MCA, Udyam and business compliance."
    )

    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)

    if not config.is_api_key_configured:
        st.warning(
            "**Setup Required:** `GEMINI_API_KEY` is not set. "
            "Add it to `.env` or Streamlit Secrets."
        )

    if st.session_state.last_error:
        st.error(f"Notice: {st.session_state.last_error}")

    button_col1, button_col2, button_col3 = st.columns([1.2, 1.4, 2.4])

    with button_col1:
        st.button(
            "Clear Conversation",
            use_container_width=True,
            on_click=_reset_conversation,
        )

    with button_col2:
        if st.button(
            "Generate Final Report",
            type="primary",
            use_container_width=True,
        ):
            profile = st.session_state.profile

            if not profile.get("service_category"):
                st.warning("Please choose a service first in the Guided Intake tab.")
            else:
                missing = compute_missing_information(profile)

                if missing:
                    st.info(
                        "Some details are still pending ("
                        + ", ".join(format_missing_labels(missing))
                        + "). They will be marked as pending in the report."
                    )

                # Reset document checklist for a newly generated report.
                for key in [
                    key for key in st.session_state if key.startswith("doc_")
                ]:
                    del st.session_state[key]

                with st.spinner("Building your report..."):
                    st.session_state.report = agent.build_report(profile)

    with button_col3:
        if is_sufficient_for_report(st.session_state.profile):
            st.success(
                "All key details collected. Ready to generate your final report!"
            )

    intake_tab, chat_tab = st.tabs(["✅ Guided Intake", "💬 Ask the AI"])

    with intake_tab:
        _render_guided_intake()

    with chat_tab:
        _render_chat(agent)

    if st.session_state.report:
        _render_report_section(st.session_state.report)


if __name__ == "__main__":
    main()
