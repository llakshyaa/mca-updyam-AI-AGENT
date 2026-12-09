"""Streamlit frontend: checkbox/radio guided intake + fast streaming Q&A with the AI agent."""

from __future__ import annotations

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

st.set_page_config(page_title="Business Compliance Assistant", page_icon="📋", layout="wide")

MAX_HISTORY = 8  # messages sent to the model: fewer tokens means faster replies

SUGGESTED_QUESTIONS = [
    "What documents do I need for Udyam registration?",
    "Pvt Ltd vs LLP: which is better for me?",
    "What annual filings does a private company need?",
    "Is Udyam registration free?",
]

INDIAN_STATES = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh", "Goa", "Gujarat",
    "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka", "Kerala", "Madhya Pradesh",
    "Maharashtra", "Manipur", "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab",
    "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal", "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu", "Delhi", "Jammu and Kashmir", "Ladakh",
    "Lakshadweep", "Puducherry",
]

YES_NO = ["Yes", "No"]
ENTITY_OPTIONS = [
    "Proprietorship", "Partnership", "LLP", "Private Limited", "Public Limited",
    "One Person Company (OPC)", "Section 8 Company", "Other",
]

# Field spec: (profile_key, label, kind, options)
#   kind: text | select | yesno (stores "Yes"/"No") | bool (stores True/False)
# Keys match FIELD_LABELS / get_required_fields_for_profile in backend/conversation.py.
COMMON_FIELDS = [
    ("customer_name", "Your name", "text", None),
    ("business_name", "Business name (existing business / company)", "text", None),
    ("state", "State / UT", "select", INDIAN_STATES),
]

CATEGORY_FIELDS = {
    "compliance": [
        ("compliance_service", "Which compliance service do you need?", "select",
         ["GST registration / returns", "Income tax return", "TDS", "Bookkeeping",
          "Audit", "Labour law compliance", "ROC / annual filing", "Other"]),
        ("registration_or_existing", "New registration or existing compliance?", "select",
         ["New registration", "Existing compliance"]),
        ("business_type", "Business type", "select", ENTITY_OPTIONS),
        ("is_registered", "Is the business already registered?", "yesno", YES_NO),
        ("gst_available", "Do you have a GST registration?", "yesno", YES_NO),
        ("financial_year_or_period", "Financial year / period, e.g. FY 2025-26 (existing compliance)",
         "text", None),
        ("previous_returns_filed", "Were previous returns filed on time? (existing compliance)",
         "select", ["Yes", "No", "Not applicable"]),
        ("pending_notices_or_issues", "Any pending notices or issues? (write 'None' if none)",
         "text", None),
    ],
    "mca": [
        ("new_or_existing", "Starting a new business or managing an existing company?", "select",
         ["Starting a new business", "Managing an existing company"]),
        ("entity_type", "Entity type", "select",
         ["Private Limited", "LLP", "One Person Company (OPC)", "Section 8 Company",
          "Public Limited"]),
        ("proposed_company_name", "Proposed company / LLP name (new company)", "text", None),
        ("directors_or_partners_count", "Number of directors / partners", "select",
         ["1", "2", "3", "4", "5", "6 or more"]),
        ("nature_of_business", "Main business activity (new company)", "text", None),
        ("din_available", "Do the directors / partners already hold a DIN?", "yesno", YES_NO),
        ("dsc_available", "Do the directors / partners already hold a DSC?", "yesno", YES_NO),
        ("identity_address_docs_available",
         "Are identity, address & registered-office proofs ready?", "yesno", YES_NO),
    ],
    "udyam": [
        ("organization_type", "Organisation type", "select",
         ["Proprietorship", "Partnership", "LLP", "Private Limited", "Public Limited", "HUF",
          "Co-operative Society", "Other"]),
        ("ownership_structure", "Ownership", "select",
         ["Individual owner", "Multiple partners / directors"]),
        ("business_activity", "Business activity", "select",
         ["Manufacturing", "Services", "Both"]),
        ("aadhaar_available", "Is Aadhaar available? (Yes/No only, never type the number)",
         "bool", None),
        ("pan_available", "Is PAN available? (Yes/No only, never type the number)", "bool", None),
        ("gst_available", "Do you have a GST registration?", "yesno", YES_NO),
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


# ----------------------------------------------------------------- state helpers
@st.cache_resource
def get_agent() -> ComplianceAgent:
    """Build the agent (and Gemini client) once, not on every Streamlit rerun."""
    return ComplianceAgent(config=get_config())


def _init_session_state() -> None:
    st.session_state.setdefault("messages", [{"role": "assistant", "content": INITIAL_GREETING}])
    st.session_state.setdefault("profile", create_empty_profile())
    st.session_state.setdefault("report", None)
    st.session_state.setdefault("last_error", None)
    st.session_state.setdefault("form_version", 0)


def _reset_conversation() -> None:
    """Safe to use as a button callback."""
    st.session_state.messages = [{"role": "assistant", "content": INITIAL_GREETING}]
    st.session_state.profile = create_empty_profile()
    st.session_state.report = None
    st.session_state.last_error = None
    st.session_state.form_version = st.session_state.get("form_version", 0) + 1
    for key in list(st.session_state.keys()):
        if key.startswith(("form_", "doc_")) or key == "category_radio":
            del st.session_state[key]


def _start_category(name: str) -> None:
    _reset_conversation()
    st.session_state.profile = apply_profile_updates(
        st.session_state.profile, {"service_category": name}
    )
    st.session_state["category_radio"] = name


def _on_category_change() -> None:
    category = st.session_state.get("category_radio")
    if not category:
        return
    profile = dict(st.session_state.profile)
    if profile.get("service_category") != category:
        profile["service_type"] = None  # a service from another category must not carry over
    st.session_state.profile = apply_profile_updates(profile, {"service_category": category})


# ------------------------------------------------------------------- form widgets
def _render_field(profile: dict, key: str, label: str, kind: str, options, scope: str):
    """Render one widget pre-filled from the profile. Returns the value to save, or None."""
    wkey = f"form_{st.session_state.form_version}_{scope}_{key}"
    current = profile.get(key)
    has_current = current not in (None, "")

    if kind == "text":
        return st.text_input(label, value=str(current) if has_current else "", key=wkey)

    if kind in ("yesno", "bool"):
        if isinstance(current, bool):
            idx = 0 if current else 1
        elif has_current and str(current).strip().title() in YES_NO:
            idx = YES_NO.index(str(current).strip().title())
        else:
            idx = None
        choice = st.radio(label, YES_NO, index=idx, horizontal=True, key=wkey)
        if choice is None:
            return None
        return (choice == "Yes") if kind == "bool" else choice

    opts = list(options)
    if has_current and str(current) not in opts:
        opts.append(str(current))  # keep values the AI extracted from chat
    idx = opts.index(str(current)) if has_current else None
    return st.selectbox(label, opts, index=idx, placeholder="Select...", key=wkey)


def _render_guided_intake() -> None:
    profile = st.session_state.profile
    categories = list(SERVICE_CATEGORIES.keys())

    # Keep the radio in sync when the category was set elsewhere (sidebar button, AI chat)
    profile_cat = profile.get("service_category")
    if profile_cat in categories and st.session_state.get("category_radio") != profile_cat:
        st.session_state["category_radio"] = profile_cat

    st.markdown("#### Step 1 · What do you need help with?")
    st.radio(
        "Service category", categories, index=None, horizontal=True,
        key="category_radio", on_change=_on_category_change, label_visibility="collapsed",
    )

    category = st.session_state.get("category_radio")
    if not category:
        st.info("Choose a service above to see the questions. This step needs no AI call.")
        return

    profile = st.session_state.profile  # re-read: the callback may have updated it
    scope = _category_key(category)
    examples = SERVICE_CATEGORIES[category]["examples"]
    st.caption(SERVICE_CATEGORIES[category]["description"])

    missing = compute_missing_information(profile)
    if missing:
        st.caption("Still needed: " + ", ".join(format_missing_labels(missing)))
    else:
        st.caption("All key details are filled in.")

    with st.form(f"intake_form_{scope}"):
        values: dict = {}

        st.markdown("#### Step 2 · Which service exactly?")
        values["service_type"] = _render_field(
            profile, "service_type", "Specific service", "select", examples, scope
        )

        st.markdown("#### Step 3 · About you")
        cols = st.columns(3)
        for col, (key, label, kind, options) in zip(cols, COMMON_FIELDS):
            with col:
                values[key] = _render_field(profile, key, label, kind, options, "common")

        st.markdown("#### Step 4 · Details for this service")
        left, right = st.columns(2)
        for i, (key, label, kind, options) in enumerate(CATEGORY_FIELDS[scope]):
            with (left if i % 2 == 0 else right):
                values[key] = _render_field(profile, key, label, kind, options, scope)

        values["requirement_summary"] = _render_field(
            profile, "requirement_summary", "Anything else we should know? (optional)",
            "text", None, "common",
        )

        submitted = st.form_submit_button("Save details", type="primary")

    if submitted:
        updates = {k: v for k, v in values.items() if v not in (None, "")}
        updates["service_category"] = category
        st.session_state.profile = apply_profile_updates(st.session_state.profile, updates)
        st.session_state.flash = "Details saved. You can generate your report or ask the AI a question."
        st.rerun()


# -------------------------------------------------------------------- Q&A tab
def _handle_question(agent: ComplianceAgent, raw_question: str, chat_box, *,
                     autofill: bool, use_cache: bool) -> None:
    clean, warnings, flags = agent.sanitize_question(raw_question)
    if not clean:
        return

    history = list(st.session_state.messages)[-MAX_HISTORY:]
    st.session_state.messages.append({"role": "user", "content": clean})  # sanitized text only
    privacy_block = "\n".join(f"> **Privacy Note:** {w}" for w in warnings)
    result = None

    with chat_box:
        with st.chat_message("user"):
            st.markdown(clean)

        with st.chat_message("assistant"):
            if autofill:
                # handle_turn sanitizes the text itself and adds the privacy note to its reply
                with st.spinner("Thinking..."):
                    result = agent.handle_turn(
                        user_message=raw_question,
                        chat_history=history,
                        current_profile=st.session_state.profile,
                    )
                answer = result.assistant_message
                st.session_state.profile = result.updated_profile
                st.session_state.last_error = result.error_message
                st.session_state.form_version += 1  # refresh form defaults with AI-extracted values
                st.markdown(answer)
            else:
                if flags:
                    st.session_state.profile = apply_profile_updates(
                        st.session_state.profile, flags
                    )
                if privacy_block:
                    st.markdown(privacy_block)
                answer = st.write_stream(
                    agent.stream_answer(
                        clean, history, st.session_state.profile, use_cache=use_cache
                    )
                )
                if privacy_block:
                    answer = f"{privacy_block}\n\n{answer}"

    st.session_state.messages.append({"role": "assistant", "content": answer})

    if autofill and result is not None:
        if result.user_requested_report:
            with st.spinner("Building your report..."):
                st.session_state.report = agent.build_report(st.session_state.profile)
        st.rerun()  # refresh sidebar progress and form defaults


def _render_chat(agent: ComplianceAgent) -> None:
    autofill = st.toggle(
        "Fill in my details from this chat (a bit slower)",
        value=False,
        help="Off: fast streaming answers to your questions. "
             "On: the AI also extracts details from your messages and asks follow-ups.",
    )

    chat_box = st.container()
    with chat_box:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    st.caption("Quick questions:")
    cols = st.columns(len(SUGGESTED_QUESTIONS))
    clicked = None
    for col, q in zip(cols, SUGGESTED_QUESTIONS):
        if col.button(q, key=f"sq_{q}", use_container_width=True):
            clicked = q

    typed = st.chat_input("Ask anything about MCA, Udyam or business registration...")

    if clicked:
        _handle_question(agent, clicked, chat_box, autofill=False, use_cache=True)
    elif typed and typed.strip():
        _handle_question(agent, typed, chat_box, autofill=autofill, use_cache=False)


# -------------------------------------------------------------------- sidebar
def _render_sidebar(agent: ComplianceAgent) -> None:
    with st.sidebar:
        st.header("Supported Services")
        for idx, (name, details) in enumerate(SERVICE_CATEGORIES.items(), start=1):
            with st.expander(f"{idx}. {name}", expanded=(idx == 1)):
                st.caption(details["description"])
                st.markdown("\n".join(f"- {ex}" for ex in details["examples"]))
                st.button(
                    f"Start {name}", key=f"quick_start_{name}", use_container_width=True,
                    on_click=_start_category, args=(name,),
                )

        st.divider()
        st.subheader("Intake Progress")
        profile = st.session_state.profile
        st.write(f"**Category:** {profile.get('service_category') or 'Not selected yet'}")
        if profile.get("service_type"):
            st.write(f"**Service:** {profile['service_type']}")

        required = get_required_fields_for_profile(profile)
        missing = compute_missing_information(profile)
        completed = max(0, len(required) - len(missing))
        total = max(1, len(required))
        st.progress(completed / total)
        st.caption(f"{completed} of {total} key details collected")

        with st.expander("Collected Data (JSON)", expanded=False):
            st.json(get_collected_summary(profile))

        st.divider()
        cfg = agent.config
        if cfg.is_api_key_configured:
            st.success(f"Gemini connected (`{cfg.gemini_model}`)")
        else:
            st.warning("Add `GEMINI_API_KEY` to `.env` or Streamlit Secrets to enable live AI replies.")


# --------------------------------------------------------------------- report
def _render_report_section(report: dict) -> None:
    st.divider()
    st.subheader("Structured Compliance & Registration Report")

    ci = report["customer_information"]
    ss = report["selected_service"]
    ea = report["eligibility_assessment"]
    rp = report["registration_process"]
    ec = report["estimated_charges"]
    fs = report["final_status"]

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 1. Customer Information")
        st.markdown(
            f"- **Customer Name:** {ci['customer_name']}\n"
            f"- **Business Name:** {ci['business_name']}\n"
            f"- **Business / Entity Type:** {ci['business_type']}\n"
            f"- **Business Location:** {ci['business_location']}"
        )
    with col2:
        st.markdown("#### 2. Selected Service")
        st.markdown(
            f"- **Main Category:** {ss['category']}\n"
            f"- **Specific Service:** {ss['specific_service']}\n"
            f"- **Requirements:** {ss['requirements']}"
        )

    st.markdown("#### 3. Eligibility Assessment")
    st.info(ea["summary"])
    with st.expander("Eligibility Conditions & Verification Notes", expanded=True):
        st.markdown("**Relevant Conditions & Guidance:**")
        for cond in ea["conditions"]:
            st.markdown(f"- {cond}")
        st.markdown("**Information Requiring Verification:**")
        for item in ea["missing_for_verification"]:
            st.markdown(f"- {item}")

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("#### 4. Required Documents Checklist")
        docs = report["required_documents"]
        ticked = sum(bool(st.checkbox(doc, key=f"doc_{i}")) for i, doc in enumerate(docs))
        st.progress(ticked / max(1, len(docs)))
        st.caption(f"{ticked} of {len(docs)} documents ready")
    with col4:
        st.markdown("#### 5. Registration / Compliance Process")
        for idx, step in enumerate(rp["steps"], start=1):
            st.markdown(f"{idx}. {step}")
        if rp["official_sources"]:
            st.markdown("**Official Portals:**")
            for name, url in rp["official_sources"]:
                st.markdown(f"- [{name}]({url})")

    st.markdown("#### 6. Estimated Charges")
    st.markdown(
        f"- **Government Fees:** {ec['government_fees']}\n"
        f"- **Professional Service Charges:** {ec['professional_charges']}\n"
        f"- **Additional Costs:** {ec['additional_costs']}"
    )

    st.markdown("#### 7. Final Status")
    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Information Collected:**")
        for item in fs["information_collected"]:
            st.markdown(f"- {item}")
        st.markdown("**Information Pending:**")
        for item in fs["information_pending"]:
            st.markdown(f"- {item}")
    with s2:
        st.markdown("**Recommended Next Steps:**")
        for item in fs["recommended_next_steps"]:
            st.markdown(f"- {item}")

    st.caption(f"Disclaimer: {fs['disclaimer']}")

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Report (PDF)", data=generate_report_pdf(report),
            file_name="business_compliance_report.pdf", mime="application/pdf",
            use_container_width=True, type="primary",
        )
    with d2:
        st.download_button(
            "Download Report (Text)", data=format_report_text(report).encode("utf-8"),
            file_name="business_compliance_report.txt", mime="text/plain",
            use_container_width=True,
        )


# ----------------------------------------------------------------------- main
def main() -> None:
    _init_session_state()
    agent = get_agent()
    config = agent.config

    _render_sidebar(agent)

    st.title("Business Compliance Assistant")
    st.caption("Pick your service, tick off your documents, and ask the AI anything.")

    flash = st.session_state.pop("flash", None)
    if flash:
        st.success(flash)
    if not config.is_api_key_configured:
        st.warning("**Setup Required:** `GEMINI_API_KEY` is not set. Add it to `.env` or Streamlit Secrets.")
    if st.session_state.last_error:
        st.error(f"Notice: {st.session_state.last_error}")

    b1, b2, b3 = st.columns([1.2, 1.4, 2.4])
    with b1:
        st.button("Clear Conversation", use_container_width=True, on_click=_reset_conversation)
    with b2:
        if st.button("Generate Final Report", type="primary", use_container_width=True):
            profile = st.session_state.profile
            if not profile.get("service_category"):
                st.warning("Please choose a service first (Guided Intake tab).")
            else:
                missing = compute_missing_information(profile)
                if missing:
                    st.info(
                        "Some details are still pending ("
                        + ", ".join(format_missing_labels(missing))
                        + "). They will be marked as pending in the report."
                    )
                for key in [k for k in st.session_state if k.startswith("doc_")]:
                    del st.session_state[key]  # fresh checklist for the new report
                with st.spinner("Building your report..."):
                    st.session_state.report = agent.build_report(profile)
    with b3:
        if is_sufficient_for_report(st.session_state.profile):
            st.success("All key details collected. Ready to generate your final report!")

    tab_intake, tab_chat = st.tabs(["✅ Guided Intake", "💬 Ask the AI"])
    with tab_intake:
        _render_guided_intake()
    with tab_chat:
        _render_chat(agent)

    if st.session_state.report:
        _render_report_section(st.session_state.report)


if __name__ == "__main__":
    main()