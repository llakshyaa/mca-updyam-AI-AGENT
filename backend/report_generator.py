"""Structured compliance report generation and Text/PDF export."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fpdf import FPDF
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from backend.conversation import (
    FIELD_LABELS,
    compute_missing_information,
    format_missing_labels,
)
from config import AppConfig, SERVICE_CATEGORIES
from prompts import REPORT_SYNTHESIS_PROMPT


class AdvisorySupplementSchema(BaseModel):
    """Optional Gemini-synthesized nuance grounded strictly in collected profile."""

    eligibility_notes: List[str] = Field(default_factory=list)
    recommended_next_steps: List[str] = Field(default_factory=list)


def _fmt_bool_or_val(value: Any, default: str = "Not provided") -> str:
    """Format boolean or scalar profile values cleanly."""
    if value is None:
        return default
    if isinstance(value, bool):
        return "Yes" if value else "No"
    text = str(value).strip()
    return text if text else default


def _parse_amount_in_crores(raw_value: Any) -> Optional[float]:
    """
    Parse an Indian currency string (e.g., '15 lakh', '2.5 crore', '5000000') into Crores.

    Returns None if the value cannot be reliably parsed.
    """
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, (int, float)):
        # Treat plain large numbers >= 1000 as INR rupees
        return float(raw_value) / 1e7

    text = str(raw_value).lower().replace(",", "").replace("₹", "").replace("rs.", "").replace("rs", "").replace("inr", "").strip()
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if not match:
        return None
    num = float(match.group(1))

    if "cr" in text or "crore" in text:
        return num
    if "lac" in text or "lakh" in text or re.search(r"\b\d+(?:\.\d+)?\s*l\b", text):
        return num / 100.0
    if "k" in text or "thousand" in text:
        return (num * 1000.0) / 1e7
    # Fallback: plain rupees
    if num >= 1000:
        return num / 1e7
    return None


def _assess_udyam_eligibility(profile: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Evaluate general Udyam MSME tier based on April 1, 2025 composite criteria."""
    inv_cr = _parse_amount_in_crores(profile.get("investment"))
    turn_cr = _parse_amount_in_crores(profile.get("turnover"))

    conditions = [
        "Effective April 1, 2025 (Notification S.O. 1364(E)), unified composite limits apply to both Manufacturing and Services:",
        "Micro Enterprise: Investment <= Rs. 2.5 Crore AND Annual Turnover <= Rs. 10 Crore.",
        "Small Enterprise: Investment <= Rs. 25 Crore AND Annual Turnover <= Rs. 100 Crore.",
        "Medium Enterprise: Investment <= Rs. 125 Crore AND Annual Turnover <= Rs. 500 Crore.",
        "Export turnover is excluded from turnover calculations; PAN and Aadhaar authentication are mandatory on udyamregistration.gov.in.",
    ]

    if profile.get("aadhaar_available") is False:
        return (
            "Potentially ineligible until Aadhaar is available — Aadhaar authentication of the proprietor/authorized signatory is required on the Udyam portal.",
            conditions,
        )

    if inv_cr is not None and turn_cr is not None:
        if inv_cr <= 2.5 and turn_cr <= 10.0:
            tier = "Micro Enterprise"
        elif inv_cr <= 25.0 and turn_cr <= 100.0:
            tier = "Small Enterprise"
        elif inv_cr <= 125.0 and turn_cr <= 500.0:
            tier = "Medium Enterprise"
        else:
            return (
                "General guidance: Stated figures appear above the Medium Enterprise limits (Investment > Rs. 125 Cr or Turnover > Rs. 500 Cr). Final eligibility requires official PAN/ITR/GST verification (noting exports are excluded).",
                conditions,
            )
        return (
            f"Appears eligible as a {tier} (general guidance based on stated figures; final classification is verified automatically via Income Tax PAN and GSTN integration on the official Udyam portal).",
            conditions,
        )

    return (
        "General guidance: May be eligible for Udyam MSME registration subject to Aadhaar, PAN, and composite investment/turnover verification on the official portal.",
        conditions,
    )


def _assess_business_compliance_eligibility(profile: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Build general eligibility assessment for Business Compliance services."""
    specific = str(profile.get("compliance_service") or profile.get("service_type") or "").lower()
    if "gst" in specific:
        conditions = [
            "Standard GST turnover threshold (Section 22, CGST Act): Rs. 40 Lakh for exclusive supply of goods in most states (Rs. 20 Lakh in notified special states), and Rs. 20 Lakh for services (Rs. 10 Lakh in notified special category states).",
            "Mandatory GST registration (Section 24) applies regardless of turnover for inter-state taxable goods suppliers, e-commerce sellers required to collect TCS, and RCM taxpayers.",
            "Voluntary GST registration is also permitted below the threshold.",
        ]
        status = (
            "General guidance: Eligibility and requirement depend on state-specific turnover thresholds, nature of supply (goods/services/inter-state), or voluntary registration preference. Confirm exact turnover and supply type with official GST rules."
        )
        return status, conditions

    conditions = [
        "Applicability depends on entity structure, annual turnover/income thresholds, and statutory registrations held (PAN, TAN, GSTIN, PF/ESI).",
        "Previous filing status and any open statutory notices should be verified on the Income Tax e-Filing / GST portal before filing.",
    ]
    return (
        "General guidance: Applicable based on stated business structure and compliance needs; exact statutory applicability must be confirmed from PAN/GST/financial records.",
        conditions,
    )


def _assess_mca_eligibility(profile: Dict[str, Any]) -> Tuple[str, List[str]]:
    """Build general eligibility assessment for MCA Services."""
    entity = str(profile.get("entity_type") or "").lower()
    conditions = [
        "Private Limited Company: Minimum 2 directors and 2 shareholders (at least 1 resident director in India).",
        "One Person Company (OPC): 1 director and 1 shareholder (natural person who is an Indian citizen and resident), plus 1 nominee.",
        "Limited Liability Partnership (LLP): Minimum 2 designated partners (at least 1 resident in India).",
        "Valid DSC, DIN/DPIN (allotted via SPICe+/FiLLiP if not held), unique name availability on MCA V3, and registered office proof are required.",
    ]
    if "llp" in entity:
        status = "General guidance: Appears aligned with LLP formation/compliance requirements subject to at least 2 designated partners (1 Indian resident), valid DSC, and name approval on mca.gov.in."
    elif "one person" in entity or "opc" in entity:
        status = "General guidance: Appears aligned with OPC requirements subject to single-member residency/citizenship criteria, nominee consent, and MCA name approval."
    else:
        status = "General guidance: Subject to statutory director/partner minimums, Indian residency condition for at least one director/partner, and MCA name/document verification."
    return status, conditions


def _get_document_checklist(profile: Dict[str, Any]) -> List[str]:
    """Return a service-specific required document checklist."""
    category = profile.get("service_category")
    specific = str(profile.get("service_type") or profile.get("compliance_service") or "").lower()

    if category == "Udyam Registration":
        docs = [
            "Aadhaar card of the proprietor / managing partner / authorized signatory (enter only on official udyamregistration.gov.in portal)",
            "PAN card of the individual or business entity",
            "Business bank account details (Account number and IFSC)",
            "GSTIN details (if GST-registered or applicable)",
            "NIC 2-digit/5-digit business activity classification details",
            "Previous financial year ITR / investment & turnover figures (synced via PAN/GSTN where available)",
        ]
        if any(kw in specific for kw in ("update", "existing", "verification")):
            docs.insert(0, "Existing Udyam Registration Number (URN) and registered mobile/email for OTP verification")
        return docs

    if category == "MCA Services":
        if any(kw in specific for kw in ("roc", "annual", "director", "closure", "strike")):
            return [
                "Certificate of Incorporation, MoA & AoA (or LLP Agreement)",
                "Active DSC of authorized director / designated partner",
                "DIN / DPIN details of all directors / partners",
                "Audited financial statements, board/AGM resolutions, or statement of accounts (for closure)",
                "Bank closure / nil-liability affidavits & indemnity bond (if applying for company closure)",
            ]
        return [
            "PAN card and identity proof (Voter ID / Passport / Driving License) of all proposed directors/partners",
            "Latest address proof of directors/partners (bank statement or utility bill within 2 months)",
            "Passport-size photographs of all directors/partners",
            "Registered office proof: utility bill (electricity/water/gas within 2 months) + rent agreement & owner NOC (or sale deed if owned)",
            "Digital Signature Certificate (DSC) for subscribers and directors/partners",
            "Proposed company names (up to 2 options) and main business objectives",
        ]

    # Business Compliance
    if "gst" in specific:
        return [
            "PAN card of the business / proprietor",
            "Aadhaar card of proprietor / authorized signatory",
            "Constitution proof (Partnership Deed / Incorporation Certificate / LLP Agreement, if applicable)",
            "Principal place of business proof (electricity bill/tax receipt + rent agreement & NOC if rented)",
            "Bank account proof (cancelled cheque or first page of passbook/statement)",
            "Authorized signatory photograph and authorization letter / board resolution",
        ]
    if any(kw in specific for kw in ("income tax", "itr", "tds")):
        return [
            "PAN and registered e-Filing portal credentials (never share passwords in chat)",
            "Bank statements for the relevant financial year",
            "Sales & purchase invoices, expense ledgers, and profit & loss / balance sheet",
            "Form 26AS, AIS, and TIS statements from incometax.gov.in",
            "TDS certificates (Form 16 / 16A) and tax challans (if applicable)",
        ]
    return [
        "Business registration certificate (Proprietorship/Partnership/MCA/GST as applicable)",
        "PAN and GSTIN details (enter only on authorized portals)",
        "Financial records, invoices, and bank statements for the relevant period",
        "Copies of previously filed returns and any government notices received",
    ]


def _get_process_steps(profile: Dict[str, Any]) -> Tuple[List[str], List[Tuple[str, str]]]:
    """Return simple step-by-step next steps and official source links."""
    category = profile.get("service_category")
    specific = str(profile.get("service_type") or profile.get("compliance_service") or "").lower()
    sources = list(SERVICE_CATEGORIES.get(category or "", {}).get("official_sources", []))

    if category == "Udyam Registration":
        steps = [
            "Visit the official Government of India portal at https://udyamregistration.gov.in (avoid third-party fee-charging sites).",
            "Select 'For New Entrepreneurs who are not Registered yet as MSME' (or 'Update/Print Certificate' for existing Udyam holders).",
            "Enter Aadhaar number and name on the official portal and validate via Aadhaar OTP.",
            "Enter PAN details for automatic validation and fill in organization type, business name, location, bank details, and NIC activity codes.",
            "Review investment and turnover figures (auto-populated from Income Tax/GSTN where available), submit with final OTP, and download your Udyam Certificate.",
        ]
        return steps, sources

    if category == "MCA Services":
        if "llp" in specific:
            steps = [
                "Obtain Digital Signature Certificates (DSC) for all designated partners.",
                "Reserve the LLP name on the MCA V3 portal (https://www.mca.gov.in) using RUN-LLP or directly within Form FiLLiP.",
                "Prepare and file Form FiLLiP along with partner KYC and registered office address proof.",
                "Upon Certificate of Incorporation issuance, execute and file the LLP Agreement in Form 3 within 30 days.",
            ]
        elif any(kw in specific for kw in ("roc", "annual", "director", "closure", "strike")):
            steps = [
                "Verify company/LLP master data and pending filing status on https://www.mca.gov.in.",
                "Ensure all directors' DSCs are active and DIR-3 KYC is up to date.",
                "Prepare required financial statements, resolutions, and statutory e-forms (e.g., AOC-4, MGT-7/7A, Form 8/11, or STK-2 for closure).",
                "Have a practicing CA/CS/CMA certify where required and submit on MCA V3 with statutory fee payment.",
            ]
        else:
            steps = [
                "Obtain Class-3 Digital Signature Certificates (DSC) for proposed directors and subscribers.",
                "Reserve company name via SPICe+ Part A on the MCA V3 portal (https://www.mca.gov.in).",
                "Complete SPICe+ Part B along with linked forms (e-MoA INC-33, e-AoA INC-34, AGILE-PRO-S for GST/EPFO/ESIC/bank, and DIN/PAN/TAN).",
                "Submit forms with professional certification (CA/CS/CMA/Advocate) and pay applicable stamp duty & statutory fees to receive the Certificate of Incorporation.",
            ]
        return steps, sources

    # Business Compliance
    if "gst" in specific:
        steps = [
            "Confirm whether GST registration is mandatory (turnover/inter-state/e-commerce) or voluntary.",
            "Visit https://www.gst.gov.in -> Services -> Registration -> New Registration (Part A) using PAN, mobile, and email OTP.",
            "Receive TRN and complete Part B with business details, bank proof, promoter details, and principal place of business documents.",
            "Complete Aadhaar authentication (or physical verification if selected) and track ARN for GSTIN issuance.",
        ]
    else:
        steps = [
            "Reconcile books of account, invoices, bank statements, and AIS/26AS/GSTR data for the target period.",
            "Verify filing due dates and check for any pending notices on https://www.incometax.gov.in or https://www.gst.gov.in.",
            "Prepare and validate the required tax/compliance returns or audit schedules with a qualified professional if needed.",
            "Submit returns on the official portal, complete e-verification, and retain acknowledgements.",
        ]
    return steps, sources


def _get_estimated_charges(profile: Dict[str, Any], app_config: Optional[AppConfig] = None) -> Dict[str, str]:
    """Return strictly verified fee notes without ever inventing charges."""
    category = profile.get("service_category")
    specific = str(profile.get("service_type") or profile.get("compliance_service") or "").lower()
    prof_note = (
        app_config.professional_fee_note
        if app_config and app_config.professional_fee_note
        else "Confirmation required (professional/consultant charges are not configured and vary by scope)."
    )

    if category == "Udyam Registration":
        return {
            "government_fees": "Rs. 0 (Free of cost on the official Government of India portal udyamregistration.gov.in).",
            "professional_charges": prof_note,
            "additional_costs": "None for standard portal registration; optional CA/CS advisory fees only if engaged independently.",
        }

    if category == "MCA Services":
        if "llp" in specific:
            gov_fee = (
                "RUN-LLP name reservation: Rs. 200; FiLLiP & Form 3 statutory fees depend on total partner contribution "
                "(e.g., FiLLiP Rs. 500 up to Rs. 1L contribution; Rs. 2,000 for >Rs. 1L to Rs. 5L; higher slabs apply). "
                "Exact challan requires confirmation via mca.gov.in Fee Calculator."
            )
        else:
            gov_fee = (
                "For SPICe+ incorporation with authorized capital up to Rs. 15 Lakh, MCA form filing fee is Rs. 0; "
                "however, State Stamp Duty (varies by state and capital), PAN/TAN fees, and optional SPICe+ Part A name reservation (Rs. 1,000) apply. "
                "Above Rs. 15 Lakh or for ROC/closure filings, exact fees require confirmation via the mca.gov.in Fee Calculator."
            )
        return {
            "government_fees": gov_fee,
            "professional_charges": prof_note,
            "additional_costs": "Digital Signature Certificate (DSC) procurement costs (if not already held) and applicable state stamp duty — confirmation required.",
        }

    if "gst" in specific:
        return {
            "government_fees": "Rs. 0 for new GST registration on the official portal (gst.gov.in). Late fees/interest apply only for delayed returns.",
            "professional_charges": prof_note,
            "additional_costs": "Confirmation required if DSC or physical document notarization/attestation is needed.",
        }

    return {
        "government_fees": "Confirmation required (depends on applicable statutory filing, tax liability, or late fees on official government portals).",
        "professional_charges": prof_note,
        "additional_costs": "Confirmation required depending on audit, DSC, or state-specific compliance requirements.",
    }


def _synthesize_with_gemini(
    profile: Dict[str, Any],
    base_report: Dict[str, Any],
    client: Optional[genai.Client],
    model: Optional[str],
) -> Optional[AdvisorySupplementSchema]:
    """Optionally enrich eligibility notes and next steps using Gemini without inventing facts."""
    if client is None or not model:
        return None

    prompt = (
        "Collected Customer Profile:\n"
        f"{profile}\n\n"
        "Base Assessment:\n"
        f"{base_report['eligibility_assessment']['summary']}\n\n"
        "Provide 2-3 short, factual bullet notes for `eligibility_notes` (highlighting verification needs) "
        "and 2-3 practical `recommended_next_steps` tailored to the user's missing items and service. "
        "Do NOT invent fees or claim registration is completed."
    )
    try:
        resp = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REPORT_SYNTHESIS_PROMPT,
                response_mime_type="application/json",
                response_schema=AdvisorySupplementSchema,
                temperature=0.2,
            ),
        )
        return AdvisorySupplementSchema.model_validate_json(resp.text)
    except Exception:
        return None


def generate_report(
    profile: Dict[str, Any],
    client: Optional[genai.Client] = None,
    model: Optional[str] = None,
    app_config: Optional[AppConfig] = None,
) -> Dict[str, Any]:
    """Generate the structured 7-section compliance & registration report."""
    missing_keys = compute_missing_information(profile)
    missing_labels = format_missing_labels(missing_keys)

    collected_items: List[str] = []
    for k, v in profile.items():
        if k == "missing_information" or v is None:
            continue
        if isinstance(v, str) and not v.strip():
            continue
        label = FIELD_LABELS.get(k, k.replace("_", " ").title())
        collected_items.append(f"{label}: {_fmt_bool_or_val(v)}")

    category = _fmt_bool_or_val(profile.get("service_category"), "Not yet identified")
    specific_service = _fmt_bool_or_val(
        profile.get("service_type") or profile.get("compliance_service"),
        "General consultation",
    )

    if category == "Udyam Registration":
        elig_summary, elig_conditions = _assess_udyam_eligibility(profile)
    elif category == "MCA Services":
        elig_summary, elig_conditions = _assess_mca_eligibility(profile)
    elif category == "Business Compliance":
        elig_summary, elig_conditions = _assess_business_compliance_eligibility(profile)
    else:
        elig_summary = "Service category not yet confirmed. Complete the intake chat to evaluate general eligibility."
        elig_conditions = ["Identify whether your need falls under Business Compliance, MCA Services, or Udyam Registration."]

    documents = _get_document_checklist(profile)
    process_steps, official_sources = _get_process_steps(profile)
    charges = _get_estimated_charges(profile, app_config=app_config)

    recommended_next_steps = [
        "Verify all pending information and keep the listed documents ready before starting portal submission.",
        "Submit applications and sensitive identifiers (Aadhaar, PAN, OTPs) only through official government portals.",
    ]
    if missing_labels:
        recommended_next_steps.insert(
            0,
            f"Provide remaining details ({', '.join(missing_labels)}) to refine this assessment.",
        )

    report: Dict[str, Any] = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "customer_information": {
            "customer_name": _fmt_bool_or_val(profile.get("customer_name")),
            "business_name": _fmt_bool_or_val(
                profile.get("business_name") or profile.get("proposed_company_name")
            ),
            "business_type": _fmt_bool_or_val(
                profile.get("business_type")
                or profile.get("organization_type")
                or profile.get("entity_type")
            ),
            "business_location": _fmt_bool_or_val(profile.get("state")),
        },
        "selected_service": {
            "category": category,
            "specific_service": specific_service,
            "requirements": _fmt_bool_or_val(
                profile.get("requirement_summary"),
                f"{category} - {specific_service}",
            ),
        },
        "eligibility_assessment": {
            "summary": elig_summary,
            "conditions": elig_conditions,
            "missing_for_verification": missing_labels
            if missing_labels
            else ["All intake questions answered; official portal/document verification still required."],
        },
        "required_documents": documents,
        "registration_process": {
            "steps": process_steps,
            "official_sources": official_sources,
        },
        "estimated_charges": charges,
        "final_status": {
            "information_collected": collected_items if collected_items else ["None collected yet"],
            "information_pending": missing_labels if missing_labels else ["None"],
            "documents_pending": documents,
            "recommended_next_steps": recommended_next_steps,
            "disclaimer": (
                "General guidance only — not formal legal, tax, or statutory advice. "
                "This assistant does not submit filings or complete registrations on your behalf."
            ),
        },
    }

    supplement = _synthesize_with_gemini(profile, report, client=client, model=model)
    if supplement:
        if supplement.eligibility_notes:
            report["eligibility_assessment"]["conditions"].extend(
                [note for note in supplement.eligibility_notes if note not in report["eligibility_assessment"]["conditions"]]
            )
        if supplement.recommended_next_steps:
            report["final_status"]["recommended_next_steps"] = supplement.recommended_next_steps

    return report


def format_report_text(report: Dict[str, Any]) -> str:
    """Format the structured report dictionary as clean Markdown / plain text."""
    ci = report["customer_information"]
    ss = report["selected_service"]
    ea = report["eligibility_assessment"]
    rp = report["registration_process"]
    ec = report["estimated_charges"]
    fs = report["final_status"]

    lines: List[str] = [
        "BUSINESS COMPLIANCE & REGISTRATION ADVISORY REPORT",
        f"Generated: {report['generated_at']}",
        "=" * 60,
        "",
        "1. CUSTOMER INFORMATION",
        f"- Customer Name: {ci['customer_name']}",
        f"- Business Name: {ci['business_name']}",
        f"- Business / Entity Type: {ci['business_type']}",
        f"- Business Location: {ci['business_location']}",
        "",
        "2. SELECTED SERVICE",
        f"- Main Service Category: {ss['category']}",
        f"- Specific Service Requested: {ss['specific_service']}",
        f"- User Requirements: {ss['requirements']}",
        "",
        "3. ELIGIBILITY ASSESSMENT",
        f"- Assessment: {ea['summary']}",
        "- Key Conditions & Guidance:",
        *[f"  * {c}" for c in ea["conditions"]],
        "- Information Requiring Verification:",
        *[f"  * {m}" for m in ea["missing_for_verification"]],
        "",
        "4. REQUIRED DOCUMENTS CHECKLIST",
        *[f"- [ ] {d}" for d in report["required_documents"]],
        "",
        "5. REGISTRATION / COMPLIANCE PROCESS",
        *[f"{idx}. {step}" for idx, step in enumerate(rp["steps"], start=1)],
    ]

    if rp["official_sources"]:
        lines.append("- Official Government Portals:")
        for name, url in rp["official_sources"]:
            lines.append(f"  * {name}: {url}")

    lines.extend(
        [
            "",
            "6. ESTIMATED CHARGES",
            f"- Government Fees: {ec['government_fees']}",
            f"- Professional Service Charges: {ec['professional_charges']}",
            f"- Additional Costs: {ec['additional_costs']}",
            "",
            "7. FINAL STATUS",
            "- Information Collected:",
            *[f"  * {item}" for item in fs["information_collected"]],
            "- Information Pending:",
            *[f"  * {item}" for item in fs["information_pending"]],
            "- Documents Pending:",
            *[f"  * {item}" for item in fs["documents_pending"]],
            "- Recommended Next Steps:",
            *[f"  * {item}" for item in fs["recommended_next_steps"]],
            "",
            f"Disclaimer: {fs['disclaimer']}",
        ]
    )
    return "\n".join(lines)


def _pdf_safe(text: str) -> str:
    """Normalize Unicode punctuation/currency for standard PDF core fonts."""
    replacements = {
        "₹": "Rs. ",
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "•": "-",
        "≤": "<=",
        "≥": ">=",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def generate_report_pdf(report: Dict[str, Any]) -> bytes:
    """Render the structured compliance report into a clean PDF byte stream."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title Banner
    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, _pdf_safe("Business Compliance & Registration Report"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(90, 90, 90)
    pdf.cell(0, 6, _pdf_safe(f"Generated: {report['generated_at']}"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    def add_section(title: str) -> None:
        pdf.ln(2)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_fill_color(240, 244, 248)
        pdf.cell(0, 7, _pdf_safe(title), fill=True, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 10)

    def add_line(label: str, value: str) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5.5, _pdf_safe(f"{label}: {value}"))

    def add_bullet(text: str, prefix: str = "- ") -> None:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5.5, _pdf_safe(f"{prefix}{text}"))

    ci = report["customer_information"]
    add_section("1. Customer Information")
    add_line("Customer Name", ci["customer_name"])
    add_line("Business Name", ci["business_name"])
    add_line("Business / Entity Type", ci["business_type"])
    add_line("Business Location", ci["business_location"])

    ss = report["selected_service"]
    add_section("2. Selected Service")
    add_line("Service Category", ss["category"])
    add_line("Specific Service", ss["specific_service"])
    add_line("Requirements", ss["requirements"])

    ea = report["eligibility_assessment"]
    add_section("3. Eligibility Assessment")
    add_line("Assessment", ea["summary"])
    for cond in ea["conditions"]:
        add_bullet(cond)
    add_line("Pending Verification", ", ".join(ea["missing_for_verification"]))

    add_section("4. Required Documents")
    for doc in report["required_documents"]:
        add_bullet(doc, prefix="[ ] ")

    rp = report["registration_process"]
    add_section("5. Registration / Compliance Process")
    for idx, step in enumerate(rp["steps"], start=1):
        add_bullet(step, prefix=f"{idx}. ")
    for name, url in rp["official_sources"]:
        add_bullet(f"{name}: {url}")

    ec = report["estimated_charges"]
    add_section("6. Estimated Charges")
    add_line("Government Fees", ec["government_fees"])
    add_line("Professional Charges", ec["professional_charges"])
    add_line("Additional Costs", ec["additional_costs"])

    fs = report["final_status"]
    add_section("7. Final Status")
    add_line("Information Collected", "; ".join(fs["information_collected"]))
    add_line("Information Pending", ", ".join(fs["information_pending"]))
    add_line("Recommended Next Steps", " | ".join(fs["recommended_next_steps"]))
    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(90, 90, 90)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(0, 4.5, _pdf_safe(f"Disclaimer: {fs['disclaimer']}"))

    return bytes(pdf.output())
