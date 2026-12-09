# AI Business Compliance & Registration Assistant

A modular, beginner-friendly virtual business registration and compliance consultant built with **Python**, **Streamlit**, and the **Google Gemini API (`google-genai`)**.

It interacts with users via chat, identifies the right service category (**Business Compliance**, **MCA Services**, or **Udyam Registration**), asks relevant questions one by one, maintains structured JSON state in `st.session_state`, protects sensitive identifiers (never requesting raw Aadhaar/PAN/OTPs), and generates a structured advisory report downloadable as **PDF** or **Text**.

---

## Project Structure

```text
.
├── app.py                     # Streamlit frontend interface
├── agent.py                   # Gemini integration & conversational agent logic
├── prompts.py                 # System prompts, greeting, and guidelines
├── config.py                  # Environment & service configuration
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template
├── .env                       # Local environment variables (gitignored)
├── .gitignore                 # Ignored files and secrets
├── backend/
│   ├── __init__.py
│   ├── conversation.py        # Session profile state, missing fields & privacy guard
│   ├── service_classifier.py  # Service category & specific service classification
│   └── report_generator.py    # 7-section structured report + PDF/Text export
├── tests/
│   └── test_app.py            # Automated unit tests
└── README.md
```

---

## Supported Services

1. **Business Compliance**
   - GST registration and returns
   - Income tax and TDS filing
   - Annual compliance
   - Accounting and bookkeeping
   - Audit-related assistance
   - Labour law compliance
2. **MCA Services**
   - Private Limited Company registration
   - LLP registration
   - One Person Company (OPC) registration
   - DIN and DSC assistance
   - Company name approval
   - Annual ROC filing
   - Director-related compliance
   - Company closure
3. **Udyam Registration**
   - New MSME registration
   - Existing Udyam certificate assistance
   - Udyam registration updates
   - Udyam certificate verification
   - MSME eligibility guidance

---

## Local Setup & Execution

### 1. Prerequisites
- Python 3.10 or newer
- A Google Gemini API key from [Google AI Studio](https://aistudio.google.com/)

### 2. Create & Activate a Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` (or edit the existing `.env` file) and insert your real Gemini API key:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```
*(You can change `GEMINI_MODEL` to any supported Gemini model available to your API key.)*

### 5. Run the Application Locally
```bash
streamlit run app.py
```
Open the local URL displayed in your terminal (typically `http://localhost:8501`).

---

## Deploying to Streamlit Cloud

1. Push this repository to **GitHub** (verify `.env` is excluded by `.gitignore` and never commit your API key).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py`.
4. Open **Advanced settings -> Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   ```
5. Click **Deploy**.

---

## Deploying to Render (Alternative)

1. Create a new **Web Service** on [Render](https://render.com/) connected to your GitHub repo.
2. **Build Command:** `pip install -r requirements.txt`
3. **Start Command:** `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
4. Add `GEMINI_API_KEY` and `GEMINI_MODEL` under **Environment Variables**.

---

## Running Tests

```bash
pytest -v
```

---

## Important Disclaimers & Privacy Notice

- This application provides **general informational guidance** only and does not constitute formal legal, tax, or statutory advice.
- It **never** submits filings or completes registrations automatically on government portals.
- **Do not enter raw Aadhaar numbers, PAN numbers, OTPs, or passwords in the chat.** Always enter sensitive identifiers directly on official government portals (`udyamregistration.gov.in`, `mca.gov.in`, `gst.gov.in`, `incometax.gov.in`).
