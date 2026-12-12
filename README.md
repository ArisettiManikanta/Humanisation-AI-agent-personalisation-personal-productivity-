# ⚡ Humanisation AI — Elite Autonomous Multi-Tool AI Agent

An end-to-end **Autonomous AI Agent** operating inside a unified workspace. Rather than acting as a passive chatbot, it decomposes a Primary Objective, dynamically plans and chains real digital tools (**Headless Chrome Browser, REST APIs, Live Web Search, Python Sandbox, Persistent Task/Calendar Engine, File Deliverables, Multimodal Vision**), self-corrects on errors, audits its own outputs, and gates sensitive actions for human approval.

---

## 🧠 Core Operating Principles

1. **Goal-Oriented Planning & Decomposition:** Breaks the Primary Objective into prioritized sub-tasks before acting.
2. **Multi-Step Reasoning & Dynamic Pivoting:** Runs a native Gemini tool-calling ReAct loop (`AutonomousAgentEngine`) and pivots independently if a website blocks automation.
3. **Seamless Tool & API Execution:**
   - `browser_open_url`: Live **Playwright Headless Chrome / Edge** (with `httpx + BeautifulSoup4` fallback) that renders pages, extracts prices/links/text, and captures live PNG screenshots.
   - `http_api_request`: Calls live REST/JSON APIs (`httpx`).
   - `web_search`: Live web discovery via **Tavily Search**.
   - `python_compute`: Sandboxed Python calculations, data parsing, and budget optimization.
   - `manage_tasks` & `build_daily_schedule`: Persistent task board + conflict-free `.ics` calendar export.
   - `save_deliverable_file`: Writes reports, tables, and briefs into `outputs/`.
4. **Autonomous Self-Correction & Resilience:** Automatically diagnoses failed tool calls/timeouts and retries or switches strategies.
5. **Context & Memory Management:** Tracks verified URLs, errors recovered, artifacts created, and workspace state (`agent_workspace_state.json`).
6. **Self-Evaluation & Verification:** Audits final outputs against the original objective and fixes gaps before concluding.
7. **Guardrails & Human-in-the-Loop Safety:** `request_human_approval` pauses payments/checkouts, external communications, deletions, and auth steps for 1-click user approval.

---

## 🚀 Setup & Run

1. Add API keys to `.env`:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   TAVILY_API_KEY=your_tavily_api_key
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the app:
   ```bash
   python -m streamlit run app.py
   ```
   Open [http://localhost:8501](http://localhost:8501).
