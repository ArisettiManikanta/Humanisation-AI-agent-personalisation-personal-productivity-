# 🤖 Humanisation AI — Autonomous Everyday Life, Productivity & Accessibility Agent

An intelligent, goal-driven **Autonomous AI Agent** built around the closed-loop **`Understand → Plan → Act → Adapt`** architecture. Rather than acting as a passive Q&A chatbot, the agent plans multi-step workflows, invokes real digital tools, persists tasks and schedules, adapts to constraints or accessibility needs, and delivers ready-to-use outcomes.

---

## 🔄 Core Autonomous Loop: `Understand → Plan → Act → Adapt`

```
┌──────────────┐     ┌──────────────┐     ┌──────────────────┐     ┌──────────────┐
│ 1. UNDERSTAND│ ──▶ │   2. PLAN    │ ──▶ │     3. ACT       │ ──▶ │   4. ADAPT   │
│ Goal, Context│     │ Tool Sequence│     │ Execute Real     │     │ Self-Audit & │
│ & Vision Scan│     │ & Rationale  │     │ Digital Tools    │     │ Re-Balance   │
└──────────────┘     └──────────────┘     └──────────────────┘     └──────────────┘
```

1. **Understand:** Parses the user's natural-language goal (and optional uploaded photo via Gemini Vision), detects active domains, urgency, working hours, peak energy windows, and accessibility needs.
2. **Plan:** Decomposes the objective into an ordered multi-step execution plan across specialized digital tools (`web_research`, `task_manager`, `daily_planner`, `communication_drafter`, `shopping_checkout`, `accessibility_adapter`).
3. **Act:** Autonomously executes each planned step—searching the live web via Tavily, persisting prioritized tasks with starter micro-steps, creating energy-aligned schedules with `.ics` calendar exports, drafting messages, and vetting e-commerce offers.
4. **Adapt:** Evaluates intermediate outputs against constraints—broadening sparse searches, resolving overlapping schedule blocks, enforcing `≤15 min` micro-steps for neurodivergent/accessibility modes, and generating plain-language & spoken audio summaries (`gTTS`).

---

## ✨ Everyday Life & Productivity Domains

- **Personal Assistant & Communication Drafting:** Ready-to-send emails, RSVPs, and status updates tailored to your role and tone.
- **Persistent Task Management:** Live Task Board (`agent_workspace_state.json`) with priorities, time estimates, and actionable micro-steps.
- **Energy-Aware Daily Planning:** Conflict-free time blocks matched to your peak focus window with one-click `.ics` calendar file downloads.
- **Accessibility Support:** Dynamic UI & output adaptation across `Standard`, `ADHD / Micro-Step Focus`, `High-Contrast & Plain Language`, `Low-Vision Large Text`, and `Audio-First / Screen-Reader Friendly` (with live MP3 audio playback via `gTTS`).
- **Multimodal Visual Match & Autonomous Shopping:** Upload a photo or specify an occasion to search across Amazon.in, Myntra, Ajio, Flipkart, and Noon, filter out fake reviews, compare net coupon/bank prices, and jump straight to checkout.

---

## 🏗️ Project Structure

```
Humanisation@dubai AI/
├── app.py              # Streamlit UI (Understand-Plan-Act-Adapt cockpit, Task Board, Shopping Studio)
├── agent.py            # AutonomousLifeAgent + PersonalizedShoppingAgent + WorkspaceStore
├── requirements.txt    # Python dependencies
├── .env.example        # API key template
├── .gitignore          # Protects .env and local workspace state
└── README.md           # Documentation
```

---

## 🚀 Setup & Run

1. **Configure API Keys** in `.env`:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   TAVILY_API_KEY=your_tavily_api_key
   ```
2. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the App:**
   ```bash
   python -m streamlit run app.py
   ```
   Open [http://localhost:8501](http://localhost:8501) in your browser.
