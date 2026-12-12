"""
AI Humanisation: Autonomous Everyday Life, Productivity & Accessibility Agent UI
===============================================================================
Streamlit application implementing the closed-loop Autonomous Agent experience:
    Understand -> Plan -> Act -> Adapt

Features:
1. Personalised Profile, Energy Peaks, Autonomy Level & Accessibility Modes
   (including dynamic Low-Vision Large Text, High-Contrast, and Audio TTS via gTTS).
2. Autonomous Goal Executor across Personal Assistance, Task Management,
   Daily Planning, Accessibility Support, Personalised Learning & Shopping.
3. Persistent Live Task Board & Energy-Aware Daily Schedule with .ics export.
4. Dedicated Visual Outfit Match & 1-Click Direct Checkout Studio.
"""

import os
import io
import importlib
import requests
import streamlit as st
import pandas as pd
from PIL import Image
from dotenv import load_dotenv

import agent as agent_module
importlib.reload(agent_module)
from agent import (
    AutonomousLifeAgent,
    PersonalizedShoppingAgent,
    UserProfile,
    WorkspaceStore,
)

try:
    from gtts import gTTS
    GTTS_AVAILABLE = True
except ImportError:
    GTTS_AVAILABLE = False

load_dotenv()

st.set_page_config(
    page_title="Humanisation AI — Autonomous Life & Productivity Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


def generate_audio_bytes(text: str) -> bytes:
    """Convert plain-language summary into MP3 audio bytes for accessibility support."""
    if not GTTS_AVAILABLE or not text.strip():
        return b""
    buf = io.BytesIO()
    gTTS(text=text.strip(), lang="en", slow=False).write_to_fp(buf)
    buf.seek(0)
    return buf.read()


@st.cache_data
def get_sample_image(url: str) -> Image.Image:
    try:
        resp = requests.get(url, timeout=5)
        return Image.open(io.BytesIO(resp.content))
    except Exception:
        return Image.new("RGB", (300, 300), color=(20, 45, 110))


# =============================================================================
# SESSION STATE
# =============================================================================
if "user_profile" not in st.session_state:
    st.session_state.user_profile = UserProfile()

if "autonomous_result" not in st.session_state:
    st.session_state.autonomous_result = None

if "shopping_result" not in st.session_state:
    st.session_state.shopping_result = None

if "uploaded_image_preview" not in st.session_state:
    st.session_state.uploaded_image_preview = None

if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = b""

store = WorkspaceStore()


# =============================================================================
# SIDEBAR: PERSONALISATION, ACCESSIBILITY & AUTONOMY CONTROLS
# =============================================================================
with st.sidebar:
    st.markdown("### 🧠 Personalisation & Autonomy")
    st.caption("Configure your daily rhythm, accessibility needs, and autonomy level once.")

    name = st.text_input("Your Name", value=st.session_state.user_profile.name)
    role = st.text_input("Role / Context", value=st.session_state.user_profile.role)

    col_w1, col_w2 = st.columns(2)
    with col_w1:
        work_start = st.selectbox(
            "Day Starts",
            options=["07:00", "08:00", "09:00", "10:00"],
            index=2,
        )
    with col_w2:
        work_end = st.selectbox(
            "Day Ends",
            options=["17:00", "18:00", "19:00", "20:00", "21:00"],
            index=1,
        )

    peak_energy = st.selectbox(
        "Peak Focus Energy",
        options=[
            "Morning (09:00 - 12:30)",
            "Afternoon (13:30 - 16:30)",
            "Evening (18:00 - 21:00)",
        ],
        index=0,
    )

    accessibility_mode = st.selectbox(
        "♿ Accessibility & Output Mode",
        options=[
            "Standard",
            "ADHD / Micro-Step Focus",
            "High-Contrast & Plain Language",
            "Low-Vision Large Text",
            "Audio-First / Screen-Reader Friendly",
        ],
        index=0,
        help="Dynamically adapts both UI readability and how the AI Agent breaks down actions.",
    )

    autonomy_level = st.radio(
        "⚡ Agent Autonomy Level",
        options=["Autonomous (Execute & Save)", "Co-Pilot (Plan & Preview)"],
        index=0,
        help="Autonomous mode directly creates tasks and schedules on your live workspace board.",
    )

    with st.expander("🛍️ Shopping & Styling Preferences", expanded=False):
        gender = st.selectbox("Wardrobe Category", ["Men", "Women", "Unisex"], index=0)
        col_sz1, col_sz2 = st.columns(2)
        with col_sz1:
            top_size = st.selectbox("Top Size", ["S (38)", "M (40)", "L (42)", "XL (44)", "XXL (46)"], index=2)
        with col_sz2:
            bottom_size = st.selectbox("Bottom Size", ["28", "30", "32", "34", "36", "38"], index=2)
        style_pref = st.selectbox(
            "Style Preference",
            ["Traditional Festive / Wedding", "Contemporary Minimalist", "Classic Formal", "Modern Fusion"],
            index=0,
        )
        budget_max = st.number_input("Default Max Budget (₹)", min_value=500, max_value=50000, value=int(st.session_state.user_profile.budget_max), step=500)

    if st.button("💾 Save Personal Profile", use_container_width=True, type="primary"):
        st.session_state.user_profile = UserProfile(
            name=name.strip() or "Alex",
            role=role.strip() or "Busy Professional",
            working_hours_start=work_start,
            working_hours_end=work_end,
            peak_energy_window=peak_energy,
            accessibility_mode=accessibility_mode,
            autonomy_level=autonomy_level,
            gender=gender,
            top_size=top_size,
            bottom_size=bottom_size,
            budget_max=float(budget_max),
            style_preference=style_pref,
        )
        st.success("Profile & accessibility preferences saved!")

    st.divider()
    with st.expander("🔑 API Connections", expanded=False):
        env_gemini = os.getenv("GEMINI_API_KEY", "").strip()
        env_tavily = os.getenv("TAVILY_API_KEY", "").strip()
        gemini_key_input = st.text_input("Gemini API Key", value=env_gemini, type="password")
        tavily_key_input = st.text_input("Tavily Search API Key", value=env_tavily, type="password")
        if gemini_key_input and tavily_key_input:
            st.success("🟢 Live Gemini + Tavily Connected")
        elif gemini_key_input:
            st.info("🟡 Gemini Connected (Offline Search Fallback)")
        else:
            st.warning("🔵 Demo Mode (Add keys in .env)")


# =============================================================================
# DYNAMIC ACCESSIBILITY & THEME CSS
# =============================================================================
active_profile = st.session_state.user_profile
active_mode = accessibility_mode  # live preview when user changes dropdown

font_scale_css = "font-size: 1.18rem !important; line-height: 1.7 !important;" if active_mode == "Low-Vision Large Text" else ""
high_contrast_css = """
    .stApp { background-color: #090D16 !important; color: #F8FAFC !important; }
    .phase-card, .artifact-card { background: #111827 !important; color: #F8FAFC !important; border: 2px solid #FACC15 !important; }
""" if active_mode == "High-Contrast & Plain Language" else ""

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        {font_scale_css}
    }}
    {high_contrast_css}

    .hero-banner {{
        background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 55%, #312E81 100%);
        padding: 2rem 2.2rem;
        border-radius: 18px;
        color: #FFFFFF;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.22);
    }}
    .hero-title {{
        font-size: 2.15rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
        background: linear-gradient(90deg, #FFFFFF, #93C5FD, #DDD6FE);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .loop-pill {{
        display: inline-block;
        padding: 0.35rem 0.9rem;
        border-radius: 9999px;
        font-size: 0.85rem;
        font-weight: 700;
        background: rgba(255, 255, 255, 0.14);
        color: #E0E7FF;
        margin-right: 0.4rem;
        border: 1px solid rgba(255, 255, 255, 0.22);
    }}
    .phase-card {{
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.2rem;
        background: #FFFFFF;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.03);
        margin-bottom: 1rem;
    }}
    .accessible-brief {{
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
        border-left: 6px solid #059669;
        border-radius: 14px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.4rem;
        color: #064E3B;
    }}
    .adapt-card {{
        background: #FFFBEB;
        border-left: 5px solid #D97706;
        border-radius: 10px;
        padding: 0.95rem 1.2rem;
        margin-bottom: 0.7rem;
        color: #78350F;
    }}
    .checkout-hero-box {{
        background: linear-gradient(135deg, #064E3B 0%, #065F46 60%, #047857 100%);
        color: white;
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }}
</style>
""", unsafe_allow_html=True)

# Sync active dropdown selections cleanly
current_profile = UserProfile(
    name=name.strip() or active_profile.name,
    role=role.strip() or active_profile.role,
    working_hours_start=work_start,
    working_hours_end=work_end,
    peak_energy_window=peak_energy,
    accessibility_mode=accessibility_mode,
    autonomy_level=autonomy_level,
    gender=gender,
    top_size=top_size,
    bottom_size=bottom_size,
    budget_max=float(budget_max),
    style_preference=style_pref,
)

active_gemini_key = (gemini_key_input or env_gemini).strip()
active_tavily_key = (tavily_key_input or env_tavily).strip()
life_agent = AutonomousLifeAgent(gemini_api_key=active_gemini_key, tavily_api_key=active_tavily_key)
shopping_agent = PersonalizedShoppingAgent(gemini_api_key=active_gemini_key, tavily_api_key=active_tavily_key)


# =============================================================================
# HERO HEADER
# =============================================================================
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-title">🤖 Autonomous Personal Productivity & Accessibility AI Agent</div>
    <p style="font-size: 1.02rem; color: #CBD5E1; max-width: 920px; line-height: 1.55; margin-bottom: 1rem;">
        Not a passive chatbot — an autonomous goal-execution system built around a closed 
        <strong>Understand → Plan → Act → Adapt</strong> reasoning loop. Give any everyday goal, task, 
        schedule conflict, or photo, and the agent plans, runs digital tools, creates tasks & calendars, adapts to obstacles, and delivers ready-to-use outcomes.
    </p>
    <div>
        <span class="loop-pill">1. Understand</span>
        <span class="loop-pill">2. Plan</span>
        <span class="loop-pill">3. Act (Tools)</span>
        <span class="loop-pill">4. Adapt</span>
        <span class="loop-pill">👤 {current_profile.name} • ♿ {current_profile.accessibility_mode}</span>
    </div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# NAVIGATION TABS
# =============================================================================
tab_agent, tab_workspace, tab_shopping = st.tabs([
    "🤖 Autonomous Goal Agent (Understand → Plan → Act → Adapt)",
    "📋 Live Task Board & Daily Schedule",
    "🛍️ Visual Outfit Match & Direct Checkout",
])


# -----------------------------------------------------------------------------
# TAB 1: AUTONOMOUS AGENT (UNDERSTAND -> PLAN -> ACT -> ADAPT)
# -----------------------------------------------------------------------------
with tab_agent:
    st.markdown("### 🎯 Give the Agent a Real-World Goal")
    st.caption("Pick an everyday example or describe your own goal (optionally attach a photo of notes, a schedule, a product, or an outfit).")

    p1, p2, p3, p4 = st.columns(4)
    chosen_preset = None
    with p1:
        if st.button("📅 Plan My Day + Errands", use_container_width=True):
            chosen_preset = (
                "Plan my tomorrow from 9 AM to 6 PM: 2hr deep work on my AI presentation during peak energy, "
                "45min workout, pay electricity bill, and draft a quick status email to my team."
            )
    with p2:
        if st.button("♿ ADHD / Accessibility Breakdown", use_container_width=True):
            chosen_preset = (
                "Break down my overwhelming weekly house cleaning, grocery prep, and monthly budget review "
                "into calm, 10-minute micro-steps with a spoken audio summary."
            )
    with p3:
        if st.button("📚 3-Day Personalised Study Plan", use_container_width=True):
            chosen_preset = (
                "Create a personalised learning plan to build a REST API with Python FastAPI, find top live "
                "tutorials, add study tasks to my board, and block morning deep-work hours."
            )
    with p4:
        if st.button("💍 Wedding Prep + Direct Buy", use_container_width=True):
            chosen_preset = (
                "Organize my best friend's wedding prep: create a task checklist, find an authentic traditional "
                "kurta set under ₹4000 with direct checkout, and draft an RSVP message."
            )

    col_in1, col_in2 = st.columns([2.2, 1])
    with col_in1:
        goal_text = st.text_area(
            "What would you like your AI Agent to accomplish?",
            value=chosen_preset or "",
            height=96,
            placeholder="E.g., Plan my busy Tuesday, break down a complex document into simple steps, or organize a trip and buy essentials...",
        )
    with col_in2:
        goal_image_file = st.file_uploader(
            "Optional Photo / Screenshot (Notes, Schedule, Outfit, Label)",
            type=["png", "jpg", "jpeg", "webp"],
            key="autonomous_img_upload",
        )

    run_clicked = st.button("🚀 Execute Autonomous Loop (Understand → Plan → Act → Adapt)", type="primary", use_container_width=True)

    active_goal_to_run = chosen_preset if chosen_preset else (goal_text.strip() if run_clicked else None)

    if active_goal_to_run or (run_clicked and goal_image_file is not None):
        loaded_img = Image.open(goal_image_file) if goal_image_file is not None else None
        with st.status("🤖 Running Autonomous Agent Loop: Understand → Plan → Act → Adapt...", expanded=True) as status:
            st.write("🧠 **1. Understand:** Analyzing user intent, constraints, accessibility needs, and visual input...")
            st.write("🗺️ **2. Plan:** Selecting digital tools and sequencing multi-step execution plan...")
            st.write("⚡ **3. Act:** Executing live web research, task decomposition, daily scheduling, drafting, and shopping tools...")
            st.write("🔄 **4. Adapt:** Auditing schedule conflicts, search yield, and cognitive accessibility compliance...")

            res = life_agent.run(
                goal=active_goal_to_run or "Analyze uploaded image and create an action plan",
                profile=current_profile,
                image=loaded_img,
            )
            st.session_state.autonomous_result = res
            st.session_state.audio_bytes = b""
            status.update(label="✅ Goal Executed! Understand → Plan → Act → Adapt Complete.", state="complete", expanded=False)

    # Display Autonomous Result
    if st.session_state.autonomous_result:
        res = st.session_state.autonomous_result

        if res.is_live_execution:
            st.success(f"🟢 {res.execution_message}")
        else:
            st.info(f"💡 {res.execution_message}")

        # KPI Strip
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("⚡ Steps Executed", res.productivity_metrics.get("steps_executed", 0))
        k2.metric("✅ Tasks Created", res.productivity_metrics.get("tasks_created", 0))
        k3.metric("📅 Blocks Scheduled", res.productivity_metrics.get("schedule_blocks", 0))
        k4.metric("🔄 Self-Adaptations", res.productivity_metrics.get("adaptations_made", 0))
        k5.metric("⏱️ Est. Time Saved", f"{res.productivity_metrics.get('time_saved_minutes', 60)} min")

        # Accessible Executive Brief + Audio TTS
        acc = res.accessible_summary
        st.markdown(f"""
        <div class="accessible-brief">
            <div style="font-size: 0.85rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 0.3rem;">
                ♿ Accessible Action Brief ({current_profile.accessibility_mode})
            </div>
            <div style="font-size: 1.12rem; font-weight: 700; margin-bottom: 0.6rem;">
                {acc.get("tldr", "")}
            </div>
            <div style="background: rgba(5, 150, 105, 0.12); padding: 0.65rem 0.9rem; border-radius: 8px; font-weight: 600;">
                👉 Easiest 2-Minute Next Step: {acc.get("immediate_next_step", "")}
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_a1, col_a2 = st.columns([1.4, 1])
        with col_a1:
            for b in acc.get("bullet_highlights", []):
                st.markdown(f"- {b}")
        with col_a2:
            if GTTS_AVAILABLE:
                if st.button("🔊 Generate & Play Audio Summary (Accessibility TTS)", use_container_width=True):
                    with st.spinner("Generating spoken summary..."):
                        st.session_state.audio_bytes = generate_audio_bytes(acc.get("audio_script", acc.get("tldr", "")))
                if st.session_state.audio_bytes:
                    st.audio(st.session_state.audio_bytes, format="audio/mp3")

        st.divider()

        # 4-STAGE LOOP DISPLAY: UNDERSTAND -> PLAN -> ACT -> ADAPT
        c_u, c_p = st.columns(2)

        with c_u:
            st.markdown("### 1️⃣ UNDERSTAND — Intent & Context")
            u = res.understood_intent
            st.markdown(f"**Clarified Objective:** {u.get('clarified_goal', res.user_goal)}")
            st.markdown(f"**Primary Domain:** `{u.get('primary_domain', 'Personal Assistant')}` • **Urgency:** `{u.get('urgency_level', 'Medium')}`")
            st.markdown(f"**Active Capabilities:** {', '.join(u.get('active_domains', []))}")
            with st.expander("Detected Constraints & Accessibility Rules", expanded=True):
                for c in u.get("constraints", []):
                    st.markdown(f"- {c}")
                if res.visual_analysis:
                    st.markdown("**📸 Visual Input Summary:**")
                    st.json(res.visual_analysis)

        with c_p:
            st.markdown("### 2️⃣ PLAN — Autonomous Multi-Step Strategy")
            for step in res.execution_plan:
                st.markdown(f"""
                <div class="phase-card">
                    <div style="display:flex; justify-content:space-between; align-items:center;">
                        <strong>Step {step.step_number}: {step.title}</strong>
                        <span style="background:#EEF2FF; color:#3730A3; padding:2px 8px; border-radius:6px; font-size:0.78rem; font-weight:700;">
                            🛠️ {step.tool_name}
                        </span>
                    </div>
                    <div style="font-size:0.88rem; color:#475569; margin-top:4px;">{step.rationale}</div>
                    <div style="font-size:0.84rem; color:#059669; font-weight:600; margin-top:4px;">✅ {step.tool_output_summary}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("### 3️⃣ ACT — Concrete Deliverables & Tool Outputs")

        act_tabs = st.tabs([
            f"✅ Tasks ({len(res.tasks_created)})",
            f"📅 Daily Schedule ({len(res.schedule_created)})",
            f"✉️ Drafted Messages ({len(res.drafted_communications)})",
            f"🌐 Live Web Resources ({len(res.web_resources)})",
            "🛍️ Shopping & Checkout",
        ])

        with act_tabs[0]:
            if res.tasks_created:
                for t in res.tasks_created:
                    with st.expander(f"[{t.priority}] {t.title} — ⏱️ {t.estimated_minutes} min ({t.due_date})", expanded=True):
                        st.caption(f"Category: {t.category} • Status: {t.status}")
                        for idx, ms in enumerate(t.micro_steps, 1):
                            st.markdown(f"{idx}. {ms}")
            else:
                st.info("No new tasks were required for this goal.")

        with act_tabs[1]:
            if res.schedule_created:
                sched_df = pd.DataFrame([
                    {
                        "Start": b.start_time,
                        "End": b.end_time,
                        "Activity": b.title,
                        "Type": b.block_type,
                        "Energy Match": b.energy_match,
                        "Notes": b.notes,
                    }
                    for b in res.schedule_created
                ])
                st.dataframe(sched_df, use_container_width=True, hide_index=True)
                if res.ics_calendar_content:
                    st.download_button(
                        "📥 Download Calendar Invite (.ics) for Google / Outlook / Apple Calendar",
                        data=res.ics_calendar_content,
                        file_name="autonomous_daily_plan.ics",
                        mime="text/calendar",
                        use_container_width=True,
                        type="primary",
                    )
            else:
                st.info("No time-blocked schedule was needed for this goal.")

        with act_tabs[2]:
            if res.drafted_communications:
                for d in res.drafted_communications:
                    st.markdown(f"**Channel:** `{d.get('channel')}` • **To:** `{d.get('recipient')}` • **Subject:** {d.get('subject')}")
                    st.text_area("Ready-to-Send Draft", value=d.get("body", ""), height=130, key=f"draft_{d.get('subject', '')}_{len(d.get('body', ''))}")
            else:
                st.info("No outgoing message drafts were required for this goal.")

        with act_tabs[3]:
            if res.web_resources:
                for w in res.web_resources:
                    st.markdown(f"🔗 **[{w.get('title', 'Resource')}]({w.get('url', '#')})**")
                    if w.get("snippet"):
                        st.caption(w["snippet"])
            else:
                st.info("Live web links appear here when Tavily search runs for research/learning goals.")

        with act_tabs[4]:
            if res.shopping_result and res.shopping_result.top_recommendations:
                top_pick = res.shopping_result.top_recommendations[0]
                st.markdown(f"""
                <div class="checkout-hero-box">
                    <div style="font-size:0.85rem; font-weight:700; opacity:0.85;">🛡️ AUTHENTICITY VERIFIED ({top_pick.authenticity_score}/100)</div>
                    <h3 style="margin:0.3rem 0;">{top_pick.product_name}</h3>
                    <div><strong>{top_pick.brand}</strong> on <strong>{top_pick.best_platform}</strong> &bull; Effective Price: <strong>{top_pick.actual_offer_price}</strong> ({top_pick.discount_percentage})</div>
                    <div style="font-size:0.9rem; margin-top:0.4rem;">Coupon: <code>{top_pick.best_coupon_code}</code> — {top_pick.checkout_savings}</div>
                </div>
                """, unsafe_allow_html=True)
                st.link_button(
                    f"⚡ 💳 PROCEED TO CHECKOUT ({top_pick.actual_offer_price})",
                    top_pick.direct_checkout_link or top_pick.direct_buy_link,
                    use_container_width=True,
                    type="primary",
                )
            else:
                st.info("This goal did not require e-commerce shopping. Switch to the Shopping Studio tab anytime for visual product matching.")

        st.markdown("### 4️⃣ ADAPT — Self-Evaluation & Dynamic Adjustments")
        for ad in res.adaptations:
            st.markdown(f"""
            <div class="adapt-card">
                <strong>🔄 Trigger: {ad.trigger}</strong><br/>
                <strong>Evaluation:</strong> {ad.evaluation_finding}<br/>
                <strong>Adjustment Made:</strong> {ad.adjustment_made}<br/>
                <strong>Outcome Impact:</strong> {ad.impact}
            </div>
            """, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# TAB 2: PERSISTENT LIVE TASK BOARD & DAILY SCHEDULE
# -----------------------------------------------------------------------------
with tab_workspace:
    st.markdown("### 📋 Persistent Autonomous Task Board & Schedule")
    st.caption("Tasks and schedules created autonomously by the AI Agent are saved here so you can track, check off, and export them.")

    state = store.load_state()
    tasks = state.get("tasks", [])
    sched = state.get("schedule", [])

    col_tb, col_sc = st.columns([1.2, 1])

    with col_tb:
        st.markdown("#### ✅ Actionable Task Queue")
        c_btn1, c_btn2 = st.columns(2)
        with c_btn1:
            if st.button("🧹 Clear Completed Tasks", use_container_width=True):
                store.clear_completed_tasks()
                st.rerun()
        with c_btn2:
            if st.button("🔄 Refresh Workspace", use_container_width=True):
                st.rerun()

        if not tasks:
            st.info("No saved tasks yet. Run any goal in Autonomous Mode on Tab 1 to populate your board!")
        else:
            for t in tasks:
                is_done = t.get("status") == "Done"
                row1, row2, row3 = st.columns([0.12, 0.73, 0.15])
                with row1:
                    checked = st.checkbox("", value=is_done, key=f"chk_{t['id']}", label_visibility="collapsed")
                    if checked != is_done:
                        store.toggle_task_status(t["id"])
                        st.rerun()
                with row2:
                    label = f"~~{t['title']}~~" if is_done else f"**{t['title']}**"
                    st.markdown(f"{label}  \n`{t.get('priority', 'Medium')}` • {t.get('estimated_minutes', 25)} min • {t.get('due_date', 'Today')}")
                    if t.get("micro_steps") and not is_done:
                        with st.expander("Micro-steps", expanded=False):
                            for ms in t["micro_steps"]:
                                st.markdown(f"- {ms}")
                with row3:
                    if st.button("🗑️", key=f"del_{t['id']}", help="Delete task"):
                        store.delete_task(t["id"])
                        st.rerun()

    with col_sc:
        st.markdown("#### 📅 Active Daily Schedule")
        if not sched:
            st.info("No active daily schedule blocks yet. Ask the agent to plan your day on Tab 1!")
        else:
            sched_view_df = pd.DataFrame([
                {
                    "Time": f"{b.get('start_time')} - {b.get('end_time')}",
                    "Block": b.get("title"),
                    "Type": b.get("block_type"),
                }
                for b in sched
            ])
            st.dataframe(sched_view_df, use_container_width=True, hide_index=True)

            if st.button("🗑️ Clear Schedule", use_container_width=True):
                store.clear_schedule()
                st.rerun()

        if state.get("history"):
            st.markdown("#### 🕘 Recent Autonomous Runs")
            for h in state["history"][:5]:
                st.caption(f"• **{h['timestamp']}** — [{h['domain']}] {h['goal'][:70]}")


# -----------------------------------------------------------------------------
# TAB 3: DEDICATED VISUAL OUTFIT MATCH & DIRECT CHECKOUT STUDIO
# -----------------------------------------------------------------------------
with tab_shopping:
    st.markdown("### 📸 Visual Outfit Match & 1-Click Checkout Studio")
    st.caption("Upload a photo of any outfit/dress or pick a preset. The shopping sub-agent filters fake reviews, compares prices across 5 platforms, and prepares direct checkout.")

    col_up, col_pre = st.columns([1.2, 1])
    with col_up:
        uploaded_file = st.file_uploader("Upload Outfit Photo", type=["jpg", "jpeg", "png", "webp"], key="shop_upload")
        shop_notes = st.text_input("Occasion / Budget Constraint:", value="For my best friend's wedding under ₹4000")
    with col_pre:
        st.markdown("**Or test with a 1-click sample outfit:**")
        samples = {
            "👘 Royal Blue Jacquard Kurta Set": "https://images.unsplash.com/photo-1610030469983-98e550d6193c?w=600&auto=format&fit=crop&q=80",
            "✨ Maroon & Gold Silk Blend Set": "https://images.unsplash.com/photo-1583391733956-3750e0ff4e8b?w=600&auto=format&fit=crop&q=80",
            "👑 Designer Woven Jacquard Set": "https://images.unsplash.com/photo-1597983073493-88cd35cf93b0?w=600&auto=format&fit=crop&q=80",
        }
        chosen_sample = None
        for label, url in samples.items():
            if st.button(label, use_container_width=True, key=f"sample_{label}"):
                chosen_sample = url

    if uploaded_file is not None:
        st.session_state.uploaded_image_preview = Image.open(uploaded_file)
    elif chosen_sample:
        st.session_state.uploaded_image_preview = get_sample_image(chosen_sample)

    if st.session_state.uploaded_image_preview is not None:
        c_img, c_go = st.columns([1, 2])
        with c_img:
            st.image(st.session_state.uploaded_image_preview, caption="Target Outfit", use_container_width=True)
        with c_go:
            if st.button("🚀 Find Exact Item & Bring Me to Checkout Page", type="primary", use_container_width=True, key="shop_run_btn"):
                with st.spinner("Scanning outfit, vetting reviews, and calculating lowest price..."):
                    st.session_state.shopping_result = shopping_agent.execute_workflow(
                        user_prompt=shop_notes,
                        profile=current_profile,
                        image=st.session_state.uploaded_image_preview,
                    )

    if st.session_state.shopping_result:
        sres = st.session_state.shopping_result
        if sres.top_recommendations:
            rec_cols = st.columns(3)
            for idx, rec in enumerate(sres.top_recommendations[:3]):
                with rec_cols[idx]:
                    st.image(rec.image_url, use_container_width=True)
                    st.markdown(f"**{rec.brand}** — {rec.product_name}")
                    st.markdown(f"**{rec.actual_offer_price}** ~~{rec.original_mrp}~~ ({rec.discount_percentage})")
                    st.caption(f"🛡️ Authenticity: {rec.authenticity_score}/100 • {rec.best_platform}")
                    st.link_button(f"⚡ Checkout ({rec.actual_offer_price})", rec.direct_checkout_link or rec.direct_buy_link, use_container_width=True, type="primary")
                    st.link_button("🔍 View Product", rec.direct_buy_link, use_container_width=True)

            st.markdown("#### 📊 Cross-Platform Price Comparison")
            comp_df = pd.DataFrame([
                {
                    "Platform": c.platform,
                    "Product": f"{c.brand} - {c.product_name}",
                    "Listed": c.listed_price,
                    "Offer": c.coupon_or_bank_offer,
                    "Effective": c.effective_price,
                    "Authenticity": c.authenticity_score,
                    "Verdict": c.verdict,
                }
                for c in sres.comparison_table
            ])
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
