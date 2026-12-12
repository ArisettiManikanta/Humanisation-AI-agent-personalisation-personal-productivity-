"""
Humanisation AI — Fully Autonomous Multi-Tool Agent Cockpit (Streamlit UI)
==========================================================================
Unified workspace powered by `AutonomousAgentEngine`:
- Goal-Oriented Planning & Decomposition
- Multi-Turn Native Gemini Tool-Calling ReAct Loop
- Live Headless Browser (Playwright Chrome/Edge + Screenshots), Web Search (Tavily),
  Live REST APIs (httpx), Python Compute Sandbox, Task Board, Daily Schedule (.ics),
  File Deliverables, and Multimodal Vision
- Self-Evaluation & Verification Audit Gate
- Human-in-the-Loop Safety Approval Gates (Payments, External Comms, Deletions, Auth)
- Accessibility Modes (Low-Vision, High-Contrast, ADHD Micro-Steps, Audio TTS via gTTS)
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
    AutonomousAgentEngine,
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
    page_title="Humanisation AI — Elite Autonomous Agent",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def generate_audio_bytes(text: str) -> bytes:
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

if "exec_result" not in st.session_state:
    st.session_state.exec_result = None

if "shopping_result" not in st.session_state:
    st.session_state.shopping_result = None

if "uploaded_image_preview" not in st.session_state:
    st.session_state.uploaded_image_preview = None

if "audio_bytes" not in st.session_state:
    st.session_state.audio_bytes = b""

store = WorkspaceStore()


# =============================================================================
# SIDEBAR: PERSONALISATION, ACCESSIBILITY & SAFETY SETTINGS
# =============================================================================
with st.sidebar:
    st.markdown("### 🧠 Agent Personalisation")
    st.caption("Your preferences guide every autonomous decision, tool call, and output format.")

    name = st.text_input("Your Name", value=st.session_state.user_profile.name)
    role = st.text_input("Role / Context", value=st.session_state.user_profile.role)

    col_w1, col_w2 = st.columns(2)
    with col_w1:
        work_start = st.selectbox("Day Starts", ["07:00", "08:00", "09:00", "10:00"], index=2)
    with col_w2:
        work_end = st.selectbox("Day Ends", ["17:00", "18:00", "19:00", "20:00", "21:00"], index=1)

    peak_energy = st.selectbox(
        "Peak Focus Energy",
        ["Morning (09:00 - 12:30)", "Afternoon (13:30 - 16:30)", "Evening (18:00 - 21:00)"],
        index=0,
    )

    accessibility_mode = st.selectbox(
        "♿ Accessibility & Output Mode",
        [
            "Standard",
            "ADHD / Micro-Step Focus",
            "High-Contrast & Plain Language",
            "Low-Vision Large Text",
            "Audio-First / Screen-Reader Friendly",
        ],
        index=0,
    )

    autonomy_level = st.radio(
        "⚡ Autonomy Level",
        ["Autonomous (Execute & Save)", "Co-Pilot (Plan & Preview)"],
        index=0,
    )

    max_turns = st.slider("Max Autonomous Reasoning Turns", min_value=3, max_value=14, value=8)

    with st.expander("🛍️ Shopping & Sizing Preferences", expanded=False):
        gender = st.selectbox("Category", ["Men", "Women", "Unisex"], index=0)
        col_sz1, col_sz2 = st.columns(2)
        with col_sz1:
            top_size = st.selectbox("Top Size", ["S (38)", "M (40)", "L (42)", "XL (44)", "XXL (46)"], index=2)
        with col_sz2:
            bottom_size = st.selectbox("Bottom Size", ["28", "30", "32", "34", "36", "38"], index=2)
        style_pref = st.selectbox(
            "Style",
            ["Traditional Festive / Wedding", "Contemporary Minimalist", "Classic Formal", "Modern Fusion"],
            index=0,
        )
        budget_max = st.number_input("Max Budget (₹)", min_value=500, max_value=50000, value=int(st.session_state.user_profile.budget_max), step=500)

    if st.button("💾 Save Profile", use_container_width=True, type="primary"):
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
        st.success("Profile saved!")

    st.divider()
    with st.expander("🔑 API & Tool Status", expanded=False):
        env_gemini = os.getenv("GEMINI_API_KEY", "").strip()
        env_tavily = os.getenv("TAVILY_API_KEY", "").strip()
        gemini_key_input = st.text_input("Gemini API Key", value=env_gemini, type="password")
        tavily_key_input = st.text_input("Tavily Search API Key", value=env_tavily, type="password")
        st.caption(
            f"Playwright Browser: {'🟢 Ready' if agent_module.PLAYWRIGHT_AVAILABLE else '🔴 Unavailable'} | "
            f"HTTP/API: {'🟢 Ready' if agent_module.HTTPX_AVAILABLE else '🔴 Unavailable'}"
        )


# =============================================================================
# ACCESSIBILITY THEME CSS
# =============================================================================
font_scale_css = "font-size: 1.18rem !important; line-height: 1.7 !important;" if accessibility_mode == "Low-Vision Large Text" else ""
high_contrast_css = """
    .stApp { background-color: #090D16 !important; color: #F8FAFC !important; }
    .trace-card { background: #111827 !important; color: #F8FAFC !important; border: 2px solid #FACC15 !important; }
""" if accessibility_mode == "High-Contrast & Plain Language" else ""

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        {font_scale_css}
    }}
    {high_contrast_css}
    .hero-banner {{
        background: linear-gradient(135deg, #090E1A 0%, #172554 52%, #312E81 100%);
        padding: 1.9rem 2.1rem;
        border-radius: 18px;
        color: #FFFFFF;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.24);
    }}
    .hero-title {{
        font-size: 2.1rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
        background: linear-gradient(90deg, #FFFFFF, #93C5FD, #C4B5FD);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }}
    .tool-pill {{
        display: inline-block;
        padding: 0.3rem 0.85rem;
        border-radius: 9999px;
        font-size: 0.82rem;
        font-weight: 700;
        background: rgba(255, 255, 255, 0.14);
        color: #E0E7FF;
        margin-right: 0.4rem;
        margin-top: 0.3rem;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }}
    .trace-card {{
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        background: #FFFFFF;
        margin-bottom: 0.7rem;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
    }}
    .approval-box {{
        background: #FFF7ED;
        border-left: 6px solid #EA580C;
        border-radius: 12px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 0.9rem;
        color: #7C2D12;
    }}
    .accessible-brief {{
        background: linear-gradient(135deg, #ECFDF5 0%, #F0FDF4 100%);
        border-left: 6px solid #059669;
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1.2rem;
        color: #064E3B;
    }}
</style>
""", unsafe_allow_html=True)

current_profile = UserProfile(
    name=name.strip() or st.session_state.user_profile.name,
    role=role.strip() or st.session_state.user_profile.role,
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
engine = AutonomousAgentEngine(gemini_api_key=active_gemini_key, tavily_api_key=active_tavily_key)
shopping_agent = PersonalizedShoppingAgent(gemini_api_key=active_gemini_key, tavily_api_key=active_tavily_key)


# =============================================================================
# HEADER
# =============================================================================
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-title">⚡ Elite Autonomous Multi-Tool AI Agent</div>
    <p style="font-size: 1.02rem; color: #CBD5E1; max-width: 960px; line-height: 1.55; margin-bottom: 0.8rem;">
        Operates autonomously end-to-end inside a unified workspace: decomposes your Primary Objective, chains real 
        <strong>Headless Chrome Browser</strong>, <strong>REST APIs</strong>, <strong>Live Web Search</strong>, 
        <strong>Python Compute</strong>, and <strong>Task/Calendar Tools</strong>, self-corrects on errors, verifies outputs, and gates sensitive actions for your approval.
    </p>
    <div>
        <span class="tool-pill">🌐 Headless Chrome Browser</span>
        <span class="tool-pill">🔌 Live REST APIs</span>
        <span class="tool-pill">🔎 Tavily Deep Search</span>
        <span class="tool-pill">🐍 Python Sandbox</span>
        <span class="tool-pill">📅 Tasks & .ics Calendar</span>
        <span class="tool-pill">🛡️ Safety Approval Gates</span>
    </div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# TABS
# =============================================================================
tab_auto, tab_board, tab_shop = st.tabs([
    "⚡ Autonomous Workspace (Multi-Tool Agent)",
    "📋 Persistent Task Board & Schedule",
    "🛍️ Visual Outfit Studio",
])


# -----------------------------------------------------------------------------
# TAB 1: UNIFIED AUTONOMOUS WORKSPACE
# -----------------------------------------------------------------------------
with tab_auto:
    st.markdown("### 🎯 Primary Objective")
    st.caption("Give any multi-step goal. The agent autonomously plans, browses live websites, calls APIs, computes, saves files/tasks/schedules, and verifies its own output.")

    b1, b2, b3, b4 = st.columns(4)
    preset_goal = None
    with b1:
        if st.button("🌐 API + Browser + Travel Brief", use_container_width=True):
            preset_goal = (
                "Check live weather in Dubai using the Open-Meteo REST API, browse https://en.wikivoyage.org/wiki/Dubai "
                "in the headless browser to extract top highlights, compute a 1-day AED-to-INR budget in Python (using live FX API), "
                "save a Markdown report `dubai_brief.md`, and add prep tasks to my board."
            )
    with b2:
        if st.button("🛍️ Live Shopping + Checkout Gate", use_container_width=True):
            preset_goal = (
                "Search Amazon.in and Myntra for a men's traditional festive kurta set under ₹4000 in size L, "
                "inspect live product links in the browser where possible, compute best effective price in Python, "
                "save a comparison table `kurta_comparison.md`, and queue the best checkout link for my approval."
            )
    with b3:
        if st.button("📅 Day Plan + .ics + Email Gate", use_container_width=True):
            preset_goal = (
                "Plan my tomorrow from 9 AM to 6 PM: 2hr deep work on AI presentation during peak energy, 45min gym, "
                "and pay electricity bill. Save tasks and a conflict-free .ics schedule, and queue a ready status email "
                "to my manager for my approval before sending."
            )
    with b4:
        if st.button("📚 Live Tech Research + Study Plan", use_container_width=True):
            preset_goal = (
                "Research the latest Python FastAPI best practices via live web search and open the official FastAPI docs "
                "in the browser to verify key features, create a 3-day study schedule + tasks, and save `fastapi_guide.md`."
            )

    col_g1, col_g2 = st.columns([2.2, 1])
    with col_g1:
        primary_objective = st.text_area(
            "Enter Primary Objective:",
            value=preset_goal or "",
            height=105,
            placeholder="Describe any complex multi-step goal involving web research, live websites, APIs, calculations, planning, or shopping...",
        )
    with col_g2:
        goal_img = st.file_uploader(
            "Optional Image / Screenshot",
            type=["png", "jpg", "jpeg", "webp"],
            key="auto_goal_img",
        )

    launch = st.button("🚀 Launch Autonomous Execution", type="primary", use_container_width=True)

    goal_to_execute = preset_goal if preset_goal else (primary_objective.strip() if launch else None)

    if goal_to_execute or (launch and goal_img is not None):
        img_obj = Image.open(goal_img) if goal_img is not None else None

        with st.status("⚡ Autonomous Agent Running (Decompose → ReAct Tools → Self-Correct → Verify)...", expanded=True) as status_box:
            def on_progress(stage: str, msg: str) -> None:
                st.write(f"**[{stage.upper()}]** {msg}")

            res = engine.run(
                goal=goal_to_execute or "Analyze uploaded image and execute relevant actions",
                profile=current_profile,
                image=img_obj,
                max_turns=max_turns,
                progress_callback=on_progress,
            )
            st.session_state.exec_result = res
            st.session_state.audio_bytes = b""
            status_box.update(
                label=f"✅ Completed in {res.metrics['turns']} turn(s) • {res.metrics['tools_called']} tool call(s) • Verification: {res.verification_report.completeness_score}%",
                state="complete",
                expanded=False,
            )

    # Display Results
    if st.session_state.exec_result:
        res = st.session_state.exec_result

        # KPI Strip
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("🔁 Reasoning Turns", res.metrics.get("turns", 0))
        m2.metric("🛠️ Tools Executed", res.metrics.get("tools_called", 0))
        m3.metric("🩹 Errors Recovered", res.metrics.get("errors_recovered", 0))
        m4.metric("✅ Verification Score", f"{res.verification_report.completeness_score}%")
        m5.metric("📦 Artifacts Created", res.metrics.get("artifacts_created", 0))

        # Guardrails: Human-in-the-Loop Approvals
        if res.pending_approvals:
            st.markdown("### 🛡️ Guardrails — Human-in-the-Loop Approval Required")
            st.caption("The agent paused sensitive/irreversible actions (payments, external communications, deletions) for your confirmation:")
            persisted_approvals = {a["id"]: a["status"] for a in store.load_state().get("approvals", [])}

            for ap in res.pending_approvals:
                cur_status = persisted_approvals.get(ap.id, ap.status)
                st.markdown(f"""
                <div class="approval-box">
                    <strong>[{ap.action_type}] {ap.title}</strong> &bull; Status: <code>{cur_status}</code><br/>
                    <strong>Reason:</strong> {ap.reason}<br/>
                    <strong>Payload / Target:</strong> <code>{ap.target_or_payload[:280]}</code>
                </div>
                """, unsafe_allow_html=True)
                ca1, ca2, ca3 = st.columns([1, 1, 2])
                with ca1:
                    if st.button("✅ Approve", key=f"app_{ap.id}", use_container_width=True):
                        store.update_approval_status(ap.id, "Approved by User")
                        st.success("Approved!")
                        st.rerun()
                with ca2:
                    if st.button("❌ Reject", key=f"rej_{ap.id}", use_container_width=True):
                        store.update_approval_status(ap.id, "Rejected by User")
                        st.warning("Rejected.")
                        st.rerun()
                with ca3:
                    if ap.target_or_payload.startswith(("http://", "https://")) and cur_status == "Approved by User":
                        st.link_button("🔗 Open Approved Link", ap.target_or_payload, use_container_width=True, type="primary")

        # Accessible Executive Brief + Audio Playback
        brief = res.accessible_brief
        st.markdown(f"""
        <div class="accessible-brief">
            <div style="font-size:0.84rem; font-weight:800; text-transform:uppercase; margin-bottom:0.25rem;">
                ♿ Accessible Executive Brief ({current_profile.accessibility_mode})
            </div>
            <div style="font-size:1.08rem; font-weight:700; margin-bottom:0.5rem;">{brief.get('tldr', '')}</div>
            <div><strong>👉 Immediate Next Step:</strong> {brief.get('immediate_next_step', '')}</div>
        </div>
        """, unsafe_allow_html=True)

        if GTTS_AVAILABLE:
            col_tts1, col_tts2 = st.columns([1, 2])
            with col_tts1:
                if st.button("🔊 Listen to Spoken Summary (TTS)", use_container_width=True):
                    with st.spinner("Synthesizing audio..."):
                        st.session_state.audio_bytes = generate_audio_bytes(brief.get("audio_script", brief.get("tldr", "")))
            with col_tts2:
                if st.session_state.audio_bytes:
                    st.audio(st.session_state.audio_bytes, format="audio/mp3")

        st.divider()

        # Main Deliverable + Downloads
        col_deliv, col_side = st.columns([1.8, 1])

        with col_deliv:
            st.markdown("### 📄 Final Verified Deliverable")
            st.markdown(res.final_deliverable_markdown)

        with col_side:
            st.markdown("### 🧩 Sub-Tasks Plan")
            for st_item in res.sub_tasks_plan:
                st.markdown(f"- **Step {st_item.get('step')}** (`{st_item.get('preferred_tool')}`): {st_item.get('sub_task')}")

            st.markdown("### ✅ Self-Verification Audit")
            vr = res.verification_report
            st.markdown(f"**Status:** `{'PASSED' if vr.passed else 'GAPS NOTED'}` ({vr.completeness_score}/100)")
            for chk in vr.checks:
                icon = "✅" if chk.get("passed", True) else "⚠️"
                st.markdown(f"{icon} {chk.get('check')}")
            if vr.corrective_actions_taken:
                st.markdown("**Self-Corrections Applied:**")
                for ca in vr.corrective_actions_taken:
                    st.caption(f"🩹 {ca}")

            if res.ics_calendar_content:
                st.download_button(
                    "📥 Download .ics Calendar Invite",
                    data=res.ics_calendar_content,
                    file_name="autonomous_schedule.ics",
                    mime="text/calendar",
                    use_container_width=True,
                    type="primary",
                )

            if res.files_created:
                st.markdown("### 📁 Generated Files (`outputs/`)")
                for fpath in res.files_created:
                    if os.path.exists(fpath):
                        fname = os.path.basename(fpath)
                        with open(fpath, "r", encoding="utf-8") as fh:
                            st.download_button(
                                f"⬇️ Download {fname}",
                                data=fh.read(),
                                file_name=fname,
                                use_container_width=True,
                                key=f"dl_{fname}",
                            )

        st.divider()

        # Live Tool Trace, Browser Screenshots, & Verified Links
        detail_tabs = st.tabs([
            f"🛠️ Tool Execution Trace ({len(res.tool_traces)})",
            f"🌐 Live Browser Screenshots ({len(res.screenshots_captured)})",
            f"🔗 Verified URLs ({len(res.verified_links)})",
            f"📅 Schedule & Tasks ({len(res.schedule_created)} / {len(res.tasks_created)})",
        ])

        with detail_tabs[0]:
            for tr in res.tool_traces:
                badge = "🟢 OK" if tr.success else "🟡 RECOVERED/ERR"
                st.markdown(f"""
                <div class="trace-card">
                    <div style="display:flex; justify-content:space-between;">
                        <strong>Turn {tr.turn} • 🛠️ <code>{tr.tool_name}</code></strong>
                        <span>{badge} • {tr.duration_ms} ms</span>
                    </div>
                    <div style="font-size:0.86rem; color:#475569; margin-top:4px;"><strong>Args:</strong> <code>{str(tr.arguments)[:220]}</code></div>
                    <div style="font-size:0.88rem; margin-top:4px;"><strong>Result:</strong> {tr.summary}</div>
                </div>
                """, unsafe_allow_html=True)

        with detail_tabs[1]:
            if res.screenshots_captured:
                sc_cols = st.columns(min(2, len(res.screenshots_captured)))
                for idx, img_path in enumerate(res.screenshots_captured):
                    if os.path.exists(img_path):
                        with sc_cols[idx % len(sc_cols)]:
                            st.image(img_path, caption=os.path.basename(img_path), use_container_width=True)
            else:
                st.info("Headless browser screenshots appear here whenever the agent visits live pages.")

        with detail_tabs[2]:
            if res.verified_links:
                for lk in res.verified_links:
                    st.markdown(f"🔗 **[{lk.get('title', lk.get('url'))}]({lk.get('url')})**")
            else:
                st.info("No external URLs were visited during this run.")

        with detail_tabs[3]:
            if res.tasks_created:
                st.markdown("#### Tasks Created")
                for t in res.tasks_created:
                    st.markdown(f"- **[{t.priority}] {t.title}** ({t.estimated_minutes} min, {t.due_date})")
            if res.schedule_created:
                st.markdown("#### Schedule Blocks")
                st.dataframe(pd.DataFrame([
                    {"Start": b.start_time, "End": b.end_time, "Title": b.title, "Type": b.block_type, "Notes": b.notes}
                    for b in res.schedule_created
                ]), use_container_width=True, hide_index=True)


# -----------------------------------------------------------------------------
# TAB 2: PERSISTENT TASK BOARD & SCHEDULE
# -----------------------------------------------------------------------------
with tab_board:
    st.markdown("### 📋 Persistent Task Board & Daily Schedule")
    state = store.load_state()
    tasks = state.get("tasks", [])
    sched = state.get("schedule", [])

    col_tb, col_sc = st.columns([1.2, 1])
    with col_tb:
        st.markdown("#### ✅ Actionable Tasks")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("🧹 Clear Completed", use_container_width=True):
                store.clear_completed_tasks()
                st.rerun()
        with c2:
            if st.button("🔄 Refresh Board", use_container_width=True):
                st.rerun()

        if not tasks:
            st.info("No saved tasks yet. Launch a goal in Tab 1!")
        else:
            for t in tasks:
                is_done = t.get("status") == "Done"
                r1, r2, r3 = st.columns([0.1, 0.75, 0.15])
                with r1:
                    chk = st.checkbox("", value=is_done, key=f"tchk_{t['id']}", label_visibility="collapsed")
                    if chk != is_done:
                        store.toggle_task_status(t["id"])
                        st.rerun()
                with r2:
                    lbl = f"~~{t['title']}~~" if is_done else f"**{t['title']}**"
                    st.markdown(f"{lbl}  \n`{t.get('priority', 'Medium')}` • {t.get('estimated_minutes', 25)} min • {t.get('due_date', 'Today')}")
                with r3:
                    if st.button("🗑️", key=f"tdel_{t['id']}"):
                        store.delete_task(t["id"])
                        st.rerun()

    with col_sc:
        st.markdown("#### 📅 Active Schedule")
        if not sched:
            st.info("No scheduled blocks yet.")
        else:
            st.dataframe(pd.DataFrame([
                {"Time": f"{b.get('start_time')} - {b.get('end_time')}", "Activity": b.get("title"), "Type": b.get("block_type")}
                for b in sched
            ]), use_container_width=True, hide_index=True)
            if st.button("🗑️ Clear Schedule", use_container_width=True):
                store.clear_schedule()
                st.rerun()

        if state.get("history"):
            st.markdown("#### 🕘 Recent Autonomous Runs")
            for h in state["history"][:6]:
                st.caption(f"• **{h.get('timestamp')}** — {h.get('goal', '')[:65]} (Tools: {h.get('tools_used')}, Score: {h.get('verification_score')}%)")


# -----------------------------------------------------------------------------
# TAB 3: DEDICATED VISUAL OUTFIT MATCH STUDIO
# -----------------------------------------------------------------------------
with tab_shop:
    st.markdown("### 🛍️ Visual Outfit Match & Direct Checkout Studio")
    col_up, col_pre = st.columns([1.2, 1])
    with col_up:
        uploaded_file = st.file_uploader("Upload Outfit Photo", type=["jpg", "jpeg", "png", "webp"], key="shop_up")
        shop_notes = st.text_input("Occasion / Budget Constraint:", value="For my best friend's wedding under ₹4000")
    with col_pre:
        st.markdown("**Or test with a sample outfit:**")
        samples = {
            "👘 Royal Blue Kurta Set": "https://images.unsplash.com/photo-1610030469983-98e550d6193c?w=600&auto=format&fit=crop&q=80",
            "✨ Maroon Silk Blend Set": "https://images.unsplash.com/photo-1583391733956-3750e0ff4e8b?w=600&auto=format&fit=crop&q=80",
        }
        chosen_sample = None
        for label, url in samples.items():
            if st.button(label, use_container_width=True, key=f"s_{label}"):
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
            if st.button("🚀 Find Exact Item & Verified Links", type="primary", use_container_width=True):
                with st.spinner("Scanning image & searching live e-commerce listings..."):
                    st.session_state.shopping_result = shopping_agent.execute_workflow(
                        user_prompt=shop_notes,
                        profile=current_profile,
                        image=st.session_state.uploaded_image_preview,
                    )

    if st.session_state.shopping_result:
        sres = st.session_state.shopping_result
        if sres.top_recommendations:
            rec_cols = st.columns(len(sres.top_recommendations[:3]))
            for idx, rec in enumerate(sres.top_recommendations[:3]):
                with rec_cols[idx]:
                    st.image(rec.image_url, use_container_width=True)
                    st.markdown(f"**{rec.brand}** — {rec.product_name}")
                    st.markdown(f"**{rec.actual_offer_price}** ({rec.discount_percentage})")
                    st.caption(f"🛡️ {rec.authenticity_score}/100 • {rec.best_platform}")
                    st.link_button("🔗 Open Verified Listing", rec.direct_buy_link, use_container_width=True, type="primary")
        else:
            st.warning("No live product links matched the current query. Try using Tab 1 with the Autonomous Shopping preset.")
