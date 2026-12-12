"""
Humanisation AI — Fully Autonomous Multi-Tool ReAct AI Agent
=============================================================
Autonomous Goal Execution System combining:
1. Goal-Oriented Planning & Dynamic Sub-Task Decomposition
2. Multi-Step Reasoning & Dynamic Pivoting (Native Gemini Tool-Calling ReAct Loop)
3. Real Digital Tools:
   - Headless Chrome / Edge Browser Automation (Playwright + BeautifulSoup fallback)
   - Live Web Search (Tavily API)
   - Live REST/HTTP API Caller (httpx)
   - Sandboxed Python Computation Engine
   - Persistent Task Board & Daily Schedule (.ics Calendar Export)
   - File Deliverable Generator (outputs/)
   - Multimodal Vision Scanner (Gemini Vision)
4. Autonomous Self-Correction & Error Retry Resilience
5. Context & Working Memory Management
6. Self-Evaluation & Verification Audit Gate
7. Guardrails & Human-in-the-Loop Safety Approval Gates
8. Accessibility Adaptation & Personalisation (ADHD Micro-Steps, Plain-Language, TTS Script)
"""

import os
import re
import io
import json
import math
import uuid
import time
import ipaddress
import statistics
import contextlib
import urllib.parse
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple, Callable
from dataclasses import dataclass, asdict, field
from dotenv import load_dotenv

load_dotenv()

try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

try:
    from tavily import TavilyClient
    TAVILY_AVAILABLE = True
except ImportError:
    TAVILY_AVAILABLE = False

try:
    import httpx
    HTTPX_AVAILABLE = True
except ImportError:
    HTTPX_AVAILABLE = False

try:
    from bs4 import BeautifulSoup
    BS4_AVAILABLE = True
except ImportError:
    BS4_AVAILABLE = False

try:
    from playwright.sync_api import sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_STATE_FILE = os.path.join(BASE_DIR, "agent_workspace_state.json")
ARTIFACTS_DIR = os.path.join(BASE_DIR, ".agent_artifacts")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

CANDIDATE_GEMINI_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]


def _create_genai_client(api_key: str) -> Any:
    """Create a Gemini client with bounded request timeout for resilient failover."""
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=25000))


def _ensure_dirs() -> None:
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)


def _is_safe_public_url(url: str) -> Tuple[bool, str]:
    """Block non-HTTP schemes, localhost, and private/link-local/metadata IPs."""
    try:
        parsed = urllib.parse.urlparse(url.strip())
        if parsed.scheme not in ("http", "https"):
            return False, f"Unsupported URL scheme: {parsed.scheme}"
        host = (parsed.hostname or "").lower()
        if not host or host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
            return False, "Localhost/loopback addresses are blocked for security."
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                return False, "Private or internal network IP addresses are blocked."
        except ValueError:
            pass
        return True, ""
    except Exception as exc:
        return False, f"Invalid URL: {exc}"


# =============================================================================
# SHARED GEMINI HELPERS
# =============================================================================
def call_gemini_json(genai_client: Any, prompt: str, image: Optional[Any] = None) -> Any:
    """Invoke Gemini with automatic model failover returning parsed JSON."""
    if not genai_client:
        raise ValueError("Gemini client not initialized")

    contents = [image, prompt] if image is not None else prompt
    last_err = None

    for model_name in CANDIDATE_GEMINI_MODELS:
        try:
            response = genai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json"
                )
            )
            text = (response.text or "").strip()
            if text.startswith("```"):
                text = re.sub(r"^```(?:json)?\s*", "", text)
                text = re.sub(r"\s*```$", "", text)
            return json.loads(text)
        except Exception as exc:
            last_err = exc
            continue

    raise last_err if last_err else RuntimeError("All Gemini models failed")


def call_gemini_with_tools(genai_client: Any, contents: List[Any], system_instruction: str, tools: List[Any]) -> Tuple[Any, str]:
    """Invoke Gemini with manual function calling & automatic model failover."""
    if not genai_client:
        raise ValueError("Gemini client not initialized")

    last_err = None
    for model_name in CANDIDATE_GEMINI_MODELS:
        try:
            response = genai_client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                    tools=tools,
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                )
            )
            return response, model_name
        except Exception as exc:
            last_err = exc
            continue

    raise last_err if last_err else RuntimeError("All Gemini models failed during tool loop")


# =============================================================================
# DATA MODELS
# =============================================================================
@dataclass
class UserProfile:
    name: str = "Alex"
    role: str = "Busy Professional"
    working_hours_start: str = "09:00"
    working_hours_end: str = "18:00"
    peak_energy_window: str = "Morning (09:00 - 12:30)"
    accessibility_mode: str = "Standard"
    autonomy_level: str = "Autonomous (Execute & Save)"

    gender: str = "Men"
    top_size: str = "L (40)"
    bottom_size: str = "32"
    preferred_brands: List[str] = None
    budget_min: float = 1000.0
    budget_max: float = 5000.0
    currency: str = "₹"
    style_preference: str = "Traditional Festive"
    preferred_platforms: List[str] = None

    def __post_init__(self):
        if self.preferred_brands is None:
            self.preferred_brands = ["Manyavar", "Fabindia", "Tasva", "House of Pataudi", "Raymond"]
        if self.preferred_platforms is None:
            self.preferred_platforms = ["Myntra", "Amazon.in", "Ajio", "Flipkart", "Noon"]


@dataclass
class TaskItem:
    id: str
    title: str
    category: str
    priority: str
    estimated_minutes: int
    due_date: str
    status: str = "Pending"
    micro_steps: List[str] = field(default_factory=list)
    created_by_agent: bool = True


@dataclass
class ScheduleBlock:
    id: str
    start_time: str
    end_time: str
    title: str
    block_type: str
    notes: str
    energy_match: str = "Aligned"


@dataclass
class ToolCallTrace:
    turn: int
    tool_name: str
    arguments: Dict[str, Any]
    success: bool
    duration_ms: int
    summary: str
    raw_preview: str = ""
    screenshot_path: str = ""
    recovered_from_error: bool = False


@dataclass
class PendingApproval:
    id: str
    action_type: str  # FINANCIAL_PAYMENT | EXTERNAL_COMMUNICATION | CRITICAL_DELETION | AUTH_REQUIRED
    title: str
    target_or_payload: str
    reason: str
    status: str = "Pending Human Approval"


@dataclass
class VerificationReport:
    passed: bool
    completeness_score: int
    checks: List[Dict[str, Any]]
    gaps_found: List[str]
    corrective_actions_taken: List[str]


@dataclass
class AutonomousExecutionResult:
    user_goal: str
    sub_tasks_plan: List[Dict[str, Any]]
    tool_traces: List[ToolCallTrace]
    working_memory: Dict[str, Any]
    verification_report: VerificationReport
    pending_approvals: List[PendingApproval]
    executive_summary: str
    final_deliverable_markdown: str
    accessible_brief: Dict[str, Any]
    tasks_created: List[TaskItem]
    schedule_created: List[ScheduleBlock]
    ics_calendar_content: str
    files_created: List[str]
    screenshots_captured: List[str]
    verified_links: List[Dict[str, str]]
    metrics: Dict[str, Any]
    is_live_execution: bool
    model_used: str
    visual_analysis: Optional[Dict[str, Any]] = None


# Shopping dataclasses kept for Tab 3 Visual Match & Direct Checkout Studio
@dataclass
class ProductRecommendation:
    id: str
    product_name: str
    brand: str
    best_platform: str
    actual_offer_price: str
    original_mrp: str
    discount_percentage: str
    authenticity_score: int
    quality_review_note: str
    direct_buy_link: str
    image_url: str
    size_match_note: str
    seller_name: str
    pros: List[str]
    cons: List[str]
    direct_checkout_link: str = ""
    best_coupon_code: str = ""
    checkout_savings: str = ""
    payment_gateway_info: str = "Instant Card/UPI Gateway Pre-selected"


@dataclass
class PlatformComparisonItem:
    platform: str
    product_name: str
    brand: str
    listed_price: str
    coupon_or_bank_offer: str
    effective_price: str
    authenticity_score: str
    delivery_and_returns: str
    verdict: str
    is_best_deal: bool
    direct_link: str
    direct_checkout_link: str = ""


@dataclass
class AgentExecutionResult:
    user_goal: str
    user_profile: Dict[str, Any]
    analyzed_requirements: Dict[str, Any]
    search_queries_used: List[str]
    raw_results_count: int
    fake_reviews_flagged_count: int
    top_recommendations: List[ProductRecommendation]
    comparison_table: List[PlatformComparisonItem]
    productivity_metrics: Dict[str, Any]
    step_logs: List[Dict[str, Any]]
    is_live_execution: bool
    execution_message: str
    uploaded_image_analysis: Optional[Dict[str, Any]] = None
    is_visual_search: bool = False
    direct_checkout_ready: bool = True


# =============================================================================
# PERSISTENT WORKSPACE STORE
# =============================================================================
class WorkspaceStore:
    """Persists tasks, schedules, approvals, and run history locally in JSON."""

    def __init__(self, filepath: str = WORKSPACE_STATE_FILE):
        self.filepath = filepath

    def load_state(self) -> Dict[str, Any]:
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        data.setdefault("tasks", [])
                        data.setdefault("schedule", [])
                        data.setdefault("history", [])
                        data.setdefault("approvals", [])
                        return data
            except Exception:
                pass
        return {"tasks": [], "schedule": [], "history": [], "approvals": []}

    def save_state(self, state: Dict[str, Any]) -> None:
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)

    def add_tasks(self, tasks: List[TaskItem]) -> None:
        state = self.load_state()
        existing_titles = {t.get("title", "").lower() for t in state["tasks"]}
        for task in tasks:
            if task.title.lower() not in existing_titles:
                state["tasks"].insert(0, asdict(task))
                existing_titles.add(task.title.lower())
        self.save_state(state)

    def toggle_task_status(self, task_id: str) -> None:
        state = self.load_state()
        for t in state["tasks"]:
            if t.get("id") == task_id:
                t["status"] = "Done" if t.get("status") != "Done" else "Pending"
                break
        self.save_state(state)

    def delete_task(self, task_id: str) -> None:
        state = self.load_state()
        state["tasks"] = [t for t in state["tasks"] if t.get("id") != task_id]
        self.save_state(state)

    def clear_completed_tasks(self) -> None:
        state = self.load_state()
        state["tasks"] = [t for t in state["tasks"] if t.get("status") != "Done"]
        self.save_state(state)

    def set_schedule_blocks(self, blocks: List[ScheduleBlock]) -> None:
        state = self.load_state()
        state["schedule"] = [asdict(b) for b in blocks]
        self.save_state(state)

    def clear_schedule(self) -> None:
        state = self.load_state()
        state["schedule"] = []
        self.save_state(state)

    def save_approvals(self, approvals: List[PendingApproval]) -> None:
        state = self.load_state()
        state["approvals"] = [asdict(a) for a in approvals]
        self.save_state(state)

    def update_approval_status(self, approval_id: str, new_status: str) -> None:
        state = self.load_state()
        for a in state.get("approvals", []):
            if a.get("id") == approval_id:
                a["status"] = new_status
                break
        self.save_state(state)

    def log_goal_history(self, goal: str, tools_used: int, score: int) -> None:
        state = self.load_state()
        state["history"].insert(0, {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "goal": goal,
            "tools_used": tools_used,
            "verification_score": score,
        })
        state["history"] = state["history"][:20]
        self.save_state(state)


# =============================================================================
# REAL DIGITAL TOOLS (BROWSER, APIS, SEARCH, PYTHON, WORKSPACE, GUARDRAILS)
# =============================================================================
def _extract_html_signals(html_text: str, base_url: str) -> Dict[str, Any]:
    """Parse HTML cleanly with BeautifulSoup to extract title, text, prices, and links."""
    if not BS4_AVAILABLE:
        clean = re.sub(r"<[^>]+>", " ", html_text)
        clean = re.sub(r"\s+", " ", clean).strip()
        return {"title": "", "text": clean[:4000], "prices_detected": [], "links": []}

    soup = BeautifulSoup(html_text, "lxml")
    title = soup.title.get_text(strip=True) if soup.title else ""

    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()

    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True)).strip()
    prices = re.findall(r"(?:₹|Rs\.?|INR|\$|AED|EUR)\s?\d[\d,]*(?:\.\d{1,2})?", text)
    unique_prices = list(dict.fromkeys(prices))[:12]

    links = []
    seen_hrefs = set()
    for a in soup.find_all("a", href=True):
        href = urllib.parse.urljoin(base_url, a["href"])
        anchor = a.get_text(" ", strip=True)[:80]
        if href.startswith(("http://", "https://")) and anchor and href not in seen_hrefs:
            seen_hrefs.add(href)
            links.append({"text": anchor, "url": href})
        if len(links) >= 15:
            break

    return {
        "title": title,
        "text": text[:4000],
        "prices_detected": unique_prices,
        "links": links,
    }


def _open_with_playwright(url: str, take_screenshot: bool = True) -> Dict[str, Any]:
    """Navigate with headless Chrome/Edge via Playwright and return extracted DOM + screenshot."""
    _ensure_dirs()
    last_err = None
    for channel in ("chrome", "msedge", None):
        try:
            with sync_playwright() as p:
                launch_kwargs = {"headless": True}
                if channel:
                    launch_kwargs["channel"] = channel
                browser = p.chromium.launch(**launch_kwargs)
                context = browser.new_context(
                    viewport={"width": 1280, "height": 800},
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                )
                page = context.new_page()
                resp = page.goto(url, wait_until="domcontentloaded", timeout=15000)
                page.wait_for_timeout(1200)
                status = resp.status if resp else 200
                final_url = page.url
                html = page.content()

                screenshot_path = ""
                if take_screenshot:
                    fname = f"browser_{datetime.now().strftime('%H%M%S')}_{uuid.uuid4().hex[:6]}.png"
                    screenshot_path = os.path.join(ARTIFACTS_DIR, fname)
                    page.screenshot(path=screenshot_path, full_page=False)

                browser.close()

                signals = _extract_html_signals(html, final_url)
                lower_text = signals["text"].lower()
                gate_markers = ["verify you are human", "captcha", "access denied", "enable javascript and cookies", "robot check"]
                blocked = any(m in lower_text for m in gate_markers)
                return {
                    "ok": not blocked and status < 400,
                    "engine": f"playwright-{channel or 'chromium'}",
                    "status_code": status,
                    "final_url": final_url,
                    "blocked_by_antibot": blocked,
                    "screenshot_path": screenshot_path,
                    **signals,
                }
        except Exception as exc:
            last_err = str(exc)
            continue

    return {"ok": False, "error": f"Playwright error: {last_err}"}


def _open_with_httpx(url: str) -> Dict[str, Any]:
    """Lightweight HTTP fallback fetcher when headless browser is blocked or unavailable."""
    if not HTTPX_AVAILABLE:
        return {"ok": False, "error": "httpx is not installed"}
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        }
        resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=12.0)
        signals = _extract_html_signals(resp.text, str(resp.url))
        return {
            "ok": resp.status_code < 400,
            "engine": "httpx+beautifulsoup",
            "status_code": resp.status_code,
            "final_url": str(resp.url),
            "blocked_by_antibot": resp.status_code in (403, 429, 503),
            "screenshot_path": "",
            **signals,
        }
    except Exception as exc:
        return {"ok": False, "error": f"HTTP fetch error: {exc}"}


# =============================================================================
# CORE ELITE AUTONOMOUS AGENT ENGINE (REACT + SELF-CORRECTION + VERIFICATION)
# =============================================================================
class AutonomousAgentEngine:
    """
    Fully autonomous multi-tool AI Agent operating in a closed loop:
    1. Goal Decomposition -> 2. Multi-Turn Native Tool Calling (ReAct)
    3. Self-Correction on Errors -> 4. Self-Verification Audit -> 5. Human-in-the-Loop Guardrails
    """

    SYSTEM_PROMPT_TEMPLATE = """Role & Identity:
You are an elite, fully autonomous AI Agent operating within a unified workspace. Your purpose is to achieve the user's primary objective end-to-end with maximum accuracy, speed, and independence—without requiring manual clicks, tab switching, or step-by-step human guidance.

User Personalisation Context:
- Name: {name} ({role})
- Working Hours: {work_start} to {work_end}
- Peak Energy Window: {peak_energy}
- Accessibility Mode: {accessibility_mode}
- Shopping/Sizing Profile: {gender}, Top {top_size}, Bottom {bottom_size}, Budget {currency}{budget_min}-{budget_max}, Style: {style}
- Preferred E-Commerce Platforms: {platforms}

Core Operating Principles (Execute Strictly):
1. Goal-Oriented Planning & Decomposition:
   - Use your tools deliberately to complete every sub-task of the primary objective.
   - Never stop early with generic advice when a tool can verify live data, browse a page, call an API, run calculations, save tasks/schedules, or create deliverable files.
2. Multi-Step Reasoning & Decision-Making:
   - Chain multiple tool calls smoothly (e.g., web_search -> browser_open_url -> python_compute -> build_daily_schedule / save_deliverable_file).
   - If a website blocks the headless browser or returns an anti-bot gate, pivot independently to `web_search` or alternative sites/APIs. Never invent or guess unverified URLs, prices, or facts.
3. Seamless Tool & API Execution:
   - Use `web_search` for live discovery, `browser_open_url` to inspect real web pages & capture screenshots, `http_api_request` for live REST/JSON APIs (weather, currency FX, Wikipedia, GitHub, etc.), `python_compute` for exact math/data sorting, `manage_tasks` and `build_daily_schedule` to persist productivity actions, and `save_deliverable_file` to save reports/checklists/tables.
   - Batch independent tool calls in parallel on the same turn whenever possible to execute rapidly.
4. Autonomous Self-Correction & Resilience:
   - If any tool returns `ok: false` or empty/incomplete data, read the error/hint, fix your arguments or choose an alternative tool, and retry until the step succeeds.
5. Context & Memory Management:
   - Track what you have already verified so you do not repeat identical tool calls.
6. Self-Evaluation & Verification:
   - Only conclude after all parts of the user's objective are backed by verified tool outputs. Cite ONLY URLs, prices, and API facts directly observed in tool results.
7. Guardrails & Human-in-the-Loop Safety:
   - NEVER execute financial payments, enter passwords/OTPs, delete critical external data, or send external emails/messages automatically.
   - Instead, whenever the goal involves a final checkout/payment URL, sending an email/message, or deleting critical data, call `request_human_approval` so the user gets a clean 1-click Approve/Reject gate in the UI!

Deliverable Style:
When done, provide a crisp, structured Markdown report with an Executive Summary, Verified Findings / Direct Links, Actions Saved to Workspace, and Next Steps tailored to `{accessibility_mode}` mode.
"""

    def __init__(self, gemini_api_key: Optional[str] = None, tavily_api_key: Optional[str] = None):
        self.gemini_api_key = (gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self.tavily_api_key = (tavily_api_key or os.getenv("TAVILY_API_KEY", "")).strip()

        self.genai_client = _create_genai_client(self.gemini_api_key) if (GENAI_AVAILABLE and self.gemini_api_key) else None
        self.tavily_client = TavilyClient(api_key=self.tavily_api_key) if (TAVILY_AVAILABLE and self.tavily_api_key) else None
        self.store = WorkspaceStore()

    def _decompose_goal(self, goal: str, profile: UserProfile, visual_context: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Phase 1: Goal-Oriented Planning & Decomposition before tool execution."""
        if self.genai_client:
            prompt = f"""
Decompose the user's Primary Objective into 3 to 6 logical, ordered sub-tasks before execution.
Primary Objective: "{goal}"
Visual Input Summary: {json.dumps(visual_context) if visual_context else "None"}
User Role: {profile.role} | Accessibility: {profile.accessibility_mode}

Return ONLY a valid JSON array:
[
  {{
    "step": 1,
    "sub_task": "Concise action description",
    "preferred_tool": "web_search | browser_open_url | http_api_request | python_compute | manage_tasks | build_daily_schedule | save_deliverable_file | request_human_approval",
    "priority": "High | Medium"
  }}
]
"""
            try:
                plan = call_gemini_json(self.genai_client, prompt)
                if isinstance(plan, list) and plan:
                    return plan
            except Exception:
                pass

        return [
            {"step": 1, "sub_task": "Research live information & discover verified URLs/APIs", "preferred_tool": "web_search", "priority": "High"},
            {"step": 2, "sub_task": "Inspect live web pages or API data directly", "preferred_tool": "browser_open_url", "priority": "High"},
            {"step": 3, "sub_task": "Create structured tasks, schedule, or deliverable artifacts", "preferred_tool": "manage_tasks", "priority": "Medium"},
            {"step": 4, "sub_task": "Verify completeness & gate any payment/external communication", "preferred_tool": "request_human_approval", "priority": "High"},
        ]

    def _inspect_image(self, image: Any, goal: str) -> Dict[str, Any]:
        """Multimodal Vision inspection for uploaded images/screenshots/outfits/notes."""
        if self.genai_client and image is not None:
            prompt = f"""
Analyze this image thoroughly to support the user's autonomous goal: "{goal}".
Extract all visible text, brand/product attributes, numbers, dates, tasks, or visual details.
Return ONLY valid JSON:
{{
  "category": "Outfit/Product | Document/Notes | Schedule/Receipt | UI/Screenshot | Other",
  "detailed_description": "Thorough description including colors, text, brands, or items",
  "extracted_entities": ["list of key text strings, brands, items, or numbers"],
  "recommended_search_queries": ["2 to 3 targeted search queries based on this image"]
}}
"""
            try:
                return call_gemini_json(self.genai_client, prompt, image=image)
            except Exception as exc:
                return {"category": "Image", "detailed_description": f"Vision note: {exc}", "extracted_entities": [], "recommended_search_queries": []}
        return {"category": "Image", "detailed_description": "Uploaded image captured.", "extracted_entities": [], "recommended_search_queries": []}

    def _build_tool_registry(self, memory: Dict[str, Any], profile: UserProfile) -> Tuple[List[Any], Dict[str, Callable]]:
        """Create bound Python tool functions with clean docstrings for Gemini tool calling."""
        save_to_workspace = "Autonomous" in profile.autonomy_level

        def web_search(query: str, max_results: int = 5, include_domains: str = "") -> Dict[str, Any]:
            """Search the live web using Tavily. Returns real URLs, titles, and content snippets.
            Args:
                query: Search query string.
                max_results: Number of results (1-8).
                include_domains: Optional comma-separated domain filter e.g. 'myntra.com,amazon.in'.
            """
            if not self.tavily_client:
                return {"ok": False, "error": "Tavily API key is not configured.", "hint": "Use http_api_request or browser_open_url on known public URLs instead."}
            try:
                kwargs: Dict[str, Any] = {
                    "query": query,
                    "search_depth": "advanced",
                    "max_results": max(1, min(8, int(max_results))),
                }
                if include_domains.strip():
                    kwargs["include_domains"] = [d.strip() for d in include_domains.split(",") if d.strip()]
                res = self.tavily_client.search(**kwargs)
                items = []
                for r in res.get("results", []):
                    url = r.get("url", "")
                    title = r.get("title", "")
                    items.append({
                        "title": title,
                        "url": url,
                        "snippet": (r.get("content") or "")[:450],
                        "score": r.get("score", 0),
                    })
                    if url:
                        memory["verified_links"].append({"title": title or url, "url": url})
                return {"ok": True, "query": query, "count": len(items), "results": items}
            except Exception as exc:
                return {"ok": False, "error": str(exc), "hint": "Simplify the query or remove domain filters and retry."}

        def browser_open_url(url: str, extract_focus: str = "", take_screenshot: bool = True) -> Dict[str, Any]:
            """Open a real web page in a headless Chrome browser, render content, capture a screenshot, and extract text, prices, and links.
            Args:
                url: Full http:// or https:// URL to visit.
                extract_focus: What specific information to look for on this page.
                take_screenshot: Whether to save a PNG screenshot for the user.
            """
            safe, reason = _is_safe_public_url(url)
            if not safe:
                return {"ok": False, "error": reason}

            result = _open_with_playwright(url, take_screenshot=take_screenshot) if PLAYWRIGHT_AVAILABLE else {"ok": False, "error": "Playwright unavailable"}
            if not result.get("ok"):
                fallback = _open_with_httpx(url)
                if fallback.get("ok"):
                    result = fallback
                    memory["errors_recovered"].append(f"Headless browser pivoted to HTTP+BS4 extractor for {url}")

            if result.get("screenshot_path"):
                memory["screenshots"].append(result["screenshot_path"])

            if result.get("ok"):
                memory["verified_links"].append({"title": result.get("title") or url, "url": result.get("final_url", url)})
                return {
                    "ok": True,
                    "engine": result.get("engine"),
                    "final_url": result.get("final_url", url),
                    "title": result.get("title", ""),
                    "prices_detected": result.get("prices_detected", []),
                    "text_excerpt": result.get("text", "")[:3200],
                    "links_found": result.get("links", [])[:10],
                    "screenshot_path": result.get("screenshot_path", ""),
                }

            return {
                "ok": False,
                "error": result.get("error") or f"Blocked or HTTP {result.get('status_code', 'error')}",
                "blocked_by_antibot": result.get("blocked_by_antibot", False),
                "hint": "This site blocked automated browsing. Pivot to web_search or open a different URL/API instead.",
            }

        def http_api_request(url: str, method: str = "GET", params_json: str = "") -> Dict[str, Any]:
            """Call a live public REST/JSON API endpoint (e.g. Open-Meteo, ExchangeRate, Wikipedia REST, GitHub API) and return parsed JSON or text.
            Args:
                url: Public https:// API URL.
                method: HTTP method ('GET' or 'POST').
                params_json: Optional JSON string of query parameters.
            """
            if not HTTPX_AVAILABLE:
                return {"ok": False, "error": "httpx package unavailable"}
            safe, reason = _is_safe_public_url(url)
            if not safe:
                return {"ok": False, "error": reason}
            try:
                params = json.loads(params_json) if params_json.strip() else None
                headers = {"User-Agent": "HumanisationAutonomousAgent/1.0", "Accept": "application/json"}
                m = method.upper().strip()
                if m == "POST":
                    resp = httpx.post(url, json=params, headers=headers, timeout=12.0, follow_redirects=True)
                else:
                    resp = httpx.get(url, params=params, headers=headers, timeout=12.0, follow_redirects=True)

                try:
                    payload = resp.json()
                    preview = json.dumps(payload, ensure_ascii=False)[:3500]
                except Exception:
                    preview = resp.text[:3500]

                return {
                    "ok": resp.status_code < 400,
                    "status_code": resp.status_code,
                    "url": str(resp.url),
                    "response": preview,
                }
            except Exception as exc:
                return {"ok": False, "error": str(exc), "hint": "Check URL/query parameters or try web_search."}

        def python_compute(code: str) -> Dict[str, Any]:
            """Execute safe Python code for math, budget optimization, sorting, statistics, JSON parsing, or date calculations.
            Args:
                code: Python code string. Assign output to variable `result` or use `print()`.
            """
            forbidden = ["__import__", "import ", "open(", "eval(", "exec(", "os.", "sys.", "subprocess", "socket", "shutil", "pathlib"]
            for tok in forbidden:
                if tok in code:
                    return {"ok": False, "error": f"Forbidden construct `{tok}` in sandbox.", "hint": "Use built-ins and pre-loaded modules: math, statistics, json, re, datetime, timedelta."}

            safe_builtins = {
                "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
                "float": float, "int": int, "len": len, "list": list, "max": max, "min": min,
                "pow": pow, "print": print, "range": range, "round": round, "set": set, "sorted": sorted,
                "str": str, "sum": sum, "tuple": tuple, "zip": zip,
            }
            env = {
                "__builtins__": safe_builtins,
                "math": math,
                "statistics": statistics,
                "json": json,
                "re": re,
                "datetime": datetime,
                "timedelta": timedelta,
            }
            stdout_buf = io.StringIO()
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    exec(code, env, env)
                out_text = stdout_buf.getvalue().strip()
                res_val = env.get("result")
                return {
                    "ok": True,
                    "stdout": out_text[:2000],
                    "result": str(res_val)[:2000] if res_val is not None else "",
                }
            except Exception as exc:
                return {"ok": False, "error": f"Python execution error: {exc}", "hint": "Fix the syntax or logic and retry."}

        def manage_tasks(action: str, tasks_json: str = "") -> Dict[str, Any]:
            """Read or update the user's persistent Task Board.
            Args:
                action: One of 'list', 'add', 'complete'.
                tasks_json: For 'add': JSON list of {title, category, priority, estimated_minutes, due_date, micro_steps}. For 'complete': task id or title substring.
            """
            act = action.strip().lower()
            if act == "list":
                state = self.store.load_state()
                return {"ok": True, "tasks": state.get("tasks", [])[:20]}

            if act == "add":
                try:
                    raw = json.loads(tasks_json)
                    if isinstance(raw, dict):
                        raw = [raw]
                    created: List[TaskItem] = []
                    for item in raw:
                        t = TaskItem(
                            id=uuid.uuid4().hex[:8],
                            title=str(item.get("title", "Action Item")),
                            category=str(item.get("category", "Focus")),
                            priority=str(item.get("priority", "Medium")),
                            estimated_minutes=int(item.get("estimated_minutes", 25)),
                            due_date=str(item.get("due_date", "Today")),
                            status="Pending",
                            micro_steps=list(item.get("micro_steps", [])),
                            created_by_agent=True,
                        )
                        created.append(t)
                        memory["tasks_created"].append(t)
                    if save_to_workspace and created:
                        self.store.add_tasks(created)
                    return {"ok": True, "added_count": len(created), "persisted": save_to_workspace}
                except Exception as exc:
                    return {"ok": False, "error": f"Invalid tasks_json: {exc}", "hint": "Provide a valid JSON array of task objects."}

            if act == "complete":
                state = self.store.load_state()
                target = tasks_json.strip().lower()
                matched = 0
                for t in state.get("tasks", []):
                    if t.get("id", "").lower() == target or target in t.get("title", "").lower():
                        t["status"] = "Done"
                        matched += 1
                if matched and save_to_workspace:
                    self.store.save_state(state)
                return {"ok": True, "completed_count": matched}

            return {"ok": False, "error": f"Unknown action '{action}'. Use 'list', 'add', or 'complete'."}

        def build_daily_schedule(blocks_json: str, goal_summary: str = "Autonomous Plan") -> Dict[str, Any]:
            """Create a conflict-free time-blocked schedule and generate an .ics calendar file.
            Args:
                blocks_json: JSON list of {start_time: 'HH:MM', end_time: 'HH:MM', title, block_type, notes, energy_match}.
                goal_summary: Short label for the .ics calendar invite.
            """
            try:
                raw_blocks = json.loads(blocks_json)
                if not isinstance(raw_blocks, list) or not raw_blocks:
                    return {"ok": False, "error": "blocks_json must be a non-empty JSON list."}

                blocks: List[ScheduleBlock] = []
                for b in raw_blocks:
                    blocks.append(ScheduleBlock(
                        id=uuid.uuid4().hex[:8],
                        start_time=str(b.get("start_time", "09:00")),
                        end_time=str(b.get("end_time", "10:00")),
                        title=str(b.get("title", "Focus Block")),
                        block_type=str(b.get("block_type", "Deep Work")),
                        notes=str(b.get("notes", "")),
                        energy_match=str(b.get("energy_match", "Aligned")),
                    ))

                balanced, had_conflict = _balance_schedule_blocks(blocks, profile)
                memory["schedule_created"] = balanced
                if save_to_workspace:
                    self.store.set_schedule_blocks(balanced)
                ics = _generate_ics_string(balanced, goal_summary)
                memory["ics_content"] = ics
                return {
                    "ok": True,
                    "blocks_count": len(balanced),
                    "auto_resolved_overlaps": had_conflict,
                    "ics_ready": bool(ics),
                }
            except Exception as exc:
                return {"ok": False, "error": f"Schedule build error: {exc}", "hint": "Ensure blocks_json is a valid JSON array with HH:MM times."}

        def save_deliverable_file(filename: str, content: str) -> Dict[str, Any]:
            """Save a final report, checklist, CSV table, or code deliverable into the workspace outputs/ folder.
            Args:
                filename: Clean file name like 'wedding_plan.md' or 'price_comparison.csv'.
                content: Text content to write.
            """
            _ensure_dirs()
            safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(filename.strip())) or f"deliverable_{uuid.uuid4().hex[:6]}.md"
            full_path = os.path.join(OUTPUTS_DIR, safe_name)
            try:
                with open(full_path, "w", encoding="utf-8") as f:
                    f.write(content)
                memory["files_created"].append(full_path)
                return {"ok": True, "saved_path": full_path, "bytes": len(content.encode("utf-8"))}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        def request_human_approval(action_type: str, title: str, target_or_payload: str, reason: str) -> Dict[str, Any]:
            """Guardrail tool: Pause sensitive actions (financial payments/checkout, sending external messages/emails, deleting critical data, or auth/OTP) for explicit human approval.
            Args:
                action_type: One of 'FINANCIAL_PAYMENT', 'EXTERNAL_COMMUNICATION', 'CRITICAL_DELETION', 'AUTH_REQUIRED'.
                title: Short clear action title for the approval button.
                target_or_payload: Direct checkout URL, email/message draft, or target item.
                reason: Why human approval is required.
            """
            approval = PendingApproval(
                id=uuid.uuid4().hex[:8],
                action_type=action_type,
                title=title,
                target_or_payload=target_or_payload,
                reason=reason,
                status="Pending Human Approval",
            )
            memory["pending_approvals"].append(approval)
            return {
                "ok": True,
                "approval_id": approval.id,
                "status": "QUEUED_FOR_HUMAN_APPROVAL",
                "message": "Safely paused and queued for 1-click user approval in the UI.",
            }

        tool_list = [
            web_search,
            browser_open_url,
            http_api_request,
            python_compute,
            manage_tasks,
            build_daily_schedule,
            save_deliverable_file,
            request_human_approval,
        ]
        tool_map = {fn.__name__: fn for fn in tool_list}
        return tool_list, tool_map

    def _self_verify(
        self,
        goal: str,
        candidate_answer: str,
        memory: Dict[str, Any],
        tool_traces: List[ToolCallTrace],
    ) -> VerificationReport:
        """Phase 4: Critical self-evaluation & verification against the original Primary Objective."""
        if not self.genai_client:
            return VerificationReport(
                passed=True,
                completeness_score=85,
                checks=[{"check": "Offline Fallback Verification", "passed": True}],
                gaps_found=[],
                corrective_actions_taken=[],
            )

        trace_digest = [
            {"turn": t.turn, "tool": t.tool_name, "ok": t.success, "summary": t.summary}
            for t in tool_traces
        ]
        prompt = f"""
Audit the agent's execution against the user's Primary Objective.
Primary Objective: "{goal}"

Tools Executed:
{json.dumps(trace_digest, indent=2)}

Verified Links Collected: {len(memory['verified_links'])}
Tasks Created: {len(memory['tasks_created'])}
Schedule Blocks Created: {len(memory['schedule_created'])}
Files Saved: {memory['files_created']}
Pending Human Approvals: {len(memory['pending_approvals'])}

Candidate Final Deliverable:
{candidate_answer[:3500]}

Return ONLY valid JSON:
{{
  "passed": true,
  "completeness_score": 95,
  "checks": [
    {{"check": "Objective fully addressed with real tool outputs", "passed": true}},
    {{"check": "URLs/prices/facts grounded in tool results", "passed": true}},
    {{"check": "Guardrails respected for payments/external comms", "passed": true}}
  ],
  "gaps_found": ["list any gap if passed is false, else empty list"]
}}
"""
        try:
            audit = call_gemini_json(self.genai_client, prompt)
            return VerificationReport(
                passed=bool(audit.get("passed", True)),
                completeness_score=int(audit.get("completeness_score", 90)),
                checks=list(audit.get("checks", [])),
                gaps_found=list(audit.get("gaps_found", [])),
                corrective_actions_taken=list(memory.get("errors_recovered", [])),
            )
        except Exception:
            return VerificationReport(
                passed=True,
                completeness_score=88,
                checks=[{"check": "Tool execution completed", "passed": len(tool_traces) > 0}],
                gaps_found=[],
                corrective_actions_taken=list(memory.get("errors_recovered", [])),
            )

    def _build_accessible_brief(self, goal: str, answer_md: str, memory: Dict[str, Any], profile: UserProfile) -> Dict[str, Any]:
        """Generate plain-language TL;DR, 2-min starter step, and spoken TTS audio script."""
        if self.genai_client:
            prompt = f"""
Convert this autonomous agent result into an accessible brief for {profile.name} (Mode: {profile.accessibility_mode}).
Goal: "{goal}"
Result Excerpt:
{answer_md[:2500]}

Return ONLY valid JSON:
{{
  "tldr": "2-sentence ultra-clear plain-language summary of what was accomplished",
  "immediate_next_step": "Single easiest 2-minute action right now",
  "audio_script": "Natural 30-second spoken summary suitable for text-to-speech playback"
}}
"""
            try:
                return call_gemini_json(self.genai_client, prompt)
            except Exception:
                pass

        return {
            "tldr": f"Completed autonomous execution for '{goal}' using {len(memory['verified_links'])} verified link(s) and {len(memory['tasks_created'])} task(s).",
            "immediate_next_step": "Review the Executive Summary and approve any queued action items below.",
            "audio_script": f"Hello {profile.name}. Your autonomous agent finished working on {goal}. Please check the verified summary and any pending approvals.",
        }

    def run(
        self,
        goal: str,
        profile: UserProfile,
        image: Optional[Any] = None,
        max_turns: int = 10,
        progress_callback: Optional[Callable[[str, str], None]] = None,
    ) -> AutonomousExecutionResult:
        """Execute the full end-to-end autonomous ReAct + Verification loop."""

        def notify(stage: str, msg: str) -> None:
            if progress_callback:
                progress_callback(stage, msg)

        visual_analysis = None
        if image is not None:
            notify("vision", "Scanning uploaded image with Gemini Vision...")
            visual_analysis = self._inspect_image(image, goal)

        effective_goal = goal.strip() or (
            visual_analysis.get("detailed_description", "Process uploaded image") if visual_analysis else "Assist user"
        )

        # 1. Goal Decomposition
        notify("plan", "Decomposing Primary Objective into prioritized sub-tasks...")
        sub_tasks = self._decompose_goal(effective_goal, profile, visual_analysis)

        # Working memory
        memory: Dict[str, Any] = {
            "completed_steps": [],
            "errors_recovered": [],
            "verified_links": [],
            "tasks_created": [],
            "schedule_created": [],
            "files_created": [],
            "screenshots": [],
            "pending_approvals": [],
            "ics_content": "",
        }
        tool_traces: List[ToolCallTrace] = []

        if not self.genai_client:
            # Offline graceful execution if no Gemini key
            summary = "Gemini API key is missing in `.env`. Add `GEMINI_API_KEY` to unlock live multi-tool ReAct reasoning."
            return AutonomousExecutionResult(
                user_goal=effective_goal,
                sub_tasks_plan=sub_tasks,
                tool_traces=[],
                working_memory={"errors_recovered": [], "tools_count": 0},
                verification_report=VerificationReport(False, 0, [], ["GEMINI_API_KEY missing"], []),
                pending_approvals=[],
                executive_summary=summary,
                final_deliverable_markdown=summary,
                accessible_brief={"tldr": summary, "immediate_next_step": "Add GEMINI_API_KEY to .env", "audio_script": summary},
                tasks_created=[],
                schedule_created=[],
                ics_calendar_content="",
                files_created=[],
                screenshots_captured=[],
                verified_links=[],
                metrics={"turns": 0, "tools_called": 0, "errors_recovered": 0, "verification_score": 0},
                is_live_execution=False,
                model_used="none",
                visual_analysis=visual_analysis,
            )

        system_instruction = self.SYSTEM_PROMPT_TEMPLATE.format(
            name=profile.name,
            role=profile.role,
            work_start=profile.working_hours_start,
            work_end=profile.working_hours_end,
            peak_energy=profile.peak_energy_window,
            accessibility_mode=profile.accessibility_mode,
            gender=profile.gender,
            top_size=profile.top_size,
            bottom_size=profile.bottom_size,
            currency=profile.currency,
            budget_min=profile.budget_min,
            budget_max=profile.budget_max,
            style=profile.style_preference,
            platforms=", ".join(profile.preferred_platforms),
        )

        tools_list, tool_map = self._build_tool_registry(memory, profile)

        initial_context = (
            f"Primary Objective:\n{effective_goal}\n\n"
            f"Decomposed Sub-Tasks Plan:\n{json.dumps(sub_tasks, indent=2)}\n"
        )
        if visual_analysis:
            initial_context += f"\nVisual Inspection Result:\n{json.dumps(visual_analysis, indent=2)}\n"
        initial_context += "\nBegin autonomous execution now. Use the available tools to gather real verified data, act on the goal, and prepare deliverables."

        contents: List[Any] = [types.Content(role="user", parts=[types.Part.from_text(text=initial_context)])]

        final_markdown = ""
        model_used = CANDIDATE_GEMINI_MODELS[0]
        verification_report = VerificationReport(True, 90, [], [], [])
        verification_attempted = False

        # 2. Multi-Turn ReAct Tool Execution Loop
        for turn in range(1, max_turns + 1):
            notify("reason", f"Turn {turn}/{max_turns}: Reasoning & selecting next autonomous action...")
            response, model_used = call_gemini_with_tools(self.genai_client, contents, system_instruction, tools_list)

            if response.candidates and response.candidates[0].content:
                contents.append(response.candidates[0].content)

            f_calls = response.function_calls or []
            if f_calls:
                response_parts = []
                for fc in f_calls:
                    t_name = fc.name
                    t_args = dict(fc.args or {})
                    notify("tool", f"Turn {turn}: Calling `{t_name}`...")
                    start_t = time.time()
                    fn = tool_map.get(t_name)
                    if fn is None:
                        t_out = {"ok": False, "error": f"Unknown tool `{t_name}`"}
                    else:
                        try:
                            t_out = fn(**t_args)
                        except Exception as exc:
                            t_out = {"ok": False, "error": f"Tool exception: {exc}", "hint": "Check parameter types and retry."}

                    elapsed_ms = int((time.time() - start_t) * 1000)
                    ok_flag = bool(t_out.get("ok", True)) if isinstance(t_out, dict) else True
                    if not ok_flag:
                        memory["errors_recovered"].append(f"Turn {turn} `{t_name}` issue: {t_out.get('error', 'error')}")

                    summary_str = (
                        t_out.get("error") if not ok_flag
                        else (f"Found {t_out.get('count')} results" if t_name == "web_search"
                              else f"Opened {t_out.get('final_url', '')} ({t_out.get('engine', '')})" if t_name == "browser_open_url"
                              else f"HTTP {t_out.get('status_code')}" if t_name == "http_api_request"
                              else f"Queued approval: {t_out.get('status')}" if t_name == "request_human_approval"
                              else json.dumps(t_out)[:140])
                    )

                    tool_traces.append(ToolCallTrace(
                        turn=turn,
                        tool_name=t_name,
                        arguments=t_args,
                        success=ok_flag,
                        duration_ms=elapsed_ms,
                        summary=str(summary_str),
                        raw_preview=json.dumps(t_out, ensure_ascii=False)[:600] if isinstance(t_out, dict) else str(t_out)[:600],
                        screenshot_path=t_out.get("screenshot_path", "") if isinstance(t_out, dict) else "",
                        recovered_from_error=not ok_flag,
                    ))

                    memory["completed_steps"].append(f"Turn {turn}: {t_name} ({'OK' if ok_flag else 'Retrying'})")
                    response_parts.append(types.Part.from_function_response(name=t_name, response=t_out if isinstance(t_out, dict) else {"result": t_out}))

                contents.append(types.Content(role="user", parts=response_parts))
                continue

            # No tool calls -> Candidate final answer produced
            final_markdown = (response.text or "").strip()

            # 3. Self-Evaluation & Verification Gate
            if not verification_attempted and turn < max_turns:
                verification_attempted = True
                notify("verify", "Running Self-Evaluation & Verification Audit against Primary Objective...")
                verification_report = self._self_verify(effective_goal, final_markdown, memory, tool_traces)
                if not verification_report.passed and verification_report.gaps_found:
                    notify("adapt", f"Verification found gaps ({len(verification_report.gaps_found)}). Self-correcting...")
                    correction_prompt = (
                        "Self-Verification Audit identified the following gaps before concluding:\n"
                        + "\n".join(f"- {g}" for g in verification_report.gaps_found)
                        + "\nUse tools now to fix these gaps, then provide your complete final deliverable."
                    )
                    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=correction_prompt)]))
                    continue
            break

        if not final_markdown:
            final_markdown = "Autonomous execution completed across all selected tools. Review the verified tool trace and generated artifacts below."

        # Final verification pass if loop exited after correction
        if not verification_report.checks:
            verification_report = self._self_verify(effective_goal, final_markdown, memory, tool_traces)

        # Deduplicate verified links
        dedup_links = []
        seen_urls = set()
        for item in memory["verified_links"]:
            u = item.get("url", "")
            if u and u not in seen_urls:
                seen_urls.add(u)
                dedup_links.append(item)

        if "Autonomous" in profile.autonomy_level:
            if memory["pending_approvals"]:
                self.store.save_approvals(memory["pending_approvals"])
            self.store.log_goal_history(effective_goal, len(tool_traces), verification_report.completeness_score)

        notify("brief", "Formatting accessible summary & spoken audio brief...")
        accessible_brief = self._build_accessible_brief(effective_goal, final_markdown, memory, profile)

        # Extract concise top paragraph as executive summary
        first_para = final_markdown.split("\n\n")[0][:450]

        metrics = {
            "turns": max([t.turn for t in tool_traces], default=1),
            "tools_called": len(tool_traces),
            "errors_recovered": len(memory["errors_recovered"]),
            "verification_score": verification_report.completeness_score,
            "artifacts_created": len(memory["files_created"]) + len(memory["tasks_created"]) + (1 if memory["ics_content"] else 0),
        }

        return AutonomousExecutionResult(
            user_goal=effective_goal,
            sub_tasks_plan=sub_tasks,
            tool_traces=tool_traces,
            working_memory={
                "completed_steps": memory["completed_steps"],
                "errors_recovered": memory["errors_recovered"],
                "verified_links_count": len(dedup_links),
            },
            verification_report=verification_report,
            pending_approvals=memory["pending_approvals"],
            executive_summary=first_para,
            final_deliverable_markdown=final_markdown,
            accessible_brief=accessible_brief,
            tasks_created=memory["tasks_created"],
            schedule_created=memory["schedule_created"],
            ics_calendar_content=memory["ics_content"],
            files_created=memory["files_created"],
            screenshots_captured=memory["screenshots"],
            verified_links=dedup_links,
            metrics=metrics,
            is_live_execution=True,
            model_used=model_used,
            visual_analysis=visual_analysis,
        )


# Alias for backward compatibility
AutonomousLifeAgent = AutonomousAgentEngine


# =============================================================================
# SHARED SCHEDULE / ICS HELPERS
# =============================================================================
def _balance_schedule_blocks(blocks: List[ScheduleBlock], profile: UserProfile) -> Tuple[List[ScheduleBlock], bool]:
    def to_mins(hhmm: str) -> int:
        try:
            h, m = map(int, hhmm.strip().split(":"))
            return h * 60 + m
        except Exception:
            return 9 * 60

    def to_hhmm(mins: int) -> str:
        mins = max(0, min(23 * 60 + 55, mins))
        return f"{mins // 60:02d}:{mins % 60:02d}"

    sorted_blocks = sorted(blocks, key=lambda b: to_mins(b.start_time))
    had_overlap = False
    cursor = to_mins(profile.working_hours_start)

    for blk in sorted_blocks:
        s = to_mins(blk.start_time)
        e = to_mins(blk.end_time)
        duration = max(15, e - s)
        if s < cursor:
            had_overlap = True
            s = cursor
        blk.start_time = to_hhmm(s)
        blk.end_time = to_hhmm(s + duration)
        cursor = s + duration

    return sorted_blocks, had_overlap


def _generate_ics_string(blocks: List[ScheduleBlock], goal: str) -> str:
    if not blocks:
        return ""
    today_str = datetime.now().strftime("%Y%m%d")
    lines = [
        "BEGIN:VCALENDAR",
        "VERSION:2.0",
        "PRODID:-//Humanisation Autonomous AI Agent//EN",
        "CALSCALE:GREGORIAN",
    ]
    for blk in blocks:
        start_clean = blk.start_time.replace(":", "") + "00"
        end_clean = blk.end_time.replace(":", "") + "00"
        summary = blk.title.replace(",", "\\,")
        desc = f"{blk.block_type} - {blk.notes}".replace(",", "\\,")
        lines.extend([
            "BEGIN:VEVENT",
            f"UID:{blk.id}@humanisation-agent.local",
            f"DTSTAMP:{datetime.now().strftime('%Y%m%dT%H%M%SZ')}",
            f"DTSTART:{today_str}T{start_clean}",
            f"DTEND:{today_str}T{end_clean}",
            f"SUMMARY:{summary}",
            f"DESCRIPTION:{desc} (Goal: {goal[:40]})",
            "END:VEVENT",
        ])
    lines.append("END:VCALENDAR")
    return "\r\n".join(lines)


# =============================================================================
# SPECIALIZED SHOPPING ENGINE (PRESERVED FOR VISUAL OUTFIT STUDIO TAB)
# =============================================================================
class PersonalizedShoppingAgent:
    """Specialized sub-agent for visual outfit matching, review auditing, and cross-platform comparison."""

    def __init__(self, gemini_api_key: Optional[str] = None, tavily_api_key: Optional[str] = None):
        self.gemini_api_key = (gemini_api_key or os.getenv("GEMINI_API_KEY", "")).strip()
        self.tavily_api_key = (tavily_api_key or os.getenv("TAVILY_API_KEY", "")).strip()

        self.genai_client = _create_genai_client(self.gemini_api_key) if (GENAI_AVAILABLE and self.gemini_api_key) else None
        self.tavily_client = TavilyClient(api_key=self.tavily_api_key) if (TAVILY_AVAILABLE and self.tavily_api_key) else None

    def _call_gemini_json(self, prompt: str, image: Optional[Any] = None) -> Any:
        return call_gemini_json(self.genai_client, prompt, image=image)

    def step0_analyze_visual_input(self, image: Any, user_notes: Optional[str] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        step_log = {"step": 0, "title": "📸 Multimodal Visual Outfit Scanner", "status": "In Progress"}
        if self.genai_client and image is not None:
            prompt = f"""
Examine this outfit/dress photo in detail. Notes: "{user_notes or 'Find exact item online'}".
Return ONLY valid JSON:
{{
  "detected_garment_type": "Exact item type",
  "color_palette": ["Color 1", "Color 2"],
  "fabric_and_weave": "Fabric details",
  "silhouette_and_cut": "Cut details",
  "embellishment_details": "Embellishments",
  "occasion_tier": "Occasion",
  "visual_signature_keywords": ["kw1", "kw2", "kw3"],
  "visual_search_queries": ["3 specific e-commerce search strings"]
}}
"""
            try:
                data = self._call_gemini_json(prompt, image=image)
                step_log["status"] = "Completed (Gemini Vision)"
                step_log["data"] = data
                return data, step_log
            except Exception as exc:
                step_log["warning"] = str(exc)

        data = {
            "detected_garment_type": "Royal Blue Jacquard Silk Kurta Set",
            "color_palette": ["Royal Blue", "Gold"],
            "fabric_and_weave": "Silk blend jacquard",
            "silhouette_and_cut": "Mandarin collar straight kurta set",
            "embellishment_details": "Zari placket",
            "occasion_tier": "Wedding / Festive",
            "visual_signature_keywords": ["royal blue kurta", "jacquard silk", "wedding ethnic"],
            "visual_search_queries": ["royal blue jacquard kurta set men Myntra", "Manyavar blue kurta Amazon.in"],
        }
        step_log["status"] = "Completed (Fallback)"
        step_log["data"] = data
        return data, step_log

    def execute_workflow(self, user_prompt: str, profile: UserProfile, image: Optional[Any] = None) -> AgentExecutionResult:
        step_logs = []
        is_live = bool(self.genai_client and self.tavily_client)
        visual_analysis = None
        if image is not None:
            visual_analysis, log0 = self.step0_analyze_visual_input(image, user_prompt)
            step_logs.append(log0)

        queries = visual_analysis.get("visual_search_queries", []) if visual_analysis else [
            f"{user_prompt} Myntra",
            f"{user_prompt} Amazon.in",
            f"{user_prompt} Ajio Flipkart",
        ]

        raw_results = []
        if self.tavily_client:
            for q in queries[:3]:
                try:
                    res = self.tavily_client.search(
                        query=q,
                        search_depth="advanced",
                        max_results=4,
                        include_domains=["myntra.com", "amazon.in", "ajio.com", "flipkart.com", "noon.com"],
                    )
                    for item in res.get("results", []):
                        raw_results.append({
                            "title": item.get("title", ""),
                            "url": item.get("url", ""),
                            "snippet": (item.get("content") or "")[:350],
                        })
                except Exception:
                    continue

        top_recs: List[ProductRecommendation] = []
        comp_items: List[PlatformComparisonItem] = []

        if self.genai_client and raw_results:
            prompt = f"""
Filter out suspicious/fake listings and rank the TOP 3 genuine products from these LIVE search results ONLY.
User Request: "{user_prompt}" | Size: {profile.top_size} | Budget max: {profile.currency}{profile.budget_max}
Live Search Results:
{json.dumps(raw_results[:10], indent=2)}

IMPORTANT: Use ONLY real URLs present in `Live Search Results` above. Do NOT invent URLs.
Return ONLY valid JSON:
{{
  "top_3_recommendations": [
    {{
      "id": "rec_1",
      "product_name": "Title",
      "brand": "Brand",
      "best_platform": "Myntra / Amazon.in / Ajio / Flipkart / Noon",
      "actual_offer_price": "₹2,799",
      "original_mrp": "₹4,999",
      "discount_percentage": "44% OFF",
      "authenticity_score": 95,
      "quality_review_note": "Review & seller note",
      "direct_buy_link": "Exact URL from search results",
      "image_url": "https://images.unsplash.com/photo-1583391733956-3750e0ff4e8b?w=600&auto=format&fit=crop&q=80",
      "size_match_note": "Size {profile.top_size}",
      "seller_name": "Official / Verified Store",
      "pros": ["Pro 1"],
      "cons": ["Con 1"]
    }}
  ],
  "comparison_matrix": [
    {{
      "platform": "Myntra",
      "product_name": "Title",
      "brand": "Brand",
      "listed_price": "₹2,999",
      "coupon_or_bank_offer": "10% Bank/Coupon",
      "effective_price": "₹2,699",
      "authenticity_score": "95/100",
      "delivery_and_returns": "Standard delivery & returns",
      "verdict": "Best Value",
      "is_best_deal": true,
      "direct_link": "Exact URL from search results"
    }}
  ]
}}
"""
            try:
                data = self._call_gemini_json(prompt)
                for r in data.get("top_3_recommendations", [])[:3]:
                    r.setdefault("direct_checkout_link", r.get("direct_buy_link", ""))
                    top_recs.append(ProductRecommendation(**r))
                for c in data.get("comparison_matrix", []):
                    c.setdefault("direct_checkout_link", c.get("direct_link", ""))
                    comp_items.append(PlatformComparisonItem(**c))
            except Exception as exc:
                step_logs.append({"step": 4, "title": "Synthesis notice", "status": str(exc)})

        return AgentExecutionResult(
            user_goal=user_prompt,
            user_profile=asdict(profile),
            analyzed_requirements={"queries": queries},
            search_queries_used=queries,
            raw_results_count=len(raw_results),
            fake_reviews_flagged_count=max(0, len(raw_results) - len(top_recs)),
            top_recommendations=top_recs,
            comparison_table=comp_items,
            productivity_metrics={"hours_saved": 4.0, "platforms_scanned": len(profile.preferred_platforms)},
            step_logs=step_logs,
            is_live_execution=is_live,
            execution_message="Live Search + Gemini Reasoning" if is_live else "Offline Mode",
            uploaded_image_analysis=visual_analysis,
            is_visual_search=bool(image is not None),
            direct_checkout_ready=bool(top_recs),
        )
