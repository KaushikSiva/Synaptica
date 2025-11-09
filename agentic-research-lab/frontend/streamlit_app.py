from __future__ import annotations

import json
import os
import queue
import threading
import uuid
import hashlib
import base64
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import combinations
from datetime import datetime
from collections import defaultdict
from typing import List
from io import BytesIO
import math

import httpx
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
from streamlit.delta_generator import DeltaGenerator
from dotenv import load_dotenv
from websocket import WebSocketApp
import textwrap
from fpdf import FPDF
from fpdf.enums import XPos, YPos

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
REQUEST_EXECUTOR = ThreadPoolExecutor(max_workers=4)
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
MODEL_LOGO_FILES = {
    "openai_compat": "oai.svg",
    "gemini": "gemini.svg",
    "moonshot": "moonshot.svg",
}


def _load_logo_b64(filename: str | None) -> str | None:
    if not filename:
        return None
    path = ASSETS_DIR / filename
    if not path.exists():
        return None
    try:
        data = path.read_bytes()
        return base64.b64encode(data).decode("utf-8")
    except Exception:
        return None


MODEL_LOGOS = {provider: _load_logo_b64(svg) for provider, svg in MODEL_LOGO_FILES.items()}
COMPANY_LOGO_LIGHT = _load_logo_b64("logo.svg")
COMPANY_LOGO_DARK = _load_logo_b64("logo-dark.svg")
THEME_SYNC_SCRIPT = """
<script>
(function() {
  const parentWin = window.parent || window;
  if (!parentWin || parentWin.__synapticaThemeWatcherInstalled) {
    return;
  }
  parentWin.__synapticaThemeWatcherInstalled = true;
  const doc = parentWin.document;
  if (!doc || !doc.body) {
    return;
  }
  const CLASS_NAME = "synaptica-dark-mode";
  const attrTargets = ["data-theme", "data-baseweb-theme", "class", "style"];

  function hexToRgb(value) {
    if (!value) return null;
    let hex = value.trim().replace("#", "");
    if (hex.length === 3) {
      hex = hex.split("").map(ch => ch + ch).join("");
    }
    if (hex.length !== 6) return null;
    const num = parseInt(hex, 16);
    if (Number.isNaN(num)) return null;
    return {
      r: (num >> 16) & 255,
      g: (num >> 8) & 255,
      b: num & 255,
    };
  }

  function rgbStringToObj(value) {
    if (!value) return null;
    const match = value.match(/rgba?\\((\\d+),\\s*(\\d+),\\s*(\\d+)/i);
    if (!match) return null;
    return {
      r: Number(match[1]),
      g: Number(match[2]),
      b: Number(match[3]),
    };
  }

  function getBgColor() {
    const rootStyle = parentWin.getComputedStyle(doc.documentElement);
    const customBg = rootStyle.getPropertyValue("--background-color");
    if (customBg && customBg.trim()) {
      return customBg.trim();
    }
    const bodyStyle = parentWin.getComputedStyle(doc.body);
    return bodyStyle.backgroundColor || "";
  }

  function detectTheme() {
    const attr =
      (
        doc.body.getAttribute("data-theme") ||
        doc.documentElement.getAttribute("data-theme") ||
        doc.body.getAttribute("data-baseweb-theme") ||
        doc.documentElement.getAttribute("data-baseweb-theme") ||
        ""
      ).toLowerCase();
    if (attr.includes("dark")) return "dark";
    if (attr.includes("light")) return "light";
    const color = getBgColor();
    const rgb = color.startsWith("#") ? hexToRgb(color) : rgbStringToObj(color);
    if (rgb) {
      const luminance = (0.2126 * rgb.r + 0.7152 * rgb.g + 0.0722 * rgb.b) / 255;
      return luminance < 0.5 ? "dark" : "light";
    }
    if (
      parentWin.matchMedia &&
      parentWin.matchMedia("(prefers-color-scheme: dark)").matches
    ) {
      return "dark";
    }
    return "light";
  }

  function applyTheme() {
    const dark = detectTheme() === "dark";
    doc.body.classList.toggle(CLASS_NAME, dark);
  }

  const observer = new MutationObserver(applyTheme);
  observer.observe(doc.documentElement, { attributes: true, attributeFilter: attrTargets });
  observer.observe(doc.body, { attributes: true, attributeFilter: attrTargets });

  if (parentWin.matchMedia) {
    const mq = parentWin.matchMedia("(prefers-color-scheme: dark)");
    if (mq.addEventListener) {
      mq.addEventListener("change", applyTheme);
    } else if (mq.addListener) {
      mq.addListener(applyTheme);
    }
  }

  parentWin.addEventListener("load", applyTheme);
  applyTheme();
})();
</script>
"""


def _build_ws_base(url: str) -> str:
    if url.startswith("https://"):
        return "wss://" + url[len("https://") :]
    if url.startswith("http://"):
        return "ws://" + url[len("http://") :]
    return url


WS_BASE_URL = _build_ws_base(BACKEND_URL)

OPENAI_COMPAT_MODEL = os.getenv("OPENAI_COMPAT_MODEL", "gpt-4o-mini")
OPENAI_COMPAT_BASE_URL = os.getenv("OPENAI_COMPAT_BASE_URL", "https://api.openai.com/v1")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL", "")
MOONSHOT_MODEL = os.getenv("MOONSHOT_MODEL", "moonshotai/kimi-k2-instruct")
MOONSHOT_BASE_URL = os.getenv("MOONSHOT_BASE_URL", "https://api.moonshot.cn/v1")

ROLE_PRESETS = {
    "openai_compat": {
        "label": "openai_compat",
        "provider": "openai_compat",
        "model": OPENAI_COMPAT_MODEL,
        "base_url": OPENAI_COMPAT_BASE_URL,
    },
    "gemini": {
        "label": "gemini",
        "provider": "gemini",
        "model": GEMINI_MODEL,
        "base_url": GEMINI_BASE_URL,
    },
    "moonshot": {
        "label": "moonshotai/kimi-k2-instruct",
        "provider": "moonshot",
        "model": MOONSHOT_MODEL,
        "base_url": MOONSHOT_BASE_URL,
    },
}

PROVIDER_ALIAS_MAP = {
    "openai": "openai_compat",
    "openai_compat": "openai_compat",
    "oai": "openai_compat",
    "groq": "openai_compat",
    "gpt": "openai_compat",
    "openai_model": "openai_compat",
    "openai_compat_model": "openai_compat",
    "gemini": "gemini",
    "google": "gemini",
    "google_gemini": "gemini",
    "gemini_model": "gemini",
    "moonshot": "moonshot",
    "moonshot_model": "moonshot",
    "moonshotai": "moonshot",
    "moonshotai/kimi-k2-instruct": "moonshot",
    "kimi": "moonshot",
}

ROLE_ENV_KEYS = {
    "researcher": ["RESEARCHER_PROVIDER", "RESEARCHER_DEFAULT_PROVIDER"],
    "reviewer": [
        "REVIEWER_PROVIDER",
        "REVIEWER_DEFAULT_PROVIDER",
        "REVIEWER_DEFAUT_PROVIDER",
    ],
    "synthesizer": ["SYNTHESIZER_PROVIDER", "SYNTHESIZER_DEFAULT_PROVIDER"],
    "verifier": ["VERIFIER_PROVIDER", "VERIFIER_DEFAULT_PROVIDER"],
}

ROLE_FALLBACKS = {
    "researcher": "openai_compat",
    "reviewer": "openai_compat",
    "synthesizer": "gemini",
    "verifier": "openai_compat",
}


def _normalize_provider_choice(raw: str | None) -> str | None:
    if not raw:
        return None
    token = raw.strip().lower()
    if not token:
        return None
    alias = PROVIDER_ALIAS_MAP.get(token)
    if alias:
        return alias
    slug = token.replace("-", "_")
    alias = PROVIDER_ALIAS_MAP.get(slug)
    if alias:
        return alias
    if slug.endswith("_model"):
        alias = PROVIDER_ALIAS_MAP.get(slug[:-6])
        if alias:
            return alias
    if slug.endswith("_provider"):
        alias = PROVIDER_ALIAS_MAP.get(slug[:-9])
        if alias:
            return alias
    if "moonshot" in token or "kimi" in token:
        return "moonshot"
    if "gemini" in token:
        return "gemini"
    if any(name in token for name in ("openai", "gpt", "groq")):
        return "openai_compat"
    return None


def _default_provider_for(role: str) -> str:
    env_keys = ROLE_ENV_KEYS.get(role, [])
    for key in env_keys:
        choice = _normalize_provider_choice(os.getenv(key))
        if choice and choice in ROLE_PRESETS:
            return choice
    return ROLE_FALLBACKS[role]


DEFAULT_ROLE_ASSIGNMENTS = {
    role: _default_provider_for(role) for role in ROLE_FALLBACKS
}

st.set_page_config(page_title="Agentic Research Lab", layout="wide")

STATE_DEFAULTS = {
    "session_id": None,
    "report_data": None,
    "trace_data": None,
    "ingest_events": [],
    "ingested_docs": [],
    "ingested_videos": [],
    "agent_events": [],
    "agent_result": None,
    "agent_expand": {},
    "role_assignments": DEFAULT_ROLE_ASSIGNMENTS.copy(),
    "role_locked": False,
}

for key, value in STATE_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

if not st.session_state.get("_synaptica_theme_script_injected"):
    components.html(THEME_SYNC_SCRIPT, height=0, width=0)
    st.session_state["_synaptica_theme_script_injected"] = True

query_params = st.query_params
query_theme = query_params.get("theme")
if isinstance(query_theme, list):
    query_theme = query_theme[0] if query_theme else None
if query_theme:
    theme_base = query_theme
else:
    theme_state = st.session_state.get("_theme")
    theme_base = theme_state.get("base") if theme_state else None
if not theme_base:
    theme_base = st.get_option("theme.base") or "light"
is_dark = str(theme_base).lower() == "dark"
theme_background = st.get_option("theme.backgroundColor") or "#f5f6fb"
theme_text = st.get_option("theme.textColor") or "#0f172a"

body_bg = "#0f172a" if is_dark else theme_background
text_color = "#f8fafc" if is_dark else theme_text
card_bg = "#1f2937" if is_dark else "#ffffff"
card_border = "#374151" if is_dark else "#e2e8f0"
muted = "#94a3b8" if is_dark else "#475569"
pill_color = "#cbd5f5" if is_dark else "#94a3b8"
header_bg = "#111827" if is_dark else "#ffffff"
header_border = "#1f2937" if is_dark else "#e2e8f0"
mode_icon = "🌙" if is_dark else "☀️"
timeline_bg = "#1f2937" if is_dark else "#ffffff"
timeline_border = "#334155" if is_dark else "#d8dee9"
timeline_idle_bg = "#111827" if is_dark else "#f8fafc"
timeline_idle_text = "#cbd5f5" if is_dark else "#64748b"
timeline_detail = "#e2e8f0" if is_dark else "#475569"
timeline_label = "#f8fafc" if is_dark else "#0f172a"

logo_light = COMPANY_LOGO_LIGHT or ""
logo_dark = COMPANY_LOGO_DARK or COMPANY_LOGO_LIGHT or ""
logo_light_img = (
    f"<img src='data:image/svg+xml;base64,{logo_light}' class='synaptica-logo synaptica-logo-light' width='504'/>"
    if logo_light
    else ""
)
logo_dark_img = (
    f"<img src='data:image/svg+xml;base64,{logo_dark}' class='synaptica-logo synaptica-logo-dark' width='504'/>"
    if logo_dark
    else ""
)
logo_block = f"{logo_light_img}{logo_dark_img}"
st.markdown(
    f"""
    <div style="
        display:flex;
        align-items:center;
        padding:0;
        margin:0 0 0.5rem;
    ">
        {logo_block}
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <style>
    div[data-testid="block-container"] {{
        padding-top:0.5rem;
    }}
    .synaptica-logo {{
        max-width:90vw;
    }}
    .synaptica-logo-dark {{
        display:none;
    }}
    body.synaptica-dark-mode .synaptica-logo-light,
    body[data-theme="dark"] .synaptica-logo-light,
    body[data-baseweb-theme="dark"] .synaptica-logo-light,
    .stApp[data-baseweb-theme="dark"] .synaptica-logo-light {{
        display:none !important;
    }}
    body.synaptica-dark-mode .synaptica-logo-dark,
    body[data-theme="dark"] .synaptica-logo-dark,
    body[data-baseweb-theme="dark"] .synaptica-logo-dark,
    .stApp[data-baseweb-theme="dark"] .synaptica-logo-dark {{
        display:block !important;
    }}
    body {{
        background-color: {body_bg};
        color:{text_color};
    }}
    .aglab-card {{
        background:{card_bg};
        border:1px solid {card_border};
        border-radius:12px;
        padding:1rem;
        margin-bottom:1rem;
        box-shadow:0 4px 12px rgba(15,23,42,0.05);
    }}
    .aglab-card h4 {{
        margin-top:0;
        color:{text_color};
    }}
    .aglab-pill {{
        font-size:0.75rem;
        text-transform:uppercase;
        letter-spacing:0.05em;
        color:{pill_color};
    }}
    div[data-baseweb="tab-list"] > button[role="tab"] {{
        margin-right: 0.45rem;
        padding-left: 0.85rem;
        padding-right: 0.85rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)
ROLE_COLORS = {
    "researcher": "#2563eb",
    "reviewer": "#d97706",
    "synthesizer": "#16a34a",
    "verifier": "#9333ea",
}

SOURCE_COLORS = {
    "arxiv": "#2563eb",
    "openalex": "#0d9488",
    "youtube": "#ef4444",
    "you.com": "#94a3b8",
    "youcom": "#94a3b8",
    "news": "#f97316",
    "default": "#a855f7",
}


class RunWatcher:
    def __init__(self, run_id: str) -> None:
        self.run_id = run_id
        self.queue: queue.Queue = queue.Queue()
        self._ws_app: WebSocketApp | None = None
        self._thread: threading.Thread | None = None
        self._stopped = threading.Event()

    def start(self) -> None:
        url = f"{WS_BASE_URL}/ws/runs/{self.run_id}"
        self._ws_app = WebSocketApp(
            url,
            on_message=self._on_message,
            on_error=self._on_error,
        )
        self._thread = threading.Thread(target=self._ws_app.run_forever, daemon=True)
        self._thread.start()

    def _on_message(self, ws, message: str) -> None:
        try:
            data = json.loads(message)
        except json.JSONDecodeError:
            return
        self.queue.put(data)
        if self._is_terminal_event(data):
            self.stop()

    def _on_error(self, ws, error) -> None:
        self.queue.put({"type": "error", "detail": str(error)})

    def _is_terminal_event(self, event: dict) -> bool:
        if event.get("type") == "ingestion_complete":
            return True
        if (
            event.get("type") == "agent_stage"
            and event.get("role") == "controller"
            and event.get("status") == "complete"
        ):
            return True
        return False

    def stop(self) -> None:
        if self._stopped.is_set():
            return
        self._stopped.set()
        if self._ws_app:
            try:
                self._ws_app.close()
            except Exception:
                pass

    def join(self) -> None:
        if self._thread:
            self._thread.join(timeout=1)


def describe_event(event: dict) -> tuple[str, str]:
    def clean_text(value: str) -> str:
        value = value.replace("\n", " ").replace("\r", " ")
        return " ".join(value.split())

    evt_type = event.get("type", "")
    if evt_type == "ingestion_stage":
        stage = event.get("stage", "").replace("_", " ").title()
        detail = event.get("topic") or ""
        if stage.lower() == "gathered sources":
            detail = event.get("events", [""])[-1] if event.get("events") else ""
        if stage.lower() == "start":
            stage = "Ingestion started"
        elif stage.lower() == "ingestion complete":
            stage = "Ingestion complete"
        return stage, detail
    if evt_type == "agent_stage":
        role = event.get("role", "agent").capitalize()
        status = event.get("status", "")
        label = f"{role} {status}"
        detail = event.get("payload", {}).get("body") or ""
        if isinstance(detail, dict):
            detail = (
                detail.get("analysis")
                or detail.get("critique")
                or detail.get("synthesis")
                or detail.get("verification")
                or ""
            )
        detail = textwrap.shorten(clean_text(str(detail)), width=180, placeholder="…")
        return label, detail
    if evt_type == "error":
        return "Error", event.get("detail", "")
    return "Event", ""


def _active_events(events: list[dict]) -> list[dict]:
    active: dict[str, dict] = {}
    for event in events:
        evt_type = event.get("type")
        if evt_type == "agent_stage":
            role = (event.get("role") or "agent").lower()
            status = (event.get("status") or "").lower()
            key = f"agent:{role}"
            if status == "start":
                active[key] = event
            elif status == "complete":
                active.pop(key, None)
        elif evt_type == "ingestion_stage":
            stage = (event.get("stage") or "").replace(" ", "_").lower()
            key = "ingestion"
            if stage in {"ingestion_complete", "complete"}:
                active.pop(key, None)
            else:
                active[key] = event
        elif evt_type == "error":
            active["error"] = event
    return list(active.values())


def render_event_timeline(events: list[dict], *, active_only: bool = False) -> str:
    display_events = _active_events(events) if active_only else events
    if not display_events:
        message = "All steps idle." if active_only else "No events yet."
        return f"""
        <div style="width:100%;padding:0.75rem 1rem;border:1px solid {timeline_border};border-radius:10px;background:{timeline_idle_bg};">
            <em style="color:{timeline_idle_text};">{message}</em>
        </div>
        """
    lines = []
    for event in display_events:
        label, detail = describe_event(event)
        body = f"<strong style='color:{timeline_label};'>{label}</strong>"
        if detail:
            body += f"<span style='color:{timeline_detail};'> — {detail}</span>"
        lines.append(f"<div style='margin-bottom:0.35rem;'>{body}</div>")
    content = "".join(lines)
    return f"""
    <div style="width:100%;padding:0.9rem 1.1rem;border:1px solid {timeline_border};border-radius:12px;background:{timeline_bg};">
        {content}
    </div>
    """




def execute_with_stream(
    path: str,
    payload: dict,
    live_placeholder: DeltaGenerator | None = None,
) -> tuple[dict, list[dict], str]:
    run_id = payload.get("run_id") or str(uuid.uuid4())
    payload["run_id"] = run_id
    watcher = RunWatcher(run_id)
    watcher.start()
    events: list[dict] = []

    def request_call():
        return post(path, payload)

    future = REQUEST_EXECUTOR.submit(request_call)
    try:
        while True:
            if future.done() and watcher.queue.empty():
                break
            try:
                event = watcher.queue.get(timeout=0.2)
                events.append(event)
                if live_placeholder is not None:
                    live_placeholder.markdown(
                        render_event_timeline(events, active_only=True),
                        unsafe_allow_html=True,
                    )
            except queue.Empty:
                pass
        result = future.result()
    finally:
        watcher.stop()
        watcher.join()
        while not watcher.queue.empty():
            events.append(watcher.queue.get())
        if live_placeholder is not None:
            live_placeholder.markdown(
                render_event_timeline(events),
                unsafe_allow_html=True,
            )
    return result, events, run_id


def display_agent_box(role: str, payload: dict | None) -> None:
    role_lower = role.lower()
    color = ROLE_COLORS.get(role_lower, "#4b5563")
    title = role.capitalize()
    st.session_state.agent_expand.setdefault(role_lower, False)
    with st.container():
        st.markdown(
            f"""
            <div style="
                border-left: 6px solid {color};
                background-color: rgba(79,70,229,0.05);
                padding: 1rem;
                border-radius: 8px;">
                <h4 style="margin-top:0;">{title}</h4>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not payload:
            st.info("Awaiting output…")
            return
        body = payload.get("body", {})
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except json.JSONDecodeError:
                body = {"raw": body}
        reviewer_structured = None
        if isinstance(body, dict):
            reviewer_structured = body.get("structured_critiques")
            if not reviewer_structured and isinstance(body.get("critiques"), list):
                reviewer_structured = body.get("critiques")
        rendered_structured = False
        if role_lower == "reviewer" and reviewer_structured:
            for idx, entry in enumerate(reviewer_structured, start=1):
                text = entry.get("text") or body.get("critique", "")
                text = text.strip()
                raw_links = entry.get("source_links") or entry.get("sources") or []
                link_targets: List[str] = []
                for raw in raw_links:
                    if isinstance(raw, str) and raw.startswith("http"):
                        link_targets.append(raw)
                if not link_targets:
                    resolved_sources = entry.get("resolved_sources") or []
                    for src in resolved_sources:
                        url = src.get("url")
                        if url and url.startswith("http"):
                            link_targets.append(url)
                if link_targets:
                    link_text = ", ".join(
                        f"[Source {i+1}]({url})" for i, url in enumerate(link_targets)
                    )
                else:
                    link_text = ""
                st.markdown(f"**{idx}.** {text}")
                if link_text:
                    st.caption(f"Source: {link_text}")
            rendered_structured = True
        if not rendered_structured:
            if isinstance(body, dict):
                full_text = (
                    body.get("analysis")
                    or body.get("critique")
                    or body.get("synthesis")
                    or body.get("verification")
                    or ""
                )
            else:
                full_text = str(body)
            full_text = full_text.strip()
            expanded = st.session_state.agent_expand.get(role_lower, False)
            if not full_text:
                st.write(body)
            else:
                if expanded:
                    st.markdown(full_text)
                else:
                    truncated = textwrap.shorten(full_text, width=420, placeholder=" …")
                    st.markdown(truncated)
                if len(full_text) > 180:
                    link_col = st.columns([0.2, 0.8])[0]
                    if not expanded:
                        if link_col.button("See more", key=f"{role_lower}_more", help="Expand full output"):
                            st.session_state.agent_expand[role_lower] = True
                            expanded = True
                    else:
                        if link_col.button("Show less", key=f"{role_lower}_less", help="Collapse output"):
                            st.session_state.agent_expand[role_lower] = False
                            expanded = False
        citations = payload.get("citations") or []
        if citations:
            st.caption("Citations")
            for citation in citations:
                source = citation.get("title") or citation.get("source") or "link"
                url = citation.get("source") or citation.get("url") or ""
                if url:
                    st.markdown(f"- [{source}]({url})")
                else:
                    st.markdown(f"- {source}")


def collect_agent_citations(agent_result: dict | None) -> list[dict]:
    if not agent_result:
        return []
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for role in ["researcher", "reviewer", "synthesizer", "verifier"]:
        payload = agent_result.get(role)
        if not payload:
            continue
        for citation in payload.get("citations") or []:
            title = citation.get("title") or citation.get("source") or "reference"
            url = citation.get("source") or citation.get("url") or ""
            key = (title, url)
            if key in seen:
                continue
            seen.add(key)
            merged.append({"title": title, "url": url})
    return merged


def summarize_agent_text(payload: dict | None) -> str:
    if not payload:
        return ""
    body = payload.get("body", {})
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except json.JSONDecodeError:
            body = {"raw": body}
    structured = body.get("structured_critiques") or body.get("critiques")
    if structured and isinstance(structured, list):
        lines = []
        for entry in structured:
            text = (entry.get("text") or "").strip()
            source_links = entry.get("source_links") or entry.get("sources") or []
            links = [link for link in source_links if isinstance(link, str) and link.startswith("http")]
            if not links:
                resolved = entry.get("resolved_sources") or []
                for src in resolved:
                    url = src.get("url")
                    if url and url.startswith("http"):
                        links.append(url)
            if links:
                lines.append(f"- {text} (Sources: {', '.join(links)})")
            else:
                lines.append(f"- {text}")
        return "\n".join(lines)
    if isinstance(body, dict):
        text = (
            body.get("analysis")
            or body.get("critique")
            or body.get("synthesis")
            or body.get("verification")
            or ""
        )
        return text.strip()
    return str(body).strip()


def collect_event_citations(events: list[dict]) -> list[dict]:
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for event in events or []:
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        for citation in payload.get("citations") or []:
            title = citation.get("title") or citation.get("source") or "reference"
            url = citation.get("source") or citation.get("url") or ""
            key = (title, url)
            if key in seen:
                continue
            seen.add(key)
            merged.append({"title": title, "url": url})
    return merged


def _pdf_text(value: str | None) -> str:
    return (value or "").encode("latin-1", "replace").decode("latin-1")


def _wrap_text(value: str | None, width: int = 90) -> str:
    if not value:
        return ""
    wrapped = textwrap.wrap(value, width=width)
    return "\n".join(wrapped) if wrapped else ""


def _full_width(pdf: FPDF) -> float:
    return pdf.w - pdf.l_margin - pdf.r_margin


def _section_title(pdf: FPDF, text: str, size: int = 14) -> None:
    pdf.set_font("Helvetica", "B", size)
    pdf.set_x(pdf.l_margin)
    pdf.cell(
        0,
        8,
        _pdf_text(text),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )


def build_pdf_report(
    topic: str,
    agent_result: dict | None,
    papers: list[dict],
    videos: list[dict],
    agent_refs: list[dict],
    insights: list[dict],
) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_x(pdf.l_margin)
    pdf.cell(
        0,
        10,
        _pdf_text("Agentic Research Report"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    pdf.set_font("Helvetica", size=12)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        _full_width(pdf), 8, _pdf_text(_wrap_text(f"Topic: {topic or 'N/A'}"))
    )
    pdf.ln(2)

    roles = [
        ("Researcher", "researcher"),
        ("Reviewer", "reviewer"),
        ("Synthesizer", "synthesizer"),
        ("Verifier", "verifier"),
    ]
    if agent_result:
        _section_title(pdf, "Agent Outputs", size=14)
        pdf.ln(2)
        for label, key in roles:
            text = summarize_agent_text(agent_result.get(key))
            if not text:
                continue
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(_full_width(pdf), 7, _pdf_text(label))
            pdf.set_font("Helvetica", size=11)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(_full_width(pdf), 7, _pdf_text(_wrap_text(text)))
            pdf.ln(1)

    def _write_references(title: str, items: list[dict], mapper) -> None:
        if not items:
            return
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(_full_width(pdf), 8, _pdf_text(title))
        pdf.set_font("Helvetica", size=11)
        for item in items:
            line = mapper(item)
            if line:
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(_full_width(pdf), 6, _pdf_text(_wrap_text(line)))
        pdf.ln(2)

    _write_references(
        "Research Papers",
        papers,
        lambda doc: f"{doc.get('title') or 'Untitled'} — {doc.get('url') or 'N/A'}",
    )
    _write_references(
        "Videos & Talks",
        videos,
        lambda vid: f"{vid.get('title') or 'Video'} — {vid.get('url') or 'N/A'}",
    )
    _write_references(
        "Agent Citations",
        agent_refs,
        lambda ref: f"{ref.get('title') or 'Reference'} — {ref.get('url') or ref.get('source') or 'N/A'}",
    )

    if insights:
        _section_title(pdf, "Collective Insight Report", size=14)
        pdf.ln(1)
        for insight in insights:
            payload = insight.get("payload") or {}
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                _full_width(pdf),
                7,
                _pdf_text(_wrap_text(payload.get("topic") or "Insight", width=80)),
            )
            pdf.set_font("Helvetica", size=11)
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                _full_width(pdf), 6, _pdf_text(_wrap_text(payload.get("synthesis") or ""))
            )
            verification = payload.get("verification")
            if verification:
                pdf.set_font("Helvetica", "I", 10)
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(
                    _full_width(pdf), 5, _pdf_text(_wrap_text(verification, width=90))
                )
            citations = payload.get("citations") or []
            if citations:
                pdf.set_font("Helvetica", size=10)
                for citation in citations:
                    pdf.set_x(pdf.l_margin)
                    pdf.multi_cell(
                        _full_width(pdf),
                        5,
                        _pdf_text(
                            _wrap_text(
                                f"- {citation.get('title') or 'source'} — {citation.get('source') or citation.get('url') or ''}",
                                width=90,
                            )
                        ),
                    )
            pdf.ln(1)

    pdf_output = pdf.output(dest="S")
    if isinstance(pdf_output, (bytes, bytearray)):
        return bytes(pdf_output)
    return pdf_output.encode("latin-1", "replace")


def _hash_id(prefix: str, value: str) -> str:
    digest = hashlib.md5(value.encode("utf-8")).hexdigest()
    return f"{prefix}_{digest}"


def _extract_year(value: str | int | None) -> int | None:
    if isinstance(value, int):
        return value
    if not value:
        return None
    try:
        text = str(value).strip()
        if len(text) == 4 and text.isdigit():
            return int(text)
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.year
    except Exception:
        digits = "".join(ch for ch in str(value) if ch.isdigit())
        if len(digits) >= 4:
            return int(digits[:4])
    return None


def _classify_source(source: str | None, url: str | None) -> tuple[str, str]:
    raw = (source or "").lower()
    url = (url or "").lower()
    if "arxiv" in raw or "arxiv" in url:
        return "arxiv", "arXiv"
    if "openalex" in raw or "openalex" in url:
        return "openalex", "OpenAlex"
    if "youtube" in raw or "youtube" in url or "youtu.be" in url:
        return "youtube", "YouTube"
    if "you.com" in raw or "you.com" in url or "youcom" in raw:
        return "you.com", "You.com"
    if "news" in raw:
        return "news", "News"
    if raw:
        return raw, source or raw
    if url:
        domain = url.split("/")[2] if "/" in url else url
        return domain, domain
    return "default", "Reference"


def build_knowledge_graph_data(
    documents: list[dict],
    videos: list[dict],
    agent_result: dict | None,
    agent_events: list[dict],
) -> dict:
    nodes: dict[str, dict] = {}
    edges: dict[tuple[str, str], dict] = {}
    id_lookup: dict[str, str] = {}
    role_citation_nodes: dict[str, list[str]] = defaultdict(list)

    def ensure_node(
        *,
        prefix: str,
        title: str,
        url: str | None,
        snippet: str | None,
        source: str | None,
        modality: str,
        meta: dict | None,
        relevance: float,
    ) -> str:
        base = url or title or f"{prefix}-{len(nodes)}"
        node_id = id_lookup.get(base)
        if not node_id:
            node_id = _hash_id(prefix, base)
            id_lookup[base] = node_id
        source_key, source_label = _classify_source(source, url)
        color = SOURCE_COLORS.get(source_key, SOURCE_COLORS["default"])
        year = _extract_year((meta or {}).get("year") or (meta or {}).get("publishedAt") or (meta or {}).get("published"))
        summary = snippet or (meta or {}).get("summary") or ""
        summary = summary.strip()
        node = nodes.setdefault(
            node_id,
            {
                "id": node_id,
                "title": title or "Untitled",
                "url": url,
                "snippet": summary[:220],
                "source_key": source_key,
                "source_label": source_label,
                "color": color,
                "modality": modality,
                "year": year,
                "relevance": 0.0,
            },
        )
        node["relevance"] += relevance
        node["size"] = 8 + min(6 * node["relevance"], 24)
        if not node.get("url") and url:
            node["url"] = url
        if not node.get("snippet") and summary:
            node["snippet"] = summary[:220]
        if node.get("year") is None and year:
            node["year"] = year
        return node_id

    for idx, doc in enumerate(documents or []):
        meta = doc.get("meta") or {}
        ensure_node(
            prefix="doc",
            title=doc.get("title") or "Untitled document",
            url=doc.get("url"),
            snippet=doc.get("snippet"),
            source=doc.get("source"),
            modality=doc.get("modality", "text"),
            meta=meta,
            relevance=max(1.0, 3.0 - idx * 0.2),
        )

    for idx, video in enumerate(videos or []):
        meta = video.get("meta") or {}
        ensure_node(
            prefix="video",
            title=video.get("title") or "Video",
            url=video.get("url"),
            snippet=meta.get("description") or video.get("snippet"),
            source="youtube",
            modality="video",
            meta=meta,
            relevance=max(1.0, 2.5 - idx * 0.15),
        )

    def citation_groups() -> list[list[str]]:
        groups: list[list[str]] = []

        def add_group(citations: list[dict], *, role: str | None = None):
            ids = []
            for citation in citations or []:
                title = citation.get("title") or citation.get("source") or "reference"
                url = citation.get("source") or citation.get("url")
                snippet = citation.get("snippet")
                node_id = ensure_node(
                    prefix="cite",
                    title=title,
                    url=url,
                    snippet=snippet,
                    source=citation.get("source") or url,
                    modality="reference",
                    meta={},
                    relevance=1.0,
                )
                ids.append(node_id)
                if role:
                    role_citation_nodes.setdefault(role, []).append(node_id)
            if len(ids) > 1:
                groups.append(ids)
        if agent_result:
            for role_name, payload in agent_result.items():
                if isinstance(payload, dict):
                    add_group(payload.get("citations") or [], role=role_name)
        for event in agent_events or []:
            payload = event.get("payload")
            if isinstance(payload, dict):
                add_group(payload.get("citations") or [], role=event.get("role"))
        return groups

    def context_groups() -> list[list[str]]:
        groups: list[list[str]] = []

        def add_context(items: list[dict], relevance_boost: float = 1.0):
            ids = []
            for idx, item in enumerate(items or []):
                title = item.get("title") or item.get("name") or "context doc"
                url = item.get("url")
                snippet = item.get("chunk") or item.get("summary")
                node_id = ensure_node(
                    prefix="context",
                    title=title,
                    url=url,
                    snippet=snippet,
                    source=item.get("source"),
                    modality=item.get("modality", "text"),
                    meta=item,
                    relevance=max(0.6, relevance_boost - idx * 0.05),
                )
                ids.append(node_id)
            if len(ids) > 1:
                groups.append(ids)

        if agent_result:
            researcher_payload = agent_result.get("researcher")
            if isinstance(researcher_payload, dict):
                context = researcher_payload.get("body", {}).get("context") or []
                add_context(context, relevance_boost=1.8)
        for event in agent_events or []:
            payload = event.get("payload")
            if not isinstance(payload, dict):
                continue
            body = payload.get("body", {})
            context = body.get("context")
            if isinstance(context, list):
                add_context(context, relevance_boost=1.4)
        return groups

    citation_groups_list = citation_groups()
    for group in citation_groups_list + context_groups():
        unique_ids = list(dict.fromkeys(group))
        for a, b in combinations(unique_ids, 2):
            key = tuple(sorted((a, b)))
            edge = edges.setdefault(
                key,
                {
                    "source": a,
                    "target": b,
                    "weight": 0,
                },
            )
            edge["weight"] += 1

    reviewer_ids = role_citation_nodes.get("reviewer", [])
    researcher_ids = role_citation_nodes.get("researcher", [])
    for rid in reviewer_ids:
        for aid in researcher_ids:
            if rid == aid:
                continue
            key = tuple(sorted((rid, aid)))
            edge = edges.setdefault(
                key,
                {
                    "source": key[0],
                    "target": key[1],
                    "weight": 0,
                },
            )
            edge["weight"] += 1

    for edge in edges.values():
        edge["strength"] = min(1.0, 0.2 * edge["weight"])

    return {"nodes": list(nodes.values()), "links": list(edges.values())}


def filter_knowledge_graph(
    graph: dict,
    *,
    sources: list[str] | None = None,
    year_range: tuple[int, int] | None = None,
) -> dict:
    sources_set = set(sources or [])
    min_year, max_year = (year_range or (None, None))
    filtered_nodes = []
    allowed_ids: set[str] = set()
    for node in graph.get("nodes", []):
        if sources_set and node["source_label"] not in sources_set:
            continue
        year = node.get("year")
        if min_year is not None and year is not None and year < min_year:
            continue
        if max_year is not None and year is not None and year > max_year:
            continue
        filtered_nodes.append(node)
        allowed_ids.add(node["id"])
    filtered_links = [
        link
        for link in graph.get("links", [])
        if link["source"] in allowed_ids and link["target"] in allowed_ids
    ]
    return {"nodes": filtered_nodes, "links": filtered_links}


def display_source_carousel(
    items: list[dict],
    *,
    kind: str,
    key_prefix: str,
) -> None:
    if not items:
        return
    page_size = 5
    page_key = f"{key_prefix}_page"
    page = st.session_state.get(page_key, 0)
    max_page = max(0, (len(items) - 1) // page_size)
    page = max(0, min(page, max_page))
    st.session_state[page_key] = page

    nav_prev, nav_title, nav_next = st.columns([0.07, 0.86, 0.07])
    prev_clicked = False
    next_clicked = False
    with nav_prev:
        prev_clicked = st.button("◀", key=f"{key_prefix}_prev", disabled=page == 0)
    with nav_title:
        st.markdown(
            f"**{kind}** · Page {page + 1} of {max_page + 1} "
            f"({len(items)} total)",
        )
    with nav_next:
        next_clicked = st.button("▶", key=f"{key_prefix}_next", disabled=page >= max_page)

    if prev_clicked and page > 0:
        page -= 1
    if next_clicked and page < max_page:
        page += 1
    st.session_state[page_key] = page

    slice_items = items[page * page_size : page * page_size + page_size]
    cols = st.columns(len(slice_items) or 1)
    for idx, item in enumerate(slice_items):
        with cols[idx]:
            title = item.get("title") or "Untitled"
            url = item.get("url")
            source = item.get("source") or item.get("channel") or "Reference"
            thumbnail = item.get("meta", {}).get("thumbnail") if isinstance(item.get("meta"), dict) else item.get("thumbnailUrl")
            if thumbnail:
                st.image(thumbnail, width="stretch")
            if url:
                st.markdown(f"**[{title}]({url})**")
            else:
                st.markdown(f"**{title}**")
            st.caption(source)


def display_paper_cards(papers: list[dict]) -> None:
    st.caption("Ingested Papers")
    paper_cols = st.columns(2)
    for idx, doc in enumerate(papers):
        col = paper_cols[idx % 2]
        title = doc.get("title") or "Untitled source"
        url = doc.get("url")
        snippet = doc.get("snippet") or "No summary."
        snippet = textwrap.shorten(snippet, width=180, placeholder=" …")
        source = doc.get("source") or "reference"
        with col.container():
            st.info(source)
            if url:
                st.markdown(f"**[{title}]({url})**")
            else:
                st.markdown(f"**{title}**")
            st.caption(snippet)


if "session_id" not in st.session_state:
    st.session_state.session_id = None

def get_role_provider_meta(role_key: str) -> tuple[str, str]:
    assignments = st.session_state.get("role_assignments", DEFAULT_ROLE_ASSIGNMENTS)
    default_choice = DEFAULT_ROLE_ASSIGNMENTS.get(role_key, "openai_compat")
    preset_choice = assignments.get(role_key, default_choice)
    preset = ROLE_PRESETS.get(preset_choice, ROLE_PRESETS["openai_compat"])
    return preset.get("provider", "openai_compat"), preset.get("label", preset_choice)

with st.sidebar:
    st.subheader("Role Routing")
    backend_display = BACKEND_URL
    st.caption(f"Backend: {backend_display}")
    st.markdown("#### Assign Providers")
    disabled_assign = st.session_state.role_locked

    provider_options = list(ROLE_PRESETS.keys())

    for role_key in ["researcher", "reviewer", "synthesizer", "verifier"]:
        default_choice = st.session_state.role_assignments.get(role_key, "openai_compat")
        if default_choice not in provider_options:
            default_choice = "openai_compat"
        selection = st.selectbox(
            f"{role_key.capitalize()} provider",
            provider_options,
            index=provider_options.index(default_choice),
            disabled=disabled_assign,
            key=f"assign_{role_key}",
        )
        if not disabled_assign:
            st.session_state.role_assignments[role_key] = selection
    if disabled_assign:
        st.caption("Role assignments locked after running agents.")


DEFAULT_TIMEOUT = httpx.Timeout(120.0)


def post(path: str, payload: dict) -> dict:
    url = f"{BACKEND_URL}{path}"
    with httpx.Client(timeout=DEFAULT_TIMEOUT) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


def get(path: str, params: dict) -> dict:
    url = f"{BACKEND_URL}{path}"
    with httpx.Client(timeout=DEFAULT_TIMEOUT) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        return resp.json()


def render_knowledge_map(graph: dict) -> None:
    nodes = graph.get("nodes", [])
    links = graph.get("links", [])
    if not nodes:
        st.info("No knowledge sources available yet.")
        return

    # Radial layout grouped by source label
    source_groups: dict[str, list[dict]] = defaultdict(list)
    for node in nodes:
        source_groups[node.get("source_label", "Other")].append(node)

    source_order = sorted(source_groups.keys())
    positions: dict[str, tuple[float, float]] = {}
    max_radius = 220
    radius_step = max_radius / max(1, len(source_order))

    for idx, label in enumerate(source_order):
        group = source_groups[label]
        radius = radius_step * (idx + 1)
        for n_idx, node in enumerate(group):
            angle = (2 * math.pi * n_idx) / max(1, len(group))
            x = radius * math.cos(angle)
            y = radius * math.sin(angle)
            positions[node["id"]] = (x, y)

    # Build edge traces
    edge_x = []
    edge_y = []
    for link in links:
        src_id = link.get("source")
        tgt_id = link.get("target")
        if isinstance(src_id, dict):
            src_id = src_id.get("id")
        if isinstance(tgt_id, dict):
            tgt_id = tgt_id.get("id")
        if src_id not in positions or tgt_id not in positions:
            continue
        sx, sy = positions[src_id]
        tx, ty = positions[tgt_id]
        edge_x.extend([sx, tx, None])
        edge_y.extend([sy, ty, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1, color="#64748b"),
        hoverinfo="none",
        mode="lines",
    )

    node_traces = []
    for label in source_order:
        group = source_groups[label]
        x_vals = []
        y_vals = []
        texts = []
        colors = []
        sizes = []
        for node in group:
            x, y = positions[node["id"]]
            x_vals.append(x)
            y_vals.append(y)
            snippet = node.get("snippet") or ""
            hover = (
                f"<b>{node.get('title','Source')}</b><br>"
                f"{label} · {node.get('modality','')}"
                f"{' · ' + str(node.get('year')) if node.get('year') else ''}<br>"
                f"{snippet[:180] + '…' if len(snippet) > 180 else snippet}"
            )
            texts.append(hover)
            colors.append(node.get("color") or "#a855f7")
            sizes.append(max(10, min(node.get("size", 14), 28)))
        node_traces.append(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="markers",
                marker=dict(color=colors, size=sizes, line=dict(color="#0f172a", width=2)),
                hoverinfo="text",
                hovertext=texts,
                name=label,
            )
        )

    fig = go.Figure(data=[edge_trace, *node_traces])
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=10, b=10),
        height=520,
        paper_bgcolor="#020617",
        plot_bgcolor="#020617",
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


col1, col2 = st.columns(2)
with col1:
    topic = st.text_input("Research Topic", placeholder="robotic swarm exploration")
with col2:
    st.text_input("Active Session", value=st.session_state.session_id or "", disabled=True)

col_ingest, col_run = st.columns(2)

with col_ingest:
    ingest_clicked = st.button("Ingest", width="stretch")

with col_run:
    agents_clicked = st.button("Run Agents", width="stretch")

status_placeholder = st.container()

if ingest_clicked:
    if not topic:
        st.error("Enter a topic first")
    else:
        try:
            live_placeholder = status_placeholder.empty()
            with st.spinner("Ingesting sources..."):
                result, events, run_id = execute_with_stream(
                    "/ingest", {"topic": topic}, live_placeholder
                )
            live_placeholder.empty()
            st.session_state.ingest_events = events
            doc_preview = result.get("documents_preview", []) or []
            video_preview = result.get("videos_preview", []) or []
            st.session_state.ingested_docs = doc_preview
            st.session_state.ingested_videos = video_preview
            doc_count = result.get("document_count") or len(doc_preview)
            st.success(f"Stored {doc_count} documents (run {run_id})")
            with st.expander("Ingestion Debug", expanded=False):
                st.write(
                    {
                        "document_count": doc_count,
                        "documents_preview": doc_preview,
                        "videos_preview": video_preview,
                        "events": events[-3:],
                    }
                )
        except Exception as exc:
            st.error(f"Ingestion failed: {exc}")

if agents_clicked:
    if not topic:
        st.error("Enter a topic first")
    else:
        try:
            payload = {
                "topic": topic,
                "session_id": st.session_state.session_id,
            }
            assignments_payload = {
                role: ROLE_PRESETS.get(choice, ROLE_PRESETS["openai_compat"])
                for role, choice in st.session_state.role_assignments.items()
            }
            payload["role_assignments"] = assignments_payload
            live_placeholder = status_placeholder.empty()
            with st.spinner("Running agents..."):
                result, agent_events, run_id = execute_with_stream(
                    "/agents/run", payload, live_placeholder
                )
            st.session_state.session_id = result["session_id"]
            st.session_state.agent_result = result
            st.session_state.agent_events = agent_events
            st.session_state.role_locked = True
            st.success(
                f"Agents completed session {st.session_state.session_id} (run {run_id})"
            )
        except Exception as exc:
            st.error(f"Agent workflow failed: {exc}")
        finally:
            live_placeholder.empty()

if st.session_state.ingest_events:
    st.markdown("### Ingestion Timeline")
    st.markdown(
        render_event_timeline(st.session_state.ingest_events),
        unsafe_allow_html=True,
    )

papers = st.session_state.ingested_docs or []
videos = st.session_state.ingested_videos or []
agent_refs = collect_agent_citations(st.session_state.agent_result)
if not agent_refs:
    agent_refs = collect_event_citations(st.session_state.agent_events)
knowledge_graph = build_knowledge_graph_data(
    papers,
    videos,
    st.session_state.agent_result,
    st.session_state.agent_events,
)
if not knowledge_graph.get("nodes"):
    knowledge_graph = {"nodes": [], "links": []}

if st.session_state.agent_result:
    st.markdown("### Agent Outputs")
    roles = ["Researcher", "Reviewer", "Synthesizer", "Verifier"]
    tab_labels = []
    provider_meta: Dict[str, tuple[str, str]] = {}
    for role in roles:
        role_key = role.lower()
        provider, provider_label = get_role_provider_meta(role_key)
        provider_meta[role_key] = (provider, provider_label)
        logo_b64 = MODEL_LOGOS.get(provider)
        if logo_b64:
            tab_labels.append(f"![](data:image/svg+xml;base64,{logo_b64}) {role}")
        else:
            tab_labels.append(role)
    agent_tabs = st.tabs(tab_labels)
    for tab, role in zip(agent_tabs, roles):
        role_key = role.lower()
        provider, provider_label = provider_meta.get(role_key, ("", ""))
        logo_b64 = MODEL_LOGOS.get(provider)
        with tab:
            display_agent_box(
                role,
                st.session_state.agent_result.get(role_key),
            )

visible_insights: List[Dict[str, Any]] = []

if st.session_state.session_id:
    st.markdown("### Collective Insight Report")
    try:
        report = get("/report", {"session_id": st.session_state.session_id})
        st.session_state.report_data = report
        insights = report.get("insights", [])
        if insights:
            sorted_insights = sorted(
                insights,
                key=lambda item: item.get("created_at") or "",
                reverse=True,
            )
            visible_insights = sorted_insights[:1]
            for insight in visible_insights:
                meta = insight.get("payload", {})
                st.subheader(meta.get("topic", "Insight"))
                if meta.get("synthesis"):
                    st.write(meta.get("synthesis"))
                if meta.get("verification"):
                    st.caption(meta.get("verification"))
                citations = meta.get("citations") or []
                if citations:
                    st.caption("Citations")
                    for citation in citations:
                        title = citation.get("title") or "source"
                        url = citation.get("source") or citation.get("url") or ""
                        if url:
                            st.markdown(f"- [{title}]({url})")
                        else:
                            st.markdown(f"- {title}")
        else:
            st.info("No insights yet for this run.")
    except Exception as exc:
        st.warning(f"Report unavailable: {exc}")
else:
    st.info("Run agents to see reports and traces.")

st.markdown("### References")
if papers or videos or agent_refs:
    if papers:
        display_paper_cards(papers)
    if videos:
        display_source_carousel(videos, kind="Videos & Talks", key_prefix="videos")
    if agent_refs:
        st.caption("Agent Citations")
        for ref in agent_refs:
            title = ref.get("title", "reference")
            url = ref.get("url", "")
            if url:
                st.markdown(f"- [{title}]({url})")
            else:
                st.markdown(f"- {title}")
else:
    st.info(
        "No references yet. Run ingestion or the agent pipeline to populate this section."
    )

st.markdown("### Knowledge Source Map")
if not knowledge_graph["nodes"]:
    st.info("Ingest sources and run agents to populate the knowledge map.")
else:
    source_labels = sorted(
        {node["source_label"] for node in knowledge_graph["nodes"]}
    )
    default_sources = source_labels.copy()
    selected_sources = st.multiselect(
        "Sources",
        source_labels,
        default=default_sources,
        key="knowledge_sources",
    )
    years = [node["year"] for node in knowledge_graph["nodes"] if node.get("year")]
    year_range = None
    if years:
        min_year, max_year = min(years), max(years)
        year_range = st.slider(
            "Publication year",
            min_year,
            max_year,
            (min_year, max_year),
            key="knowledge_year",
        )
    filtered_graph = filter_knowledge_graph(
        knowledge_graph,
        sources=selected_sources or default_sources,
        year_range=year_range,
    )
    if not filtered_graph["nodes"]:
        st.info("No sources match the current filters.")
    else:
        render_knowledge_map(filtered_graph)

if st.session_state.session_id:
    pdf_bytes = build_pdf_report(
        topic,
        st.session_state.agent_result,
        papers,
        videos,
        agent_refs,
        visible_insights,
    )
    st.download_button(
        "Download PDF Report",
        data=pdf_bytes,
        file_name=f"research_{st.session_state.session_id}.pdf",
        mime="application/pdf",
    )
