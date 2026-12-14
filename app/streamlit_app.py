"""Phase 10: PhishShield Dark Cybersecurity Streamlit Web Application."""

import base64
from datetime import datetime
import html
import io
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import FIGURES_DIR, MODELS_DIR, SCAN_HISTORY_PATH
from src.explainability import build_shap_explainer, explain_single_url
from src.predict import load_artifacts

FLOWING_MENU_DIR = Path(__file__).resolve().parent / "components" / "flowing_menu"
JELLY_RADIO_DIR = Path(__file__).resolve().parent / "components" / "jelly_radio"
SPECULAR_BUTTON_DIR = Path(__file__).resolve().parent / "components" / "specular_button"
PROMPT_BAR_DIR = Path(__file__).resolve().parent / "components" / "prompt_bar"
TEXT_MORPH_DIR = Path(__file__).resolve().parent / "components" / "text_morph_input"
VELARIS_BG_DIR = Path(__file__).resolve().parent / "components" / "velaris_bg"
SWIPE_ROW_DIR = Path(__file__).resolve().parent / "components" / "swipe_row"
NOTICE_POPUP_DIR = Path(__file__).resolve().parent / "components" / "notice_popup"
flowing_menu_component = components.declare_component("flowing_menu", path=str(FLOWING_MENU_DIR))
jelly_radio_component = components.declare_component("jelly_radio", path=str(JELLY_RADIO_DIR))
specular_button_component = components.declare_component("specular_button", path=str(SPECULAR_BUTTON_DIR))
prompt_bar_component = components.declare_component("prompt_bar", path=str(PROMPT_BAR_DIR))
text_morph_component = components.declare_component("text_morph_input", path=str(TEXT_MORPH_DIR))
velaris_bg_component = components.declare_component("velaris_bg", path=str(VELARIS_BG_DIR))
swipe_row_component = components.declare_component("swipe_row", path=str(SWIPE_ROW_DIR))
notice_popup_component = components.declare_component("notice_popup", path=str(NOTICE_POPUP_DIR))


def render_notice_popup(title: str, message_html: str, key: str, tone: str = "info") -> None:
    """Render a clickable ImportantBookIcon pill that reveals the note/warning message."""
    notice_popup_component(
        title=title,
        message_html=message_html,
        tone=tone,
        key=key,
    )


def run_text_morph_input(placeholder: str, key: str) -> str | None:
    """Render Text Morph URL input and return submitted URL once per timestamp."""
    result = text_morph_component(placeholder=placeholder, key=key)
    if isinstance(result, dict) and "url" in result:
        ts_key = f"_tm_ts_{key}"
        if result.get("ts") != st.session_state.get(ts_key):
            st.session_state[ts_key] = result.get("ts")
            return str(result["url"])
    return None


def run_prompt_bar(placeholder: str, key: str) -> str | None:
    """Render PromptBar and return the submitted URL once per unique submit timestamp."""
    result = prompt_bar_component(placeholder=placeholder, key=key)
    if isinstance(result, dict) and "url" in result:
        ts_key = f"_prompt_ts_{key}"
        if result.get("ts") != st.session_state.get(ts_key):
            st.session_state[ts_key] = result.get("ts")
            return str(result["url"])
    return None


def run_swipe_row_table(
    columns: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    key: str,
    action_label: str = "Delete",
    action_color: str = "#e5484d",
    emit_commit: bool = False,
) -> dict[str, Any] | None:
    """Render a SwipeRow table and return committed action info once per timestamp."""
    result = swipe_row_component(
        columns=columns,
        rows=rows,
        action_label=action_label,
        action_color=action_color,
        emit_commit=emit_commit,
        key=key,
    )
    if isinstance(result, dict) and "action" in result:
        ts_key = f"_swipe_ts_{key}"
        if result.get("ts") != st.session_state.get(ts_key):
            st.session_state[ts_key] = result.get("ts")
            return result
    return None


def run_specular_button(label: str, key: str) -> bool:
    """Render SpecularButton and return True once per unique click timestamp."""
    result = specular_button_component(label=label, key=key)
    if isinstance(result, dict) and result.get("clicked"):
        ts_key = f"_spec_ts_{key}"
        if result.get("ts") != st.session_state.get(ts_key):
            st.session_state[ts_key] = result.get("ts")
            return True
    return False


def run_jelly_radio(
    items: list[dict[str, str] | str],
    key: str,
    active_value: str | None = None,
    size: str = "md",
    justify: str = "center",
    retrigger_active: bool = False,
) -> str | None:
    """Render JellyRadio and return the clicked value once per unique click timestamp."""
    result = jelly_radio_component(
        items=items,
        active_value=active_value,
        size=size,
        justify=justify,
        retrigger_active=retrigger_active,
        key=key,
    )
    if isinstance(result, dict) and "value" in result:
        ts_key = f"_jelly_ts_{key}"
        if result.get("ts") != st.session_state.get(ts_key):
            st.session_state[ts_key] = result.get("ts")
            return str(result["value"])
    return None

MENU_ITEMS = [
    {"text": "Dashboard", "accent": "#0ea5e9"},
    {"text": "URL Scanner", "accent": "#22c55e"},
    {"text": "Model Performance", "accent": "#a855f7"},
    {"text": "Explainability", "accent": "#f59e0b"},
    {"text": "Scan History", "accent": "#ec4899"},
]

HISTORY_COLUMNS = [
    "timestamp",
    "url",
    "normalized_url",
    "prediction",
    "risk_score",
    "risk_band",
    "phishing_probability",
]


st.set_page_config(
    page_title="PhishShield | ML Phishing URL Detector",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_cyber_css() -> None:
    """Apply pure black base with transparent view layers so LightRays shines behind."""
    st.markdown(
        """
        <style>
        html, body {
            background-color: #000000 !important;
            color: #ffffff;
            font-family: "Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-variant-numeric: lining-nums tabular-nums !important;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stMain"] {
            background: transparent !important;
            color: #ffffff;
            position: relative;
            z-index: 1;
            font-family: "Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-variant-numeric: lining-nums tabular-nums !important;
        }
        .stApp *, [data-testid="stMetricValue"], [data-testid="stMetricValue"] *,
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {
            font-family: "Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-variant-numeric: lining-nums tabular-nums !important;
        }
        iframe[title*="velaris_bg"] {
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            display: block;
        }
        [data-testid="stElementContainer"]:has(iframe[title*="velaris_bg"]) {
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }
        section[data-testid="stSidebar"], button[data-testid="collapsedControl"] {
            display: none !important;
        }
        .cyber-card {
            background: rgba(10, 10, 10, 0.72);
            backdrop-filter: blur(8px);
            border: 1px solid #222222;
            border-radius: 12px;
            padding: 1rem 1.25rem;
            margin-bottom: 0.75rem;
        }
        .cyber-banner {
            background: rgba(10, 10, 10, 0.72);
            backdrop-filter: blur(8px);
            border: 1px solid #262626;
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            margin-bottom: 1.1rem;
        }
        .risk-bar-bg {
            width: 100%;
            height: 18px;
            background: #171717;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.5rem 0;
        }
        .risk-bar-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.3s ease;
        }
        .badge {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
            margin: 0.15rem 0.35rem 0.15rem 0;
        }
        .badge-low { background: rgba(34,197,94,0.16); color: #4ade80; border: 1px solid #22c55e; }
        .badge-med { background: rgba(245,158,11,0.16); color: #fbbf24; border: 1px solid #f59e0b; }
        .badge-high { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid #ef4444; }
        .badge-neutral { background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid #0284c7; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_model_and_explainer() -> tuple[Any, dict[str, Any], Any, str]:
    """Load the serialized model pipeline, metadata, and SHAP explainer once."""
    model, metadata = load_artifacts()
    explainer, explainer_name = build_shap_explainer(model)
    return model, metadata, explainer, explainer_name


@st.cache_data
def load_metrics() -> dict[str, Any]:
    """Read real evaluation metrics from models/metrics.json."""
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"metrics.json not found at {metrics_path}")
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_history_file() -> None:
    """Create app/scan_history.csv with headers if it does not exist yet."""
    SCAN_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not SCAN_HISTORY_PATH.exists():
        pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(SCAN_HISTORY_PATH, index=False)


def load_scan_history() -> pd.DataFrame:
    """Load scan history sorted newest-first with original CSV row_id."""
    ensure_history_file()
    df = pd.read_csv(SCAN_HISTORY_PATH)
    if df.empty:
        return pd.DataFrame(columns=HISTORY_COLUMNS + ["row_id"])
    df = df.copy()
    df["row_id"] = df.index
    return df.iloc[::-1].reset_index(drop=True)


def delete_scan_history_row(row_id: int) -> None:
    """Delete a single scan row by its original CSV index."""
    ensure_history_file()
    df = pd.read_csv(SCAN_HISTORY_PATH)
    if 0 <= row_id < len(df):
        df = df.drop(index=row_id).reset_index(drop=True)
        df.to_csv(SCAN_HISTORY_PATH, index=False)


def append_scan_history(prediction: dict[str, Any]) -> None:
    """Append one completed scan record to app/scan_history.csv."""
    ensure_history_file()
    row = pd.DataFrame(
        [
            {
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "url": prediction["input_url"],
                "normalized_url": prediction["normalized_url"],
                "prediction": prediction["prediction"],
                "risk_score": prediction["risk_score"],
                "risk_band": prediction["risk_band"],
                "phishing_probability": prediction["phishing_probability"],
            }
        ]
    )
    row.to_csv(SCAN_HISTORY_PATH, mode="a", header=False, index=False)


def clear_scan_history() -> None:
    """Reset scan_history.csv to an empty table with headers."""
    pd.DataFrame(columns=HISTORY_COLUMNS).to_csv(SCAN_HISTORY_PATH, index=False)


def get_risk_color(band: str) -> tuple[str, str]:
    """Return hex bar color and CSS badge class for Low / Medium / High risk bands."""
    if band == "Low":
        return "#22c55e", "badge-low"
    if band == "Medium":
        return "#f59e0b", "badge-med"
    return "#ef4444", "badge-high"


def get_suspicious_indicators(features: dict[str, int]) -> list[tuple[str, bool]]:
    """Build human-readable lexical risk indicators from extracted features."""
    return [
        ("Missing HTTPS (uses HTTP)", features.get("has_https", 1) == 0),
        (
            f"Suspicious Keywords ({features.get('suspicious_keyword_count', 0)})",
            features.get("suspicious_keyword_count", 0) > 0,
        ),
        ("IP or Long Hex/Digit Token", features.get("ip", 0) == 1),
        ("URL Shortener Domain", features.get("is_shortener", 0) == 1),
        (
            f"Multiple Subdomains ({features.get('nb_subdomains', 0)})",
            features.get("nb_subdomains", 0) >= 2,
        ),
        (
            f"Long URL ({features.get('length_url', 0)} chars)",
            features.get("length_url", 0) >= 75,
        ),
        ("Contains '@' Symbol", features.get("nb_at", 0) > 0),
        (
            f"Query Parameters ('?'={features.get('nb_qm', 0)}, '&'={features.get('nb_and', 0)})",
            features.get("nb_qm", 0) > 0 or features.get("nb_and", 0) > 0,
        ),
        ("Path Contains '//' Redirect", features.get("has_double_slash_in_path", 0) == 1),
    ]


def build_shap_chart_data_uri(contributions: list[dict[str, Any]], top_n: int = 10) -> str:
    """Render top per-URL SHAP contributions to an offline PNG base64 data URI."""
    top_items = contributions[:top_n][::-1]
    labels = [f"{item['feature']} = {item['value']}" for item in top_items]
    values = [item["shap_value"] for item in top_items]
    colors = ["#dc2626" if v > 0 else "#16a34a" for v in values]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.barh(labels, values, color=colors)
    ax.axvline(0.0, color="#64748b", linewidth=1)
    ax.set_title("Per-URL Feature Impact (SHAP Values)", color="#0f172a", fontsize=14, fontweight="bold")
    ax.set_xlabel("SHAP Contribution (+ Increases Phishing Risk, - Decreases Risk)", color="#334155", fontsize=11.5)
    ax.tick_params(colors="#0f172a", labelsize=11)
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220)
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def build_opening_html() -> str:
    """Return self-contained HTML/WebGL2 implementing WarpText intro -> ShinyText loop."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background: transparent;
    overflow: hidden;
    font-family: "Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: lining-nums tabular-nums;
    color: #e2e8f0;
  }
  .stage {
    position: relative;
    width: 100%;
    height: 380px;
    display: flex;
    align-items: center;
    justify-content: center;
    user-select: none;
  }
  .warp-layer {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    transition: opacity 0.35s ease;
    opacity: 1;
  }
  .warp-layer.fade-out {
    opacity: 0;
    pointer-events: none;
  }
  .warp-layer canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
  }
  .shiny-layer {
    position: absolute;
    inset: 0;
    display: flex;
    align-items: center;
    justify-content: center;
    opacity: 0;
    transition: opacity 0.45s ease 0.25s;
    pointer-events: none;
  }
  .shiny-layer.active {
    opacity: 1;
    pointer-events: auto;
  }
  .shiny-text {
    position: relative;
    display: inline-block;
    font-size: clamp(4rem, 15vw, 185px);
    font-weight: 800;
    letter-spacing: -0.06em;
    line-height: 1;
    background-repeat: no-repeat;
    background-size: 100% 100%;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
  }
</style>
</head>
<body>
<div class="stage" id="stage">
  <div class="warp-layer" id="warpLayer" role="img" aria-label="PhishShield"></div>
  <div class="shiny-layer" id="shinyLayer">
    <span class="shiny-text" id="shinyText">PhishShield</span>
  </div>
</div>

<script>
(() => {
  const TEXT = "PhishShield";
  const INTRO_MS = 1600;
  const TRANSITION_AT_MS = 2100;
  const RIPPLE_LIFE = 1.6;
  const MAX_CLICKS = 4;

  const WARP_PROPS = {
    text: TEXT,
    color: "#e2e8f0",
    warpStrength: 0.08,
    warpScale: 1.7,
    speed: 0.55,
    lens: 0, // bulge: 0, pinch: 1, swirl: 2
    pointerInfluence: 0.42,
    pointerStrength: 0.38,
    refraction: 0.018,
    chromatic: 0.35,
    idleDrift: 0.2,
    ripple: 1,
    clickRipple: true,
    intro: true,
    fontSize: 185,
    fontWeight: 800,
    letterSpacing: -0.04,
    lineHeight: 0.95
  };

  const SHINY_PROPS = {
    color: "#b5b5b5",
    shineColor: "#ffffff",
    speed: 2,
    shineWidth: 40,
    softness: 0.8,
    delay: 0,
    angle: 120,
    bands: 1,
    sign: -1 // direction: "left"
  };

  const warpLayer = document.getElementById("warpLayer");
  const shinyLayer = document.getElementById("shinyLayer");
  const shinyEl = document.getElementById("shinyText");

  const smooth = v => v * v * (3 - 2 * v);

  // ---------------- SHINY TEXT ENGINE ----------------
  function startShinyText() {
    const FALLOFF = [0, 0.2, 0.4, 0.6, 0.8, 1];
    const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
    const easeSmooth = t => 0.5 - Math.cos(Math.PI * t) / 2;

    const parseColor = value => {
      const ctx = document.createElement("canvas").getContext("2d");
      ctx.fillStyle = "#000000";
      ctx.fillStyle = value;
      const r = String(ctx.fillStyle);
      if (r.startsWith("#")) {
        return [1, 3, 5].map(i => parseInt(r.slice(i, i + 2), 16)).concat(1);
      }
      const p = r.match(/[\\d.]+/g);
      return p ? [Number(p[0]), Number(p[1]), Number(p[2]), p.length > 3 ? Number(p[3]) : 1] : [181, 181, 181, 1];
    };

    const blend = (from, to, amount) => {
      const ch = (a, b) => Math.round(Math.pow(Math.pow(a / 255, 2.2) * (1 - amount) + Math.pow(b / 255, 2.2) * amount, 1 / 2.2) * 255);
      return `rgba(${ch(from[0], to[0])}, ${ch(from[1], to[1])}, ${ch(from[2], to[2])}, 1)`;
    };

    const base = parseColor(SHINY_PROPS.color);
    const shine = parseColor(SHINY_PROPS.shineColor);
    const extent = () => SHINY_PROPS.shineWidth / 2 + (SHINY_PROPS.bands - 1) * SHINY_PROPS.shineWidth * 1.3 + 2;
    const entry = () => (SHINY_PROPS.sign > 0 ? -extent() : 100 + extent());
    const exit = () => (SHINY_PROPS.sign > 0 ? 100 + extent() : -extent());

    const gradient = pos => {
      const half = SHINY_PROPS.shineWidth / 2;
      const core = half * (1 - SHINY_PROPS.softness);
      const fade = half - core;
      const stops = [];
      for (const side of [-1, 1]) {
        for (const f of FALLOFF) {
          const at = pos + side * (core + fade * (1 - f));
          const amount = f * f * (3 - 2 * f);
          stops.push([at, amount]);
        }
      }
      stops.sort((a, b) => a[0] - b[0]);
      const list = stops.map(([at, amount]) => `${blend(base, shine, amount)} ${at.toFixed(2)}%`);
      return `linear-gradient(${SHINY_PROPS.angle}deg, ${blend(base, shine, 0)} 0%, ${list.join(", ")}, ${blend(base, shine, 0)} 100%)`;
    };

    const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
    if (reduceMotion) {
      shinyEl.style.backgroundImage = `linear-gradient(${SHINY_PROPS.color}, ${SHINY_PROPS.color})`;
      return;
    }

    let sweepStart = performance.now();
    const from = entry();
    const to = exit();
    const duration = SHINY_PROPS.speed * 1000;

    function tick(now) {
      const t = clamp((now - sweepStart) / duration, 0, 1);
      const pos = from + (to - from) * easeSmooth(t);
      shinyEl.style.backgroundImage = gradient(pos);
      if (t >= 1) sweepStart = now + SHINY_PROPS.delay * 1000;
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  // ---------------- WARP TEXT WEBGL2 ENGINE ----------------
  const vertexSrc = `#version 300 es
  in vec2 position;
  in vec2 uv;
  out vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = vec4(position, 0.0, 1.0);
  }`;

  const fragmentSrc = `#version 300 es
  precision highp float;
  uniform sampler2D uTextTexture;
  uniform vec2 uResolution;
  uniform vec2 uPointer;
  uniform float uPointerActive;
  uniform float uTime;
  uniform float uWarpStrength;
  uniform float uWarpScale;
  uniform float uSpeed;
  uniform float uPointerInfluence;
  uniform float uPointerStrength;
  uniform float uRefraction;
  uniform float uChromatic;
  uniform float uRipple;
  uniform float uMotion;
  uniform float uLens;
  uniform float uIntro;
  uniform float uReveal;
  uniform float uBackdrop;
  uniform vec4 uClicks[4];
  in vec2 vUv;
  out vec4 fragColor;

  float hash(vec2 p) {
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
  }
  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), u.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
  }
  float fbm(vec2 p) {
    float value = 0.0;
    float amplitude = 0.5;
    for (int i = 0; i < 4; i++) {
      value += amplitude * noise(p);
      p *= 2.02;
      amplitude *= 0.5;
    }
    return value;
  }
  vec4 sampleText(vec2 uv) {
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return vec4(0.0);
    return texture(uTextTexture, uv);
  }
  void main() {
    vec2 uv = vUv;
    float aspect = uResolution.x / max(uResolution.y, 1.0);
    float time = uTime * uSpeed;
    float scale = max(uWarpScale, 0.001);

    vec2 drift = vec2(time * 0.055, -time * 0.045);
    float n1 = fbm(uv * scale * 3.1 + drift);
    float n2 = fbm((uv + 19.17) * scale * 3.4 - drift.yx);
    vec2 ambient = (vec2(n1, n2) - 0.5) * (uWarpStrength * 0.045 * uMotion + uIntro * 0.18);

    vec2 pointerDelta = uv - uPointer;
    vec2 aspectDelta = vec2(pointerDelta.x * aspect, pointerDelta.y);
    float dist = length(aspectDelta);
    float radius = max(uPointerInfluence, 0.001);
    float t = clamp(dist / radius, 0.0, 1.0);
    float lens = smoothstep(radius, 0.0, dist) * uPointerActive;
    float bulge = t * (1.0 - t) * (1.0 - t) * 6.75 * uPointerActive;
    vec2 dir = dist > 0.0001 ? vec2(aspectDelta.x / aspect, aspectDelta.y) / dist : vec2(0.0);

    float rippleWave = sin(dist * 28.0 - time * 4.2) * 0.5 + 0.5;
    float rippleRing = (rippleWave - 0.5) * uRipple;
    vec2 pointerWarp = dir * rippleRing * bulge * uPointerStrength * 0.016;
    float side = uLens > 0.5 ? -1.0 : 1.0;
    pointerWarp -= dir * side * bulge * uPointerStrength * 0.045;

    vec2 shock = vec2(0.0);
    float shockLight = 0.0;
    for (int i = 0; i < 4; i++) {
      vec4 click = uClicks[i];
      if (click.w <= 0.0) continue;
      vec2 clickDelta = uv - click.xy;
      vec2 clickAspect = vec2(clickDelta.x * aspect, clickDelta.y);
      float clickDist = length(clickAspect);
      float age = click.z;
      float offset = (clickDist - age * 0.9) / (0.06 + age * 0.06);
      float fade = 1.0 - smoothstep(0.0, 1.6, age);
      float energy = exp(-offset * offset) * fade * smoothstep(0.0, 0.08, age) * click.w;
      vec2 clickDir = clickDist > 0.0001 ? vec2(clickAspect.x / aspect, clickAspect.y) / clickDist : vec2(0.0);
      shock -= clickDir * offset * energy * 0.09;
      shockLight += energy;
    }

    vec2 bend = pointerWarp + shock;
    vec2 rest = uv + ambient;
    vec2 splitDir = ambient + bend;
    float splitLen = length(splitDir);
    splitDir = splitLen > 0.00001 ? splitDir / splitLen : vec2(0.7071, 0.7071);
    vec2 split = splitDir * uRefraction * 0.16 * (0.35 + lens * 1.65 + uIntro * 3.0);
    float dispersion = uChromatic * 0.5;

    vec3 ink = vec3(0.0);
    vec3 cover = vec3(0.0);
    vec3 weight = vec3(0.0);
    for (int i = 0; i < 7; i++) {
      float k = 1.0 - float(i) / 3.0;
      vec4 tap = sampleText(rest + bend * (1.0 + dispersion * k) + split * k);
      vec3 band = vec3(max(k, 0.0), 1.0 - abs(k), max(-k, 0.0));
      ink += tap.rgb * band;
      cover += tap.a * band;
      weight += band;
    }
    ink /= weight;
    cover /= weight;
    float a = max(max(cover.r, cover.g), cover.b);
    vec3 color = ink + (a - cover) * uBackdrop;
    color = min(color + (lens + shockLight * 0.5) * cover.g * 0.055, vec3(a));
    fragColor = vec4(color, a) * uReveal;
  }`;

  function buildTextCanvas(width, height, dpr) {
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.floor(width * dpr));
    c.height = Math.max(1, Math.floor(height * dpr));
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    let fontSizePx = Math.min(WARP_PROPS.fontSize, Math.max(64, width * 0.17));
    let letterSpacing = fontSizePx * WARP_PROPS.letterSpacing;
    const fontFamily = '"Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif';
    const applyFont = () => { ctx.font = `${WARP_PROPS.fontWeight} ${fontSizePx}px ${fontFamily}`; };
    applyFont();

    const measure = () => {
      const chars = Array.from(TEXT);
      return chars.reduce((w, ch) => w + ctx.measureText(ch).width, 0) + Math.max(0, chars.length - 1) * letterSpacing;
    };

    const fit = Math.min(1, (width * 0.92) / Math.max(measure(), 1));
    if (fit < 1) {
      fontSizePx *= fit;
      letterSpacing *= fit;
      applyFont();
    }

    // Match ShinyText typography pixel-for-pixel with WarpText
    shinyEl.style.fontSize = `${fontSizePx}px`;
    shinyEl.style.letterSpacing = `${letterSpacing}px`;

    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
    ctx.fillStyle = WARP_PROPS.color;
    const textMetrics = ctx.measureText(TEXT);
    const ascent = textMetrics.actualBoundingBoxAscent || fontSizePx * 0.72;
    const descent = textMetrics.actualBoundingBoxDescent || fontSizePx * 0.18;
    const drawY = height / 2 + (ascent - descent) / 2;
    let cursor = width / 2 - measure() / 2;
    const chars = Array.from(TEXT);
    chars.forEach((ch, idx) => {
      ctx.fillText(ch, cursor, drawY);
      cursor += ctx.measureText(ch).width + (idx === chars.length - 1 ? 0 : letterSpacing);
    });
    return c;
  }

  function transitionToShiny() {
    warpLayer.classList.add("fade-out");
    shinyLayer.classList.add("active");
    startShinyText();
  }

  const canvas = document.createElement("canvas");
  warpLayer.appendChild(canvas);
  const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: true });

  if (!gl) {
    transitionToShiny();
    return;
  }

  const compile = (type, src) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    return sh;
  };
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, vertexSrc));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, fragmentSrc));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    transitionToShiny();
    return;
  }
  gl.useProgram(prog);

  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const posLoc = gl.getAttribLocation(prog, "position");
  gl.enableVertexAttribArray(posLoc);
  gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

  const uvBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 2, 0, 0, 2]), gl.STATIC_DRAW);
  const uvLoc = gl.getAttribLocation(prog, "uv");
  gl.enableVertexAttribArray(uvLoc);
  gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 0, 0);

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 0);

  const uLoc = name => gl.getUniformLocation(prog, name);
  const pointer = { x: 0.5, y: 0.5, tx: 0.5, ty: 0.5, active: 0, activeTarget: 0 };
  const clicks = new Float32Array(MAX_CLICKS * 4);
  let clickSlot = 0;

  const resize = () => {
    const rect = warpLayer.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.floor(rect.width * dpr);
    canvas.height = Math.floor(rect.height * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);

    const textCanvas = buildTextCanvas(rect.width, rect.height, dpr);
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, textCanvas);
  };

  canvas.addEventListener("pointermove", e => {
    const rect = canvas.getBoundingClientRect();
    pointer.tx = (e.clientX - rect.left) / rect.width;
    pointer.ty = 1 - (e.clientY - rect.top) / rect.height;
    pointer.activeTarget = 1;
  });
  canvas.addEventListener("pointerleave", () => { pointer.activeTarget = 0; });
  canvas.addEventListener("pointerdown", e => {
    const rect = canvas.getBoundingClientRect();
    const base = clickSlot * 4;
    clickSlot = (clickSlot + 1) % MAX_CLICKS;
    clicks[base] = (e.clientX - rect.left) / rect.width;
    clicks[base + 1] = 1 - (e.clientY - rect.top) / rect.height;
    clicks[base + 2] = 0;
    clicks[base + 3] = 1;
  });

  window.addEventListener("resize", resize);
  resize();

  const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  let introProgress = reduceMotion ? 1 : 0;
  let lastFrame = 0;
  let switched = false;
  const startTime = performance.now();

  function loop(now) {
    const elapsedMs = now - startTime;
    const elapsed = elapsedMs * 0.001;
    const delta = lastFrame ? Math.min(now - lastFrame, 50) : 16;
    lastFrame = now;

    if (introProgress < 1) introProgress = Math.min(1, introProgress + delta / INTRO_MS);
    const settle = 1 - introProgress;

    const drift = WARP_PROPS.idleDrift;
    const engaged = pointer.activeTarget > 0;
    const idleX = 0.5 + Math.sin(elapsed * 0.33) * (0.08 + drift * 0.2);
    const idleY = 0.5 + Math.cos(elapsed * 0.27) * (0.06 + drift * 0.2);
    const follow = 1 - Math.exp(-delta / (engaged ? 130 : 470));

    pointer.x += ((engaged ? pointer.tx : idleX) - pointer.x) * follow;
    pointer.y += ((engaged ? pointer.ty : idleY) - pointer.y) * follow;
    pointer.active += ((engaged ? 1 : drift) - pointer.active) * (1 - Math.exp(-delta / 270));

    for (let i = 0; i < MAX_CLICKS; i++) {
      const b = i * 4;
      if (clicks[b + 3] > 0) {
        clicks[b + 2] += delta / 1000;
        if (clicks[b + 2] > RIPPLE_LIFE) clicks[b + 3] = 0;
      }
    }

    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.uniform1i(uLoc("uTextTexture"), 0);
    gl.uniform2f(uLoc("uResolution"), canvas.width, canvas.height);
    gl.uniform2f(uLoc("uPointer"), pointer.x, pointer.y);
    gl.uniform1f(uLoc("uPointerActive"), reduceMotion ? pointer.active * 0.35 : pointer.active);
    gl.uniform1f(uLoc("uTime"), reduceMotion ? 0 : elapsed);
    gl.uniform1f(uLoc("uWarpStrength"), WARP_PROPS.warpStrength);
    gl.uniform1f(uLoc("uWarpScale"), WARP_PROPS.warpScale);
    gl.uniform1f(uLoc("uSpeed"), WARP_PROPS.speed);
    gl.uniform1f(uLoc("uPointerInfluence"), WARP_PROPS.pointerInfluence);
    gl.uniform1f(uLoc("uPointerStrength"), WARP_PROPS.pointerStrength);
    gl.uniform1f(uLoc("uRefraction"), WARP_PROPS.refraction);
    gl.uniform1f(uLoc("uChromatic"), WARP_PROPS.chromatic);
    gl.uniform1f(uLoc("uRipple"), WARP_PROPS.ripple);
    gl.uniform1f(uLoc("uMotion"), reduceMotion ? 0 : 1);
    gl.uniform1f(uLoc("uLens"), WARP_PROPS.lens);
    gl.uniform1f(uLoc("uIntro"), settle * settle * settle);
    gl.uniform1f(uLoc("uReveal"), smooth(Math.min(1, introProgress / 0.45)));
    gl.uniform1f(uLoc("uBackdrop"), 0.0);
    gl.uniform4fv(uLoc("uClicks[0]"), clicks);

    gl.drawArrays(gl.TRIANGLES, 0, 3);

    if (!switched && elapsedMs >= TRANSITION_AT_MS) {
      switched = true;
      transitionToShiny();
    }
    if (!switched || elapsedMs < TRANSITION_AT_MS + 750) {
      requestAnimationFrame(loop);
    }
  }
  requestAnimationFrame(loop);
})();
</script>
</body>
</html>
"""


def page_opening() -> None:
    """Render the clean opening splash page with WarpText -> ShinyText on PhishShield."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 10vh;
            max-width: 1280px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    components.html(build_opening_html(), height=400)

    if run_specular_button(label="Enter", key="opening_specular_enter"):
        st.session_state["view"] = "menu"
        st.rerun()


def page_menu() -> None:
    """Render the dedicated full-page FlowingMenu navigation screen."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2.5rem;
            padding-bottom: 1rem;
            max-width: 1120px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    top_left, top_right = st.columns([3, 2])
    with top_left:
        components.html(build_brand_shiny_html(), height=46)
    with top_right:
        nav_click = run_jelly_radio(
            items=[
                {"value": "opening", "label": "Intro"},
                {"value": "menu", "label": "Menu"},
            ],
            key="menu_top_jelly",
            active_value="menu",
            size="md",
            justify="end",
        )
        if nav_click == "opening":
            st.session_state["view"] = "opening"
            st.rerun()

    current_page = st.session_state.get("current_page", "")
    active_idx = next(
        (i for i, item in enumerate(MENU_ITEMS) if item["text"] == current_page),
        -1,
    )

    selection = flowing_menu_component(
        items=MENU_ITEMS,
        active_index=active_idx,
        key="flowing_menu_nav",
    )

    if isinstance(selection, dict) and "page" in selection:
        ts = selection.get("ts")
        if ts != st.session_state.get("last_menu_ts"):
            st.session_state["last_menu_ts"] = ts
            st.session_state["current_page"] = selection["page"]
            st.session_state["view"] = "page"
            st.rerun()


def render_top_nav(current_page: str, metadata: dict[str, Any]) -> None:
    """Render a minimal top navigation bar with ShinyText brand and JellyRadio menu controls."""
    st.markdown(
        """
        <style>
        header[data-testid="stHeader"] {
            display: none !important;
        }
        .block-container {
            padding-top: 1.15rem !important;
            padding-bottom: 1.5rem !important;
        }
        hr {
            margin: 0.35rem 0 0.75rem 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    col_brand, col_nav = st.columns([2, 2])
    with col_brand:
        components.html(build_brand_shiny_html(), height=44)
    with col_nav:
        nav_choice = run_jelly_radio(
            items=[
                {"value": "opening", "label": "Intro"},
                {"value": "menu", "label": "Menu"},
                {"value": "current", "label": current_page},
            ],
            key=f"top_nav_jelly_{current_page}",
            active_value="current",
            size="md",
            justify="end",
        )
        if nav_choice == "menu":
            st.session_state["view"] = "menu"
            st.rerun()
        elif nav_choice == "opening":
            st.session_state["view"] = "opening"
            st.rerun()
    st.divider()


def build_scroll_float_html(title: str, subtitle: str = "") -> str:
    """Return self-contained ScrollFloat character-float header animation HTML."""
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    overflow: hidden;
    font-family: "Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: lining-nums tabular-nums;
    color: #ffffff;
  }}
  .sf-wrap {{
    padding: 4px 0 6px 0;
  }}
  .scroll-float {{
    margin: 0;
    overflow: hidden;
  }}
  .scroll-float-text {{
    display: inline-block;
    font-family: "Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    font-size: clamp(2.0rem, 4.0vw, 3.2rem);
    font-weight: 700;
    line-height: 1.2;
    letter-spacing: -0.02em;
    color: #ffffff;
  }}
  .scroll-float-word {{
    display: inline-block;
    white-space: nowrap;
  }}
  .scroll-float-char {{
    display: inline-block;
    will-change: opacity, transform;
    transform-origin: 50% 0%;
  }}
  .sf-sub {{
    margin-top: 6px;
    font-size: 0.9rem;
    color: #9ca3af;
    opacity: 0;
    transition: opacity 0.45s ease 0.25s;
  }}
  .sf-sub.show {{
    opacity: 1;
  }}
</style>
</head>
<body>
<div class="sf-wrap">
  <h2 class="scroll-float">
    <span class="scroll-float-text" id="sfText" aria-label="{safe_title}"></span>
  </h2>
  {f'<div class="sf-sub" id="sfSub">{safe_sub}</div>' if safe_sub else ''}
</div>

<script>
(() => {{
  const TEXT = {json.dumps(title)};
  const CFG = {{
    duration: 1000,
    stagger: 30,
    distance: 120,
    stretch: 2.3,
    overshoot: 2
  }};

  const clamp01 = v => Math.min(Math.max(v, 0), 1);
  const s = CFG.overshoot * 1.525;
  const backInOut = t => {{
    let p = t * 2;
    if (p < 1) return 0.5 * p * p * ((s + 1) * p - s);
    p -= 2;
    return 0.5 * (p * p * ((s + 1) * p + s) + 2);
  }};

  const container = document.getElementById("sfText");
  const sub = document.getElementById("sfSub");
  const charEls = [];

  TEXT.split(/(\\s+)/).forEach(part => {{
    if (part.trim() === "") {{
      container.appendChild(document.createTextNode(part));
      return;
    }}
    const wordSpan = document.createElement("span");
    wordSpan.className = "scroll-float-word";
    Array.from(part).forEach(ch => {{
      const charSpan = document.createElement("span");
      charSpan.className = "scroll-float-char";
      charSpan.textContent = ch;
      wordSpan.appendChild(charSpan);
      charEls.push(charSpan);
    }});
    container.appendChild(wordSpan);
  }});

  const reach = CFG.distance / 120;
  const startY = 120 * reach;
  const startSY = CFG.stretch;
  const startSX = Math.pow(CFG.stretch, -0.43);

  const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;
  if (reduceMotion) {{
    if (sub) sub.classList.add("show");
    return;
  }}

  charEls.forEach(el => {{
    el.style.opacity = "0";
    el.style.transform = `translate3d(0, ${{startY}}%, 0) scale(${{startSX.toFixed(4)}}, ${{startSY.toFixed(4)}})`;
  }});

  const startTime = performance.now();
  if (sub) requestAnimationFrame(() => sub.classList.add("show"));

  function frame(now) {{
    let active = false;
    for (let i = 0; i < charEls.length; i++) {{
      const elapsed = now - startTime - i * CFG.stagger;
      if (elapsed < 0) {{
        active = true;
        continue;
      }}
      const t = clamp01(elapsed / CFG.duration);
      const e = backInOut(t);
      const y = startY * (1 - e);
      const sx = startSX + (1 - startSX) * e;
      const sy = startSY + (1 - startSY) * e;
      const op = clamp01(t * 2.2);
      const el = charEls[i];
      el.style.opacity = op.toFixed(3);
      el.style.transform = `translate3d(0, ${{y.toFixed(2)}}%, 0) scale(${{sx.toFixed(4)}}, ${{sy.toFixed(4)}})`;
      if (t < 1) active = true;
    }}
    if (active) requestAnimationFrame(frame);
  }}
  requestAnimationFrame(frame);
}})();
</script>
</body>
</html>
"""


def build_brand_shiny_html() -> str:
    """Return a compact ShinyText header mark for 'PhishShield' matching the opening page."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  html, body {
    margin: 0;
    padding: 0;
    background: transparent;
    overflow: hidden;
    font-family: "Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: lining-nums tabular-nums;
  }
  .brand-wrap {
    display: flex;
    align-items: center;
    height: 42px;
  }
  .shiny-text {
    position: relative;
    display: inline-block;
    font-size: 1.65rem;
    font-weight: 800;
    letter-spacing: -0.05em;
    line-height: 1;
    background-repeat: no-repeat;
    background-size: 100% 100%;
    -webkit-background-clip: text;
    background-clip: text;
    -webkit-text-fill-color: transparent;
    user-select: none;
  }
</style>
</head>
<body>
<div class="brand-wrap">
  <span class="shiny-text" id="brandShiny">PhishShield</span>
</div>
<script>
(() => {
  const el = document.getElementById("brandShiny");
  const FALLOFF = [0, 0.2, 0.4, 0.6, 0.8, 1];
  const clamp = (v, min, max) => Math.min(max, Math.max(min, v));
  const easeSmooth = t => 0.5 - Math.cos(Math.PI * t) / 2;
  const base = [181, 181, 181];
  const shine = [255, 255, 255];
  const blend = (a, b, amount) => {
    const ch = (x, y) => Math.round(Math.pow(Math.pow(x / 255, 2.2) * (1 - amount) + Math.pow(y / 255, 2.2) * amount, 1 / 2.2) * 255);
    return `rgba(${ch(a[0], b[0])}, ${ch(a[1], b[1])}, ${ch(a[2], b[2])}, 1)`;
  };
  const shineWidth = 40;
  const softness = 0.8;
  const extent = shineWidth / 2 + 2;
  const from = 100 + extent;
  const to = -extent;
  const gradient = pos => {
    const half = shineWidth / 2;
    const core = half * (1 - softness);
    const fade = half - core;
    const stops = [];
    for (const side of [-1, 1]) {
      for (const f of FALLOFF) {
        stops.push([pos + side * (core + fade * (1 - f)), f * f * (3 - 2 * f)]);
      }
    }
    stops.sort((a, b) => a[0] - b[0]);
    const list = stops.map(([at, amount]) => `${blend(base, shine, amount)} ${at.toFixed(2)}%`);
    return `linear-gradient(120deg, ${blend(base, shine, 0)} 0%, ${list.join(", ")}, ${blend(base, shine, 0)} 100%)`;
  };
  if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) {
    el.style.backgroundImage = "linear-gradient(#b5b5b5, #b5b5b5)";
    return;
  }
  let start = performance.now();
  function tick(now) {
    const t = clamp((now - start) / 2000, 0, 1);
    el.style.backgroundImage = gradient(from + (to - from) * easeSmooth(t));
    if (t >= 1) start = now;
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def render_scroll_float_header(title: str, subtitle: str = "") -> None:
    """Render a page heading with the ScrollFloat character entrance effect."""
    height = 88 if subtitle else 64
    components.html(build_scroll_float_html(title, subtitle), height=height)


def page_dashboard(metrics: dict[str, Any], history_df: pd.DataFrame) -> None:
    """Render the Dashboard page using real scan_history.csv and metrics.json data."""
    render_scroll_float_header(
        "PhishShield Dashboard",
        "Offline Lexical Phishing URL Detection & Risk Assessment Overview",
    )

    total_scans = int(len(history_df))
    legit_count = int((history_df["prediction"] == "Legitimate").sum()) if total_scans else 0
    phish_count = int((history_df["prediction"] == "Phishing").sum()) if total_scans else 0
    avg_risk = round(float(history_df["risk_score"].mean()), 1) if total_scans else 0.0

    st.subheader("Live Scan Activity")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total URLs Scanned", total_scans)
    c2.metric("Legitimate Flagged", legit_count)
    c3.metric("Phishing Flagged", phish_count)
    c4.metric("Average Risk Score", f"{avg_risk}/100")

    st.divider()

    selected = metrics["selected_model"]
    perf = metrics["selected_threshold_metrics"]
    st.subheader(
        f"Active Model Summary — {selected['model_name']} "
        f"({selected['feature_set']}, threshold = {selected['decision_threshold']})"
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{perf['accuracy']:.4f}")
    m2.metric("Precision", f"{perf['precision']:.4f}")
    m3.metric("Phishing Recall", f"{perf['recall']:.4f}")
    m4.metric("F1-Score", f"{perf['f1']:.4f}")
    m5.metric("ROC-AUC", f"{perf['roc_auc']:.4f}")

    render_notice_popup(
        title="Model Evaluation Note",
        message_html=(
            f"Evaluated on <strong>{int(selected['test_rows'])}</strong> held-out unseen URLs. "
            "PhishShield inspects only URL text locally—never opening, fetching, or resolving links."
        ),
        key="dashboard_eval_note",
        tone="info",
    )

    if total_scans > 0:
        st.subheader("Recent Scans")
        st.caption("Swipe any row left to delete it from scan history.")
        recent_rows = [
            {
                "row_id": int(r["row_id"]),
                "url": str(r["url"]),
                "prediction": str(r["prediction"]),
                "risk_score": f"{r['risk_score']}/100 ({r['risk_band']})",
                "timestamp": str(r["timestamp"]),
            }
            for _, r in history_df.head(5).iterrows()
        ]
        res = run_swipe_row_table(
            columns=[
                {"key": "url", "label": "URL", "width": "2.4fr"},
                {"key": "prediction", "label": "Prediction", "width": "1fr", "badge": True},
                {"key": "risk_score", "label": "Risk", "width": "1.1fr"},
                {"key": "timestamp", "label": "Scanned At", "width": "1.2fr"},
            ],
            rows=recent_rows,
            key="dashboard_recent_swipe",
            action_label="Delete",
            action_color="#e5484d",
            emit_commit=True,
        )
        if res and res.get("action") == "delete":
            delete_scan_history_row(int(res["row_id"]))
            st.rerun()


def page_url_scanner(model: Any, metadata: dict[str, Any], explainer: Any) -> None:
    """Render the interactive URL Scanner page."""
    render_scroll_float_header(
        "URL Scanner",
        "Analyze any URL safely offline using lexical features and SHAP explainability.",
    )

    render_notice_popup(
        title="Important Safety Notice",
        message_html=(
            "<strong>Important Safety Notice:</strong> This tool is a machine learning detection aid "
            "based solely on URL text patterns. <strong>A 'Legitimate' prediction or Low risk score "
            "is NOT a guarantee of safety.</strong> Never enter sensitive credentials on unverified websites."
        ),
        key="scanner_safety_notice",
        tone="warning",
    )

    if "last_scan" not in st.session_state:
        st.markdown("<div style='height: 7vh;'></div>", unsafe_allow_html=True)

    _, center_col, _ = st.columns([1, 4, 1])
    with center_col:
        submitted_url = run_text_morph_input(
            placeholder="Enter a URL to inspect (e.g., https://example.com/verify)",
            key="scanner_text_morph_bar",
        )

    if submitted_url is not None:
        try:
            with st.spinner("Extracting lexical features and computing SHAP explanation..."):
                explanation = explain_single_url(
                    submitted_url,
                    model=model,
                    metadata=metadata,
                    explainer=explainer,
                    top_n=5,
                )
            append_scan_history(explanation["prediction"])
            st.session_state["last_scan"] = explanation
        except ValueError as err:
            st.error(f"Invalid URL input: {err}")
            return

    if "last_scan" in st.session_state:
        exp = st.session_state["last_scan"]
        pred = exp["prediction"]
        bar_color, badge_cls = get_risk_color(pred["risk_band"])
        safe_norm_url = html.escape(pred["normalized_url"])
        safe_label = html.escape(pred["prediction"])
        safe_band = html.escape(pred["risk_band"])

        st.markdown(
            f"""
            <div class="cyber-banner">
                <div style="font-size:0.9rem;color:#94a3b8;">Analyzed URL (Normalized)</div>
                <div style="font-size:1.05rem;font-weight:600;word-break:break-all;margin-bottom:0.6rem;">
                    {safe_norm_url}
                </div>
                <span class="badge {badge_cls}">Prediction: {safe_label}</span>
                <span class="badge {badge_cls}">Risk Score: {pred['risk_score']}/100 ({safe_band} Risk)</span>
                <span class="badge badge-neutral">Threshold: {pred['threshold_used']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="cyber-card">
                <div style="display:flex;justify-content:space-between;font-weight:600;">
                    <span>Phishing Risk Score Gauge</span>
                    <span>{pred['risk_score']} / 100 ({safe_band} Risk)</span>
                </div>
                <div class="risk-bar-bg">
                    <div class="risk-bar-fill" style="width:{min(max(pred['risk_score'], 2), 100)}%;background:{bar_color};"></div>
                </div>
                <div style="font-size:0.85rem;color:#94a3b8;">
                    Bands: 0–30 Low | 31–60 Medium | 61–100 High · Model Phishing Probability: {pred['phishing_probability']:.4f}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_left, col_right = st.columns([1, 1])
        with col_left:
            st.subheader("Lexical Risk Indicators")
            indicators = get_suspicious_indicators(pred["features"])
            triggered = [name for name, active in indicators if active]
            clear = [name for name, active in indicators if not active]

            if triggered:
                for item in triggered:
                    st.markdown(
                        f'<span class="badge badge-high">FLAGGED</span> {html.escape(item)}',
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    '<span class="badge badge-low">CLEAR</span> No common suspicious lexical flags triggered.',
                    unsafe_allow_html=True,
                )

            with st.expander(f"View non-triggered checks & all {len(pred['features'])} feature values"):
                for item in clear:
                    st.markdown(f"- {item} (clear)")
                feat_rows = [
                    {"row_id": i, "feature": k, "value": v}
                    for i, (k, v) in enumerate(pred["features"].items())
                ]
                run_swipe_row_table(
                    columns=[
                        {"key": "feature", "label": "Feature", "width": "2fr"},
                        {"key": "value", "label": "Extracted Value", "width": "1fr"},
                    ],
                    rows=feat_rows,
                    key="scanner_features_swipe",
                    action_label="Hide",
                    action_color="#3f3f46",
                    emit_commit=False,
                )

        with col_right:
            st.subheader("Top Reasons (SHAP)")
            for reason in exp["top_reasons"]:
                st.markdown(f"- {reason}")
            st.caption(
                f"Base probability: {exp['base_value']} -> Predicted: {pred['phishing_probability']} "
                f"(SHAP additive check: {exp['shap_sum_check']})"
            )


def build_depth_carousel_html(items: list[dict[str, str]]) -> str:
    """Return self-contained HTML/CSS/JS implementing DepthCarousel for chart images."""
    items_json = json.dumps(items)
    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  html, body {{
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    background: transparent;
    color: #ffffff;
    overflow: hidden;
    font-family: "Segoe UI Variable", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    font-variant-numeric: lining-nums tabular-nums;
  }}

  .dc-shell {{
    position: relative;
    width: 100%;
    height: 640px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }}

  .dc-caption-row {{
    position: absolute;
    top: 8px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 3000;
    display: inline-flex;
    align-items: center;
    gap: 8px;
  }}

  .dc-caption {{
    padding: 6px 14px;
    border-radius: 999px;
    background: rgba(18, 20, 26, 0.84);
    border: 1px solid rgba(255, 255, 255, 0.16);
    color: #f5f5f5;
    font-size: 13px;
    font-weight: 500;
    white-space: nowrap;
    pointer-events: none;
  }}

  .dc-expand {{
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.12);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #ffffff;
    font: inherit;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    transition: background 160ms ease;
  }}
  .dc-expand:hover {{
    background: rgba(255, 255, 255, 0.24);
  }}

  .depth-carousel {{
    position: relative;
    width: 100%;
    height: 100%;
    min-height: 320px;
    display: flex;
    align-items: center;
    justify-content: center;
    perspective: 1400px;
    perspective-origin: 50% 50%;
    touch-action: pan-y;
    outline: none;
    user-select: none;
    -webkit-user-select: none;
    cursor: grab;
  }}
  .depth-carousel:active {{ cursor: grabbing; }}
  .depth-carousel:focus-visible {{
    outline: 2px solid rgba(255, 255, 255, 0.5);
    outline-offset: 4px;
    border-radius: 12px;
  }}

  .depth-carousel__stage {{
    position: absolute;
    inset: 0;
    transform-style: preserve-3d;
  }}

  .depth-carousel__card {{
    position: absolute;
    top: 50%;
    left: 50%;
    width: 880px;
    height: 520px;
    border-radius: 18px;
    transform-origin: center center;
    overflow: hidden;
    background: #ffffff;
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow:
      0 30px 60px -20px rgba(0, 0, 0, 0.85),
      0 8px 20px -10px rgba(0, 0, 0, 0.65);
    will-change: transform, opacity, filter;
    cursor: pointer;
    transform: translate(-50%, -50%);
    padding: 12px;
    box-sizing: border-box;
  }}

  .depth-carousel__img {{
    width: 100%;
    height: 100%;
    object-fit: contain;
    display: block;
    pointer-events: none;
    -webkit-user-drag: none;
  }}

  .depth-carousel__tint {{
    position: absolute;
    inset: 0;
    opacity: 0;
    pointer-events: none;
    background: #05060a;
    mix-blend-mode: multiply;
  }}

  .depth-carousel__arrow {{
    position: absolute;
    top: 50%;
    transform: translateY(-50%);
    z-index: 3000;
    width: 42px;
    height: 42px;
    display: grid;
    place-items: center;
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 999px;
    background: rgba(18, 20, 26, 0.72);
    backdrop-filter: blur(8px);
    color: #fff;
    cursor: pointer;
    transition: background 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
  }}
  .depth-carousel__arrow:hover {{
    background: rgba(34, 38, 48, 0.92);
    border-color: rgba(255, 255, 255, 0.5);
  }}
  .depth-carousel__arrow:active {{ transform: translateY(-50%) scale(0.94); }}
  .depth-carousel__arrow--prev {{ left: 16px; }}
  .depth-carousel__arrow--next {{ right: 16px; }}

  .depth-carousel__dots {{
    position: absolute;
    bottom: 12px;
    left: 50%;
    transform: translateX(-50%);
    z-index: 3000;
    display: flex;
    gap: 8px;
    padding: 8px 12px;
    border-radius: 999px;
    background: rgba(14, 16, 22, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(6px);
  }}
  .depth-carousel__dot {{
    width: 7px;
    height: 7px;
    padding: 0;
    border: none;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.32);
    cursor: pointer;
    transition: width 0.25s ease, background 0.25s ease;
  }}
  .depth-carousel__dot.is-active {{
    width: 20px;
    background: #ffffff;
  }}
</style>
</head>
<body>
<div class="dc-shell">
  <div class="dc-caption-row">
    <div class="dc-caption" id="dcCaption"></div>
    <button type="button" class="dc-expand" id="dcExpand" title="Open full-screen view">Expand</button>
  </div>
  <div class="depth-carousel" id="dcRoot" role="group" aria-roledescription="carousel" aria-label="Evaluation charts carousel" tabindex="0">
    <div class="depth-carousel__stage" id="dcStage"></div>
    <button type="button" class="depth-carousel__arrow depth-carousel__arrow--prev" id="dcPrev" aria-label="Previous slide">
      <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
        <path d="M15 5l-7 7 7 7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
      </svg>
    </button>
    <button type="button" class="depth-carousel__arrow depth-carousel__arrow--next" id="dcNext" aria-label="Next slide">
      <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
        <path d="M9 5l7 7-7 7" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" />
      </svg>
    </button>
    <div class="depth-carousel__dots" id="dcDots" role="tablist" aria-label="Slides"></div>
  </div>
</div>

<script>
(() => {{
  const data = {items_json};
  const count = data.length;
  const CFG = {{
    cardWidth: 880,
    cardHeight: 520,
    depth: 220,
    spread: 95,
    tilt: 22,
    tiltDirection: "right",
    visibleCards: 4,
    falloff: 0.2,
    blur: 6,
    duration: 700,
    loop: true
  }};

  const clamp = (v, min, max) => Math.min(Math.max(v, min), max);
  const power3Out = t => 1 - Math.pow(1 - t, 3);
  const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

  const root = document.getElementById("dcRoot");
  const stage = document.getElementById("dcStage");
  const dotsWrap = document.getElementById("dcDots");
  const captionEl = document.getElementById("dcCaption");
  const prevBtn = document.getElementById("dcPrev");
  const nextBtn = document.getElementById("dcNext");

  const cardEls = [];
  const overlayEls = [];
  const dotEls = [];

  let pos = 0;
  let focusIdx = 0;
  let scale = 1;
  let raf = 0;
  let drag = null;
  let wheelTimer = 0;

  data.forEach((item, i) => {{
    const card = document.createElement("div");
    card.className = "depth-carousel__card";
    card.setAttribute("aria-roledescription", "slide");
    card.setAttribute("aria-label", `${{i + 1}} of ${{count}}: ${{item.alt}}`);

    const img = document.createElement("img");
    img.className = "depth-carousel__img";
    img.src = item.image;
    img.alt = item.alt || "";
    img.draggable = false;

    const tint = document.createElement("span");
    tint.className = "depth-carousel__tint";

    card.appendChild(img);
    card.appendChild(tint);
    card.addEventListener("click", () => {{
      if (drag && drag.moved) return;
      if (i === focusIdx) openLightbox(item);
      else setFocus(i, true);
    }});

    stage.appendChild(card);
    cardEls.push(card);
    overlayEls.push(tint);

    const dot = document.createElement("button");
    dot.type = "button";
    dot.className = "depth-carousel__dot" + (i === 0 ? " is-active" : "");
    dot.setAttribute("role", "tab");
    dot.setAttribute("aria-selected", i === 0 ? "true" : "false");
    dot.setAttribute("aria-label", `Go to slide ${{i + 1}}`);
    dot.addEventListener("click", () => setFocus(i, true));
    dotsWrap.appendChild(dot);
    dotEls.push(dot);
  }});

  if (count <= 1) {{
    prevBtn.style.display = "none";
    nextBtn.style.display = "none";
    dotsWrap.style.display = "none";
  }}

  function updateIndicators(idx) {{
    captionEl.textContent = `${{idx + 1}} / ${{count}} — ${{data[idx]?.alt || ""}}`;
    dotEls.forEach((d, i) => {{
      d.classList.toggle("is-active", i === idx);
      d.setAttribute("aria-selected", i === idx ? "true" : "false");
    }});
    cardEls.forEach((c, i) => c.setAttribute("aria-hidden", i === idx ? "false" : "true"));
  }}

  function layout(p) {{
    if (!count) return;
    const dir = CFG.tiltDirection === "left" ? -1 : 1;
    for (let i = 0; i < count; i++) {{
      const el = cardEls[i];
      let d = i - p;
      if (CFG.loop && count > 1) {{
        d = ((d % count) + count) % count;
        if (d > count / 2) d -= count;
      }}
      const back = Math.max(0, d);
      const az = Math.abs(d);
      const shown = az <= CFG.visibleCards + 0.5;
      const tz = -CFG.depth * d;
      const tx = dir * CFG.spread * d;
      const ry = dir * CFG.tilt * clamp(d, 0, 1);

      let opacity = d < 0 ? Math.max(0, 1 + d) : 1;
      if (!shown) opacity = 0;

      const brightness = Math.max(0.15, 1 - back * CFG.falloff);
      const blurPx = CFG.blur > 0 ? Math.min(CFG.blur, (back / Math.max(1, CFG.visibleCards)) * CFG.blur) : 0;
      const zi = Math.round(2000 - d * 20);

      el.style.transform = `translate(-50%, -50%) scale(${{scale}}) translateX(${{tx.toFixed(2)}}px) translateZ(${{tz.toFixed(2)}}px) rotateY(${{ry.toFixed(3)}}deg)`;
      el.style.opacity = opacity.toFixed(3);
      el.style.filter = `brightness(${{brightness.toFixed(3)}}) blur(${{blurPx.toFixed(2)}}px)`;
      el.style.zIndex = String(zi);
      el.style.pointerEvents = shown && opacity > 0.05 ? "auto" : "none";

      const ov = overlayEls[i];
      if (ov) ov.style.opacity = clamp(back * CFG.falloff * 1.25, 0, 0.86).toFixed(3);
    }}
  }}

  function stopTween() {{
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
  }}

  function tweenTo(target, animate) {{
    stopTween();
    const from = pos;
    const dur = animate && !reduceMotion ? CFG.duration : 0;
    if (dur <= 0) {{
      pos = ((target % count) + count) % count;
      layout(pos);
      return;
    }}
    const start = performance.now();
    function step(now) {{
      const t = clamp((now - start) / dur, 0, 1);
      pos = from + (target - from) * power3Out(t);
      layout(pos);
      if (t < 1) {{
        raf = requestAnimationFrame(step);
      }} else {{
        raf = 0;
        pos = ((pos % count) + count) % count;
        layout(pos);
      }}
    }}
    raf = requestAnimationFrame(step);
  }}

  function setFocus(rawIndex, animate = true) {{
    if (!count) return;
    const idx = CFG.loop ? ((rawIndex % count) + count) % count : clamp(rawIndex, 0, count - 1);
    let delta = idx - pos;
    if (CFG.loop && count > 1) {{
      delta = ((delta % count) + count) % count;
      if (delta > count / 2) delta -= count;
    }}
    tweenTo(pos + delta, animate);
    focusIdx = idx;
    updateIndicators(idx);
  }}

  function navigateBy(step) {{ setFocus(focusIdx + step, true); }}

  prevBtn.addEventListener("click", () => navigateBy(-1));
  nextBtn.addEventListener("click", () => navigateBy(1));

  root.addEventListener("keydown", e => {{
    if (e.key === "ArrowLeft") {{ e.preventDefault(); navigateBy(-1); }}
    else if (e.key === "ArrowRight") {{ e.preventDefault(); navigateBy(1); }}
  }});

  root.addEventListener("wheel", e => {{
    if (count < 2) return;
    e.preventDefault();
    stopTween();
    const raw = Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
    const delta = e.deltaMode === 1 ? raw * 24 : raw;
    pos += clamp(delta / (CFG.cardWidth * 0.9), -0.6, 0.6);
    layout(pos);
    window.clearTimeout(wheelTimer);
    wheelTimer = window.setTimeout(() => setFocus(Math.round(pos), true), 130);
  }}, {{ passive: false }});

  root.addEventListener("pointerdown", e => {{
    if (count < 2 || e.target.closest("button")) return;
    stopTween();
    drag = {{ x: e.clientX, startPos: pos, lastX: e.clientX, lastT: performance.now(), v: 0, moved: false, id: e.pointerId }};
  }});

  root.addEventListener("pointermove", e => {{
    if (!drag) return;
    const stepPx = Math.max(CFG.cardWidth * 0.55 * scale, 40);
    const dx = e.clientX - drag.x;
    if (!drag.moved && Math.abs(dx) > 4) {{
      drag.moved = true;
      root.setPointerCapture?.(drag.id);
    }}
    if (!drag.moved) return;
    const now = performance.now();
    const dt = Math.max(now - drag.lastT, 1);
    drag.v = (e.clientX - drag.lastX) / dt;
    drag.lastX = e.clientX;
    drag.lastT = now;
    pos = drag.startPos - dx / stepPx;
    layout(pos);
  }});

  const endDrag = () => {{
    if (!drag) return;
    const wasMoved = drag.moved;
    const vel = drag.v;
    drag = null;
    if (!wasMoved) return;
    const stepPx = Math.max(CFG.cardWidth * 0.55 * scale, 40);
    const projected = pos - (vel * 180) / stepPx;
    setFocus(Math.round(projected), true);
  }};
  root.addEventListener("pointerup", endDrag);
  root.addEventListener("pointercancel", endDrag);

  function openLightbox(item) {{
    if (!item) return;
    let doc = document;
    try {{
      if (window.parent?.document?.body) doc = window.parent.document;
    }} catch (_) {{
      doc = document;
    }}
    const existing = doc.getElementById("phishshield-chart-lightbox");
    if (existing) existing.remove();

    const overlay = doc.createElement("div");
    overlay.id = "phishshield-chart-lightbox";
    Object.assign(overlay.style, {{
      position: "fixed",
      inset: "0",
      zIndex: "999999",
      background: "rgba(0, 0, 0, 0.92)",
      backdropFilter: "blur(8px)",
      display: "flex",
      flexDirection: "column",
      alignItems: "center",
      justifyContent: "center",
      padding: "24px",
      boxSizing: "border-box"
    }});

    const bar = doc.createElement("div");
    Object.assign(bar.style, {{
      display: "flex",
      alignItems: "center",
      justifyContent: "space-between",
      width: "min(94vw, 1280px)",
      marginBottom: "12px",
      color: "#f5f5f5",
      fontFamily: '"Segoe UI Variable", "Segoe UI", sans-serif',
      fontSize: "15px",
      fontWeight: "600"
    }});
    const titleSpan = doc.createElement("span");
    titleSpan.textContent = item.alt || "Chart Preview";

    const closeBtn = doc.createElement("button");
    closeBtn.type = "button";
    closeBtn.textContent = "Close";
    Object.assign(closeBtn.style, {{
      padding: "6px 14px",
      borderRadius: "999px",
      border: "1px solid rgba(255,255,255,0.25)",
      background: "#27272a",
      color: "#ffffff",
      cursor: "pointer",
      fontSize: "13px",
      fontWeight: "600"
    }});

    const img = doc.createElement("img");
    img.src = item.image;
    img.alt = item.alt || "";
    Object.assign(img.style, {{
      maxWidth: "94vw",
      maxHeight: "84vh",
      objectFit: "contain",
      background: "#ffffff",
      borderRadius: "14px",
      padding: "12px",
      boxShadow: "0 24px 64px rgba(0, 0, 0, 0.8)"
    }});

    const cleanup = () => {{
      doc.removeEventListener("keydown", onEsc);
      overlay.remove();
    }};
    const onEsc = e => {{
      if (e.key === "Escape") cleanup();
    }};
    closeBtn.addEventListener("click", cleanup);
    overlay.addEventListener("click", e => {{
      if (e.target === overlay) cleanup();
    }});
    doc.addEventListener("keydown", onEsc);

    bar.appendChild(titleSpan);
    bar.appendChild(closeBtn);
    overlay.appendChild(bar);
    overlay.appendChild(img);
    doc.body.appendChild(overlay);
  }}

  document.getElementById("dcExpand")?.addEventListener("click", () => openLightbox(data[focusIdx]));

  if (typeof ResizeObserver !== "undefined") {{
    new ResizeObserver(entries => {{
      const w = entries[0].contentRect.width;
      const needed = CFG.cardWidth + 140;
      scale = clamp(w / needed, 0.4, 1);
      layout(pos);
    }}).observe(root);
  }}

  updateIndicators(0);
  layout(0);
}})();
</script>
</body>
</html>
"""


def page_model_performance(metrics: dict[str, Any]) -> None:
    """Render Model Performance comparisons, confusion matrix, and ROC curves."""
    render_scroll_float_header(
        "Model Performance",
        "Verified cross-validation and held-out test results loaded from models/metrics.json.",
    )

    st.subheader("Held-Out Test Comparison (All 8 Tuned Models at Threshold = 0.50)")
    st.caption("Swipe any row left to hide it from the comparison list.")
    comp_rows = [
        {
            "row_id": i,
            "feature_set": str(r["feature_set"]),
            "model": str(r["model"]),
            "accuracy": f"{r['accuracy']:.4f}",
            "precision": f"{r['precision']:.4f}",
            "recall": f"{r['recall']:.4f}",
            "f1": f"{r['f1']:.4f}",
            "roc_auc": f"{r['roc_auc']:.4f}",
        }
        for i, r in enumerate(metrics["test_comparison"])
    ]
    run_swipe_row_table(
        columns=[
            {"key": "feature_set", "label": "Feature Set", "width": "1.1fr"},
            {"key": "model", "label": "Model", "width": "1.5fr"},
            {"key": "accuracy", "label": "Acc", "width": "0.8fr"},
            {"key": "precision", "label": "Prec", "width": "0.8fr"},
            {"key": "recall", "label": "Recall", "width": "0.8fr"},
            {"key": "f1", "label": "F1", "width": "0.8fr"},
            {"key": "roc_auc", "label": "ROC-AUC", "width": "0.9fr"},
        ],
        rows=comp_rows,
        key="perf_comparison_swipe",
        action_label="Hide",
        action_color="#3f3f46",
        emit_commit=False,
    )

    selected_meta = metrics.get("selected_model", {})
    selected_model_name = str(selected_meta.get("model_name", "XGBoost"))
    selected_suite = str(selected_meta.get("feature_set", "extended_16"))
    ext_count = int(selected_suite.split("_")[-1]) if "_" in selected_suite else 16

    st.subheader(f"Selected Operating Point vs. Default Threshold (Extended {selected_model_name})")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Chosen Operating Threshold (`{selected_meta.get('decision_threshold', 0.40):.2f}`)**")
        st.json(metrics["selected_threshold_metrics"])
    with c2:
        st.markdown("**Default Threshold (`0.50`)**")
        st.json(metrics["default_threshold_metrics"])

    st.subheader("Evaluation Charts")
    fig_map = [
        (f"Model Comparison Metrics (Baseline 9 vs Extended {ext_count})", FIGURES_DIR / "model_comparison_metrics.png"),
        ("ROC Curves Comparison", FIGURES_DIR / "roc_curves_comparison.png"),
        (f"Confusion Matrices (Extended {ext_count} Features)", FIGURES_DIR / f"confusion_matrices_{selected_suite}.png"),
        ("Confusion Matrices (Baseline 9 Features)", FIGURES_DIR / "confusion_matrices_baseline_9.png"),
        (f"Threshold Trade-off Curve (Extended {selected_model_name})", FIGURES_DIR / "threshold_tradeoff.png"),
    ]
    carousel_items = []
    for title, path in fig_map:
        if path.exists():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            carousel_items.append(
                {
                    "image": f"data:image/png;base64,{encoded}",
                    "alt": title,
                }
            )

    if carousel_items:
        st.caption("Drag, scroll, use arrow keys, click side cards to switch, or click the active card / Expand for full-screen view.")
        components.html(build_depth_carousel_html(carousel_items), height=650)


def page_explainability(explainer_name: str) -> None:
    """Render Global SHAP importance and per-scan SHAP images inside DepthCarousel."""
    render_scroll_float_header(
        "Model Explainability",
        f"Explainer: {explainer_name} · Global & Per-URL Risk Attribution",
    )

    carousel_items: list[dict[str, str]] = []
    if "last_scan" in st.session_state:
        exp = st.session_state["last_scan"]
        pred = exp["prediction"]
        carousel_items.append(
            {
                "image": build_shap_chart_data_uri(exp["contributions"], top_n=10),
                "alt": f"Latest Scanned URL SHAP Impact ({pred['prediction']}, {pred['risk_score']}/100)",
            }
        )

    shap_figs = [
        ("Global Mean |SHAP| Feature Importance", FIGURES_DIR / "shap_global_bar.png"),
        ("Global SHAP Summary (Direction & Magnitude)", FIGURES_DIR / "shap_global_summary.png"),
    ]
    if "last_scan" not in st.session_state:
        shap_figs.append(
            ("Sample Suspicious URL Waterfall Plot", FIGURES_DIR / "shap_sample_url.png")
        )

    for title, path in shap_figs:
        if path.exists():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            carousel_items.append(
                {
                    "image": f"data:image/png;base64,{encoded}",
                    "alt": title,
                }
            )

    if carousel_items:
        st.subheader("SHAP Explainability Charts")
        st.caption("Drag, scroll, use arrow keys, click side cards to switch, or click the active card / Expand for full-screen view.")
        components.html(build_depth_carousel_html(carousel_items), height=650)

    st.divider()
    st.subheader("Latest Scanned URL Breakdown")
    if "last_scan" in st.session_state:
        exp = st.session_state["last_scan"]
        pred = exp["prediction"]
        st.markdown(
            f"**URL:** `{pred['normalized_url']}` · "
            f"**Prediction:** `{pred['prediction']}` · "
            f"**Risk Score:** `{pred['risk_score']}/100 ({pred['risk_band']} Risk)`"
        )
        st.markdown("**Plain-English Top Contributors:**")
        for reason in exp["top_reasons"]:
            st.markdown(f"- {reason}")
    else:
        render_notice_popup(
            title="Live Per-URL Note",
            message_html=(
                "Scan a URL on the <strong>URL Scanner</strong> page first to include its live "
                "per-URL SHAP breakdown in the carousel above."
            ),
            key="explainability_scan_note",
            tone="info",
        )


def page_scan_history(history_df: pd.DataFrame) -> None:
    """Render Scan History table from app/scan_history.csv with filter & clear actions."""
    render_scroll_float_header(
        "Scan History",
        f"Stored locally at {SCAN_HISTORY_PATH}",
    )

    if history_df.empty:
        render_notice_popup(
            title="Scan History Note",
            message_html=(
                "No URLs have been scanned yet. Use the <strong>URL Scanner</strong> page to run your first scan."
            ),
            key="history_empty_note",
            tone="info",
        )
        return

    if "history_filter" not in st.session_state:
        st.session_state["history_filter"] = "All"

    col_filter, col_download, col_clear = st.columns([2, 1, 1])
    with col_filter:
        filter_click = run_jelly_radio(
            items=["All", "Phishing", "Legitimate"],
            key="history_filter_jelly",
            active_value=st.session_state["history_filter"],
            size="md",
            justify="start",
        )
        if filter_click in ("All", "Phishing", "Legitimate"):
            st.session_state["history_filter"] = filter_click
            st.rerun()

    choice = st.session_state["history_filter"]
    filtered_df = (
        history_df if choice == "All" else history_df[history_df["prediction"] == choice]
    )

    export_df = filtered_df.drop(columns=["row_id"], errors="ignore")
    with col_download:
        st.download_button(
            "Download CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name="phishshield_scan_history.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_clear:
        if st.button("Clear History", type="secondary", width="stretch"):
            clear_scan_history()
            st.session_state.pop("last_scan", None)
            st.rerun()

    st.caption("Swipe any row left to delete it from scan history.")
    history_rows = [
        {
            "row_id": int(r["row_id"]),
            "url": str(r["url"]),
            "prediction": str(r["prediction"]),
            "risk_score": f"{r['risk_score']}/100 ({r['risk_band']})",
            "prob": f"{r['phishing_probability']:.4f}",
            "timestamp": str(r["timestamp"]),
        }
        for _, r in filtered_df.iterrows()
    ]
    res = run_swipe_row_table(
        columns=[
            {"key": "url", "label": "URL", "width": "2.3fr"},
            {"key": "prediction", "label": "Prediction", "width": "1fr", "badge": True},
            {"key": "risk_score", "label": "Risk Score", "width": "1.1fr"},
            {"key": "prob", "label": "Prob", "width": "0.7fr"},
            {"key": "timestamp", "label": "Timestamp", "width": "1.2fr"},
        ],
        rows=history_rows,
        key=f"history_table_swipe_{choice}",
        action_label="Delete",
        action_color="#e5484d",
        emit_commit=True,
    )
    if res and res.get("action") == "delete":
        delete_scan_history_row(int(res["row_id"]))
        st.rerun()


def main() -> None:
    inject_cyber_css()
    velaris_bg_component(key="global_velaris_bg")

    if "view" not in st.session_state:
        st.session_state["view"] = "opening"

    view = st.session_state["view"]
    if view == "opening":
        page_opening()
        return

    if view == "menu":
        page_menu()
        return

    model, metadata, explainer, explainer_name = get_model_and_explainer()
    metrics = load_metrics()
    history_df = load_scan_history()

    page = st.session_state.get("current_page", "Dashboard")
    render_top_nav(page, metadata)

    if page == "Dashboard":
        page_dashboard(metrics, history_df)
    elif page == "URL Scanner":
        page_url_scanner(model, metadata, explainer)
    elif page == "Model Performance":
        page_model_performance(metrics)
    elif page == "Explainability":
        page_explainability(explainer_name)
    elif page == "Scan History":
        page_scan_history(history_df)
    else:
        page_dashboard(metrics, history_df)


if __name__ == "__main__":
    main()
