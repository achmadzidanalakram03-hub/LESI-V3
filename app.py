import base64
from contextlib import closing
from datetime import datetime, timedelta
import hashlib
import hmac
import html
import io
import json
import os
from pathlib import Path
import random
import secrets
import sqlite3
from typing import Any, Optional
import uuid
import zipfile

import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
import streamlit as st

try:
    import altair as alt
except ImportError:
    alt = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    from groq import Groq
except ImportError:
    Groq = None


# ============================================================
# 1. KONFIGURASI SISTEM & BASIS PENGETAHUAN KLINIS
# ============================================================
APP_NAME = "MAMMOUTH"
APP_TAGLINE = "Clinical Decision Support System"
APP_VERSION = "6.2"
AI_PIPELINE_VERSION = "dual-agent-v2"
KNOWLEDGE_VERSION = "oral-lesion-kb-v2"

DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "images"
DB_FILE = DATA_DIR / "mammouth.db"
LEGACY_DB = Path("mammouth_emr.db")

MODEL_FILES = {
    "YOLOv8": ["best.pt", "yolov8_oral.pt"],
    "YOLOv11": ["best_v11.pt", "yolo11.pt"],
}

DEMO_LABELS = [
    "karies",
    "ulkus traumatikus",
    "stain calculus",
    "coated tongue",
    "cheek biting",
    "torus palatinus",
    "fordyce granules",
    "linea alba",
]

URGENCY_RANK = {"Rendah": 1, "Sedang": 2, "Sedang–Tinggi": 3, "Tinggi": 4}
RANK_URGENCY = {1: "Rendah", 2: "Sedang", 3: "Sedang–Tinggi", 4: "Tinggi"}

LESION_INFO: dict[str, dict[str, str]] = {
    "karies": {
        "nama_klinis": "Karies Dentis (Dental Caries)",
        "awam": "Gigi berlubang / demineralisasi jaringan keras gigi",
        "urgensi": "Sedang",
        "deskripsi": "Kerusakan progresif pada email dan dentin akibat aktivitas asam biofilm bakteri kariogenik.",
        "etiologi": "Fermentasi karbohidrat oleh Streptococcus mutans dan Lactobacillus pada plak gigi.",
        "tatalaksana": "Evaluasi kedalaman kavitas dan vitalitas pulpa; lakukan restorasi konservatif atau perawatan saluran akar bila melibatkan pulpa.",
        "banding": "Erosi servikal, abrasi, hipoplasia email, diskolorasi ekstrinsik.",
        "red_flag": "Nyeri spontan berdenyut malam hari, pembengkakan bukal/submandibula, atau demam.",
    },
    "ulkus traumatikus": {
        "nama_klinis": "Ulkus Traumatikus (Traumatic Ulcer)",
        "awam": "Sariawan akibat gesekan / tergigit / iritasi mekanis",
        "urgensi": "Sedang–Tinggi",
        "deskripsi": "Lesi ulseratif soliter berbatas jelas dengan dasar kekuningan (pseudomembran fibrin) dan tepi eritematosa.",
        "etiologi": "Trauma mekanis akut atau kronis (gigi tajam, cengkeram protesa, tergigit, sikat gigi terlalu keras).",
        "tatalaksana": "Hilangkan sumber trauma mekanis, berikan terapi simptomatik topikal, dan evaluasi ulang dalam 14 hari.",
        "banding": "Stomatitis aftosa rekuren (SAR), karsinoma sel skuamosa oral (OSCC), ulkus tuberkulosis.",
        "red_flag": "Ulkus menetap lebih dari 2 minggu setelah faktor trauma dihilangkan, indurasi tepi, atau perdarahan spontan.",
    },
    "stain calculus": {
        "nama_klinis": "Kalkulus & Stain Ekstrinsik",
        "awam": "Karang gigi dan noda permukaan gigi",
        "urgensi": "Rendah",
        "deskripsi": "Deposit plak terklasifikasi supragingiva/subgingiva disertai pigmentasi ekstrinsik pada mahkota gigi.",
        "etiologi": "Mineralisasi plak bakteri oleh ion kalsium dan fosfat saliva serta paparan kromogen (teh, kopi, rokok).",
        "tatalaksana": "Scaling supragingiva dan subgingiva, root planing bila ada poket periodontal, serta edukasi kontrol plak.",
        "banding": "Karies servikal terhenti (arrested caries), fluorosis, diskolorasi tetrasiklin.",
        "red_flag": "Kegoyangan gigi derajat 2–3, abses periodontal, atau resorpsi tulang alveolar lanjut.",
    },
    "coated tongue": {
        "nama_klinis": "Coated Tongue (Lidah Berselaput)",
        "awam": "Lapisan putih/kekuningan pada punggung lidah",
        "urgensi": "Rendah",
        "deskripsi": "Akumulasi debris keratin, sisa makanan, dan mikroorganisme di antara papila filiformis dorsum lidah.",
        "etiologi": "Higiene lidah kurang optimal, diet lunak, xerostomia, dehidrasi, atau bernapas melalui mulut.",
        "tatalaksana": "Pembersihan dorsum lidah secara rutin dengan tongue scraper, hidrasi cukup, dan evaluasi aliran saliva.",
        "banding": "Kandidiasis pseudomembranosa akut, oral hairy leukoplakia, leukoplakia homogen.",
        "red_flag": "Plak putih yang tidak dapat dikerok atau meninggalkan dasar eritematosa berdarah.",
    },
    "cheek biting": {
        "nama_klinis": "Morsicatio Buccarum (Cheek Biting)",
        "awam": "Lesi putih kasar akibat kebiasaan menggigit pipi bagian dalam",
        "urgensi": "Rendah",
        "deskripsi": "Hiperkeratosis friksional berbatas difus dengan permukaan terkelupas (shredded) pada mukosa bukal.",
        "etiologi": "Kebiasaan parafungsi menggigit atau mengisap mukosa bukal berulang, sering terkait stres.",
        "tatalaksana": "Edukasi penghentian kebiasaan (habit breaking), penghalusan cusp gigi tajam, atau occlusal guard bila perlu.",
        "banding": "Lichen planus oral, leukoplakia, kandidiasis hiperplastik, white sponge nevus.",
        "red_flag": "Area indurasi terfiksasi atau lesi yang tidak membaik setelah kebiasaan parafungsi dihentikan.",
    },
    "torus palatinus": {
        "nama_klinis": "Torus Palatinus",
        "awam": "Penonjolan tulang jinak pada langit-langit mulut",
        "urgensi": "Rendah",
        "deskripsi": "Eksostosis tulang kortikal jinak di garis tengah palatum durum yang dilapisi mukosa normal.",
        "etiologi": "Variasi anatomis multifaktorial (genetik dan stres fungsional mastikasi).",
        "tatalaksana": "Tidak memerlukan perawatan bila asimtomatik; eksisi bedah hanya jika mengganggu pembuatan gigi tiruan atau sering tertrauma.",
        "banding": "Pleomorphic adenoma palatum, abses palatal, kista nasopalatina.",
        "red_flag": "Pertumbuhan progresif cepat, ulserasi mukosa di atasnya, atau nyeri tulang.",
    },
    "fordyce granules": {
        "nama_klinis": "Fordyce Granules",
        "awam": "Bintik-bintik kecil kekuningan normal pada mukosa pipi/bibir",
        "urgensi": "Rendah",
        "deskripsi": "Kelenjar sebasea ektopik multipel berukuran 1–2 mm berwarna kuning pucat pada mukosa bukal atau vermilion bibir.",
        "etiologi": "Variasi perkembangan fisiologis normal; bukan penyakit infeksi maupun neoplasma.",
        "tatalaksana": "Komunikasi, informasi, dan edukasi (KIE) bahwa kondisi ini normal dan tidak memerlukan tindakan medis.",
        "banding": "Kandidiasis mukosa ringan, milia, koloni bakteri superfisial.",
        "red_flag": "Tidak ada; rujuk hanya jika terdapat perubahan ulseratif atau massa submukosa yang membesar.",
    },
    "linea alba": {
        "nama_klinis": "Linea Alba Buccalis",
        "awam": "Garis putih horizontal pada mukosa pipi setinggi bidang gigitan",
        "urgensi": "Rendah",
        "deskripsi": "Garis hiperkeratosis friksional berwarna putih keabuan di sepanjang bidang oklusal mukosa bukal.",
        "etiologi": "Tekanan dan gesekan fisiologis antara mukosa bukal dengan permukaan bukal gigi posterior.",
        "tatalaksana": "Observasi dan edukasi pasien bahwa temuan ini merupakan variasi fisiologis normal.",
        "banding": "Lichen planus retikuler, morsicatio buccarum, leukoplakia.",
        "red_flag": "Bila meluas keluar bidang oklusal atau disertai eritema dan erosi.",
    },
}

# ---------- Groq AI Client Setup ----------
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")
GROQ_API_KEY = ""
try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")
except Exception:
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

GROQ_INIT_ERROR: Optional[str] = None
MODEL_AI = None
if Groq is not None and GROQ_API_KEY:
    try:
        MODEL_AI = Groq(api_key=GROQ_API_KEY)
    except Exception as _exc:
        GROQ_INIT_ERROR = str(_exc)


def _groq_state() -> dict[str, Any]:
    default = {
        "call_ok": MODEL_AI is not None,
        "last_error": "",
        "diagnostic": {"status": "SIAP" if MODEL_AI is not None else "TIDAK AKTIF"},
    }
    try:
        if "groq_state" not in st.session_state:
            st.session_state["groq_state"] = default
        return st.session_state["groq_state"]
    except Exception:
        return default


def groq_chat(messages: list[dict[str, str]], max_tokens: int = 1200) -> tuple[Optional[str], str]:
    state = _groq_state()
    if MODEL_AI is None:
        state["call_ok"] = False
        return None, "Groq client belum terinisialisasi."
    try:
        resp = MODEL_AI.chat.completions.create(
            model=GROQ_MODEL_NAME,
            messages=messages,
            temperature=0.25,
            max_tokens=max_tokens,
        )
        content = (resp.choices[0].message.content or "").strip()
        state["call_ok"] = True
        state["last_error"] = ""
        return content, ""
    except Exception as exc:
        err = str(exc)
        state["call_ok"] = False
        state["last_error"] = err
        return None, err


def test_groq_connection() -> tuple[bool, str]:
    state = _groq_state()
    if not GROQ_API_KEY:
        state["diagnostic"] = {"status": "API KEY KOSONG"}
        return False, "GROQ_API_KEY belum dikonfigurasi pada Secrets atau environment."
    if Groq is None:
        state["diagnostic"] = {"status": "SDK TIDAK ADA"}
        return False, "Paket Python `groq` belum terpasang."
    text, err = groq_chat([{"role": "user", "content": "Balas singkat: OK"}], max_tokens=16)
    if text:
        state["diagnostic"] = {"status": "BERHASIL"}
        return True, f"Koneksi Groq aktif ({GROQ_MODEL_NAME})."
    if "model" in err.lower() and ("not found" in err.lower() or "decommissioned" in err.lower()):
        state["diagnostic"] = {"status": "API OK, MODEL TIDAK TERSEDIA"}
    else:
        state["diagnostic"] = {"status": "KONEKSI GAGAL"}
    return False, f"Gagal terhubung ke Groq: {err}"


# ============================================================
# 2. TEMA & CSS (CLINICAL WORKSTATION DESIGN SYSTEM)
# ============================================================
THEMES: dict[str, dict[str, str]] = {
    "terang": {
        "bg": "#F4F6FA",
        "sidebar-bg": "#F7F8FC",
        "surface": "#FFFFFF",
        "surface2": "#F1F5F9",
        "surface3": "#E2E8F0",
        "border": "#E2E8F0",
        "border-strong": "#CBD5E1",
        "text": "#0F172A",
        "text-sec": "#334155",
        "muted": "#64748B",
        "primary": "#0284C7",
        "primary-hover": "#0369A1",
        "primary-soft": "#E0F2FE",
        "primary-border": "#BAE6FD",
        "on-primary": "#FFFFFF",
        "accent": "#0D9488",
        "accent-soft": "#CCFBF1",
        "ok": "#059669",
        "ok-soft": "#D1FAE5",
        "ok-border": "#A7F3D0",
        "warn": "#D97706",
        "warn-soft": "#FEF3C7",
        "warn-border": "#FDE68A",
        "danger": "#DC2626",
        "danger-soft": "#FEE2E2",
        "danger-border": "#FECACA",
        "nav-active-bg": "#FFFFFF",
        "nav-active-border": "#DCE3EC",
        "nav-active-text": "#0F172A",
        "shadow": "0 1px 3px rgba(15, 23, 42, 0.04)",
    },
    "gelap": {
        "bg": "#080D16",
        "sidebar-bg": "#0B111E",
        "surface": "#0E1624",
        "surface2": "#162135",
        "surface3": "#1E2D47",
        "border": "#22304A",
        "border-strong": "#324568",
        "text": "#F1F5F9",
        "text-sec": "#CBD5E1",
        "muted": "#8A9BB8",
        "primary": "#38BDF8",
        "primary-hover": "#7DD3FC",
        "primary-soft": "rgba(56, 189, 248, 0.14)",
        "primary-border": "rgba(56, 189, 248, 0.32)",
        "on-primary": "#061322",
        "accent": "#2DD4BF",
        "accent-soft": "rgba(45, 212, 191, 0.14)",
        "ok": "#34D399",
        "ok-soft": "rgba(52, 211, 153, 0.14)",
        "ok-border": "rgba(52, 211, 153, 0.32)",
        "warn": "#FBBF24",
        "warn-soft": "rgba(251, 191, 36, 0.14)",
        "warn-border": "rgba(251, 191, 36, 0.32)",
        "danger": "#F87171",
        "danger-soft": "rgba(248, 113, 113, 0.14)",
        "danger-border": "rgba(248, 113, 113, 0.32)",
        "nav-active-bg": "#162135",
        "nav-active-border": "rgba(56, 189, 248, 0.32)",
        "nav-active-text": "#38BDF8",
        "shadow": "0 2px 6px rgba(0, 0, 0, 0.32)",
    },
}

CSS_BASE = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&family=Plus+Jakarta+Sans:wght@600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text);
}
.stApp {
    background-color: var(--bg);
}
h1, h2, h3, h4 {
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: var(--text);
    letter-spacing: -0.02em;
}
.mono {
    font-family: 'JetBrains Mono', monospace;
}

/* Top Chrome & Main Container Spacing */
header[data-testid="stHeader"] {
    background: transparent !important;
    height: 2.5rem !important;
}
.stMainBlockContainer,
[data-testid="stAppViewBlockContainer"],
.block-container {
    padding-top: 2.6rem !important;
    padding-bottom: 2rem !important;
    max-width: 1340px !important;
}

/* Top Clinical Workstation Bar */
.workstation-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 10px 18px;
    margin-bottom: .85rem;
    box-shadow: var(--shadow);
}
.ws-left { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }
.ws-brand {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: .8rem;
    font-weight: 700;
    letter-spacing: .03em;
    color: var(--primary);
}
.ws-sep { color: var(--border-strong); font-size: .85rem; }
.ws-module { font-size: .83rem; font-weight: 600; color: var(--text); }
.ws-facility { font-size: .79rem; color: var(--muted); }
.ws-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }

.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 7px;
    font-family: 'JetBrains Mono', monospace;
    font-size: .69rem;
    font-weight: 500;
    background-color: var(--surface2);
    border: 1px solid var(--border);
    color: var(--text-sec);
}
.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background-color: var(--ok);
    display: inline-block;
}
.status-dot.warn { background-color: var(--warn); }
.status-dot.info { background-color: var(--primary); }

/* Top-Right Clinician Pill (Matches Reference Header) */
.clinician-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 3px 10px 3px 5px;
    border-radius: 999px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
}
.clinician-avatar {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    background-color: var(--primary-soft);
    border: 1px solid var(--primary-border);
    color: var(--primary);
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: .7rem;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.clinician-meta { line-height: 1.15; }
.clinician-name { font-size: .76rem; font-weight: 600; color: var(--text); }
.clinician-role { font-size: .65rem; color: var(--muted); }

/* Page Header */
.page-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 12px;
    padding-bottom: 12px;
    margin-bottom: .55rem;
    border-bottom: 1px solid var(--border);
}
.page-head h1 { margin: 0 0 3px 0; font-size: 1.65rem; line-height: 1.2; }
.page-head p { color: var(--muted); margin: 0; font-size: .86rem; max-width: 74ch; line-height: 1.5; }

/* Card Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--surface);
    border-radius: 12px;
    box-shadow: var(--shadow);
}
[data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] { gap: .85rem; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
    border-color: var(--border) !important;
}

[data-testid="stHorizontalBlock"] { gap: 1rem; align-items: stretch; }

/* Reference-Style KPI Metric Cards */
.kpi {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    height: 100%;
    box-shadow: var(--shadow);
}
.kpi-top {
    display: flex;
    align-items: center;
    gap: 11px;
}
.kpi-icon {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.kpi-icon.blue  { background-color: var(--primary-soft); color: var(--primary); }
.kpi-icon.teal  { background-color: var(--accent-soft);  color: var(--accent); }
.kpi-icon.green { background-color: var(--ok-soft);      color: var(--ok); }
.kpi-icon.amber { background-color: var(--warn-soft);    color: var(--warn); }
.kpi-icon.red   { background-color: var(--danger-soft);  color: var(--danger); }
.kpi .label {
    color: var(--text);
    font-size: .8rem;
    font-weight: 600;
    margin: 0;
    line-height: 1.25;
}
.kpi .period {
    color: var(--muted);
    font-size: .69rem;
    margin: 2px 0 0 0;
}
.kpi .value {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.85rem;
    font-weight: 700;
    line-height: 1.15;
    margin: 14px 0 0 0;
    font-variant-numeric: tabular-nums;
}
.kpi .sub {
    color: var(--muted);
    font-size: .74rem;
    margin: 6px 0 0 0;
}

/* Horizontal Progress Bars (Ward Occupancy / Triage Stratification Style) */
.prog-row {
    padding: 8px 0;
    border-bottom: 1px solid var(--border);
}
.prog-row:last-child { border-bottom: none; padding-bottom: 2px; }
.prog-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: .8rem;
    margin-bottom: 6px;
}
.prog-title { font-weight: 600; color: var(--text); }
.prog-meta { font-family: 'JetBrains Mono', monospace; font-size: .72rem; color: var(--muted); }
.prog-track {
    width: 100%;
    height: 6px;
    border-radius: 999px;
    background-color: var(--surface2);
    overflow: hidden;
}
.prog-fill {
    height: 100%;
    border-radius: 999px;
    background-color: var(--primary);
}

/* Clinical Encounter Stepper */
.stepper {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    margin: 2px 0 10px 0;
}
.step-item {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 12px;
    display: flex;
    align-items: center;
    gap: 9px;
}
.step-item.done {
    border-color: var(--primary-border);
    background-color: var(--primary-soft);
}
.step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: .71rem;
    font-weight: 600;
    padding: 2px 6px;
    border-radius: 5px;
    background-color: var(--surface2);
    color: var(--muted);
    border: 1px solid var(--border);
}
.step-item.done .step-num {
    background-color: var(--primary);
    color: var(--on-primary);
    border-color: var(--primary);
}
.step-title { font-size: .78rem; font-weight: 600; color: var(--text); line-height: 1.25; }
.step-meta { font-size: .69rem; color: var(--muted); }

/* Patient Context Strip */
.patient-strip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
    border-left: 3px solid var(--primary);
    border-radius: 9px;
    padding: 10px 14px;
    margin: 4px 0 6px 0;
    font-size: .82rem;
}
.patient-strip strong { color: var(--text); }
.patient-strip .p-meta { color: var(--text-sec); }

/* Clinical Synthesis Callout */
.verdict {
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: 10px;
    background-color: var(--surface2);
    padding: 15px 18px;
    margin: 10px 0 12px 0;
}
.verdict .v-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
    gap: 8px;
    flex-wrap: wrap;
}
.verdict .title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: .85rem;
    text-transform: uppercase;
    letter-spacing: .04em;
    color: var(--primary);
    margin: 0;
}
.verdict .body { color: var(--text); font-size: .9rem; margin: 0; line-height: 1.65; }
.verdict.u-tinggi { border-left-color: var(--danger); }
.verdict.u-tinggi .title { color: var(--danger); }
.verdict.u-sedang { border-left-color: var(--warn); }
.verdict.u-sedang .title { color: var(--warn); }
.verdict.u-rendah { border-left-color: var(--ok); }
.verdict.u-rendah .title { color: var(--ok); }

/* Clinical Status Badges */
.pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 9px;
    border-radius: 6px;
    font-size: .71rem;
    font-weight: 600;
    letter-spacing: .01em;
    border: 1px solid transparent;
    white-space: nowrap;
}
.pill.low  { background-color: var(--ok-soft);     color: var(--ok);     border-color: var(--ok-border); }
.pill.med  { background-color: var(--warn-soft);   color: var(--warn);   border-color: var(--warn-border); }
.pill.high { background-color: var(--danger-soft); color: var(--danger); border-color: var(--danger-border); }
.pill.info { background-color: var(--primary-soft); color: var(--primary); border-color: var(--primary-border); }
.pill.neutral { background-color: var(--surface2); color: var(--text-sec); border-color: var(--border); }

/* Detection & Telemetry Rows */
.det-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
    padding: 10px 2px;
    border-bottom: 1px solid var(--border);
}
.det-row:last-child { border-bottom: none; }
.det-name { font-weight: 600; font-size: .87rem; color: var(--text); }
.det-sub { color: var(--muted); font-size: .75rem; margin-top: 2px; }
.meter {
    height: 6px;
    border-radius: 3px;
    background-color: var(--surface3);
    width: 112px;
    overflow: hidden;
}
.meter > span { display: block; height: 100%; background-color: var(--primary); border-radius: 3px; }

/* Bedside Vital Signs Telemetry Strip */
.vital-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
    gap: 10px;
    margin: 4px 0 6px 0;
}
.vital-cell {
    border: 1px solid var(--border);
    border-radius: 10px;
    background-color: var(--surface);
    padding: 10px 13px;
    box-shadow: var(--shadow);
}
.vital-cell .vlabel {
    color: var(--muted);
    font-size: .68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .04em;
    margin: 0;
}
.vital-cell .vvalue {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 600;
    margin: 5px 0 0 0;
    font-variant-numeric: tabular-nums;
    color: var(--text);
}

/* ============================================================
   SIDEBAR: UNIFORM PRECISION RHYTHM (MATCHES REFERENCE IMAGE)
   ============================================================ */
section[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border) !important;
    min-width: 244px !important;
    max-width: 256px !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
    height: 0.75rem !important;
    min-height: 0.75rem !important;
    padding: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 0.65rem 0.85rem 1rem 0.85rem !important;
}
/* Zero out all implicit wrapper spacing so vertical rhythm is 100% deterministic */
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 3px !important;
}
section[data-testid="stSidebar"] [data-testid="stElementContainer"],
section[data-testid="stSidebar"] .element-container,
section[data-testid="stSidebar"] [data-testid="stMarkdown"] {
    margin: 0 !important;
    padding: 0 !important;
}
section[data-testid="stSidebar"] [data-testid="stMarkdown"] p {
    margin: 0 !important;
}

/* Sidebar Brand Header */
.brand-box {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 6px 14px 6px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2px;
}
.brand-mark-box {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    background: linear-gradient(135deg, var(--primary), var(--accent));
    color: #FFFFFF;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 1.15rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 2px 6px rgba(2, 132, 199, 0.25);
}
.brand-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 700;
    font-size: 1.02rem;
    letter-spacing: -0.01em;
    color: var(--text);
    line-height: 1.15;
}
.brand-sub {
    color: var(--muted);
    font-size: .67rem;
    margin-top: 1px;
}

/* Section Headers (MAIN / MANAGEMENT / COMPANY style) */
.nav-section {
    font-size: .64rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: .08em;
    color: var(--muted);
    padding: 0 10px;
    margin-top: 18px;
    margin-bottom: 4px;
    line-height: 1.2;
}
.nav-section.first {
    margin-top: 12px;
}

/* Uniform 36px Navigation Buttons */
section[data-testid="stSidebar"] div[data-testid="stButton"] button {
    width: 100% !important;
    height: 36px !important;
    min-height: 36px !important;
    max-height: 36px !important;
    padding: 0 12px !important;
    border-radius: 8px !important;
    border: 1px solid transparent !important;
    background-color: transparent !important;
    box-shadow: none !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    text-align: left !important;
    gap: 10px !important;
    transition: background-color .12s ease, color .12s ease, border-color .12s ease;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button > div,
section[data-testid="stSidebar"] div[data-testid="stButton"] button [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] div[data-testid="stButton"] button p {
    width: auto !important;
    text-align: left !important;
    justify-content: flex-start !important;
    font-size: .82rem !important;
    font-weight: 500 !important;
    color: var(--text-sec) !important;
    margin: 0 !important;
    line-height: 1.2 !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {
    background-color: var(--surface2) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover p {
    color: var(--text) !important;
}

/* Active Sidebar Item (Crisp White Pill Card like 'Dashboard' in Reference) */
section[data-testid="stSidebar"] div[data-testid="stButton"] button[data-testid="stBaseButton-primary"],
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] {
    background-color: var(--nav-active-bg) !important;
    border: 1px solid var(--nav-active-border) !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06) !important;
}
section[data-testid="stSidebar"] div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] p,
section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] p {
    color: var(--nav-active-text) !important;
    font-weight: 600 !important;
}

/* Crisp Fixed-Width SVG Icons for Sidebar Menu Items */
section[data-testid="stSidebar"] [class*="st-key-nav_"] button::before {
    content: "";
    width: 16px;
    height: 16px;
    flex-shrink: 0;
    background-color: var(--muted);
    -webkit-mask-size: contain;
    mask-size: contain;
    -webkit-mask-repeat: no-repeat;
    mask-repeat: no-repeat;
    -webkit-mask-position: center;
    mask-position: center;
    transition: background-color .12s ease;
}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button:hover::before {
    background-color: var(--text);
}
section[data-testid="stSidebar"] [class*="st-key-nav_"] button[data-testid="stBaseButton-primary"]::before,
section[data-testid="stSidebar"] [class*="st-key-nav_"] button[kind="primary"]::before {
    background-color: var(--primary);
}

.st-key-nav_Ringkasan button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1.5'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1.5'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1.5'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1.5'/%3E%3C/svg%3E");
}
.st-key-nav_Skrining button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M22 12h-4l-3 9L9 3l-3 9H2'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M22 12h-4l-3 9L9 3l-3 9H2'/%3E%3C/svg%3E");
}
.st-key-nav_Pasien button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/%3E%3Ccircle cx='9' cy='7' r='4'/%3E%3Cpath d='M22 21v-2a4 4 0 0 0-3-3.87'/%3E%3Cpath d='M16 3.13a4 4 0 0 1 0 7.75'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/%3E%3Ccircle cx='9' cy='7' r='4'/%3E%3Cpath d='M22 21v-2a4 4 0 0 0-3-3.87'/%3E%3Cpath d='M16 3.13a4 4 0 0 1 0 7.75'/%3E%3C/svg%3E");
}
.st-key-nav_Rekam_medis button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='16' y1='13' x2='8' y2='13'/%3E%3Cline x1='16' y1='17' x2='8' y2='17'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='16' y1='13' x2='8' y2='13'/%3E%3Cline x1='16' y1='17' x2='8' y2='17'/%3E%3C/svg%3E");
}
.st-key-nav_Analitik button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='20' x2='18' y2='10'/%3E%3Cline x1='12' y1='20' x2='12' y2='4'/%3E%3Cline x1='6' y1='20' x2='6' y2='14'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cline x1='18' y1='20' x2='18' y2='10'/%3E%3Cline x1='12' y1='20' x2='12' y2='4'/%3E%3Cline x1='6' y1='20' x2='6' y2='14'/%3E%3C/svg%3E");
}
.st-key-nav_Ensiklopedia button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 19.5A2.5 2.5 0 0 1 6.5 17H20'/%3E%3Cpath d='M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4 19.5A2.5 2.5 0 0 1 6.5 17H20'/%3E%3Cpath d='M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z'/%3E%3C/svg%3E");
}
.st-key-nav_Pengaturan button::before {
    -webkit-mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E");
    mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E");
}

/* Sidebar Bottom Utility Footer */
.sidebar-sep {
    border-top: 1px solid var(--border);
    margin: 18px 0 10px 0;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] {
    gap: .45rem !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] div[data-testid="stButton"] button {
    justify-content: center !important;
    text-align: center !important;
    border: 1px solid var(--border-strong) !important;
    background-color: var(--surface) !important;
    color: var(--text) !important;
    height: 34px !important;
    min-height: 34px !important;
    padding: 0 8px !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] button p {
    text-align: center !important;
    justify-content: center !important;
    font-size: .75rem !important;
    font-weight: 600 !important;
    color: var(--text) !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] button:hover {
    border-color: var(--primary) !important;
    background-color: var(--primary-soft) !important;
}
section[data-testid="stSidebar"] [data-testid="stHorizontalBlock"] button:hover p {
    color: var(--primary) !important;
}

/* ============================================================
   MAIN CONTENT BUTTONS (LIGHT & DARK SAFE)
   ============================================================ */
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-secondary"],
.stApp [data-testid="stMain"] button[kind="secondary"],
.stApp [data-testid="stMain"] .stDownloadButton > button {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: .82rem !important;
    padding: .46rem .95rem !important;
    border: 1px solid var(--border-strong) !important;
    background-color: var(--surface) !important;
    color: var(--text) !important;
    box-shadow: var(--shadow);
    transition: all .14s ease;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-secondary"] p,
.stApp [data-testid="stMain"] button[kind="secondary"] p,
.stApp [data-testid="stMain"] .stDownloadButton > button p {
    color: var(--text) !important;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover,
.stApp [data-testid="stMain"] button[kind="secondary"]:hover,
.stApp [data-testid="stMain"] .stDownloadButton > button:hover {
    border-color: var(--primary) !important;
    background-color: var(--primary-soft) !important;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover p,
.stApp [data-testid="stMain"] button[kind="secondary"]:hover p,
.stApp [data-testid="stMain"] .stDownloadButton > button:hover p {
    color: var(--primary) !important;
}

.stApp [data-testid="stMain"] button[data-testid="stBaseButton-primary"],
.stApp [data-testid="stMain"] button[kind="primary"] {
    border-radius: 9px !important;
    font-weight: 600 !important;
    font-size: .82rem !important;
    padding: .46rem .95rem !important;
    background-color: var(--primary) !important;
    color: var(--on-primary) !important;
    border: 1px solid var(--primary) !important;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-primary"] p,
.stApp [data-testid="stMain"] button[kind="primary"] p {
    color: var(--on-primary) !important;
}
.stApp [data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover,
.stApp [data-testid="stMain"] button[kind="primary"]:hover {
    background-color: var(--primary-hover) !important;
    border-color: var(--primary-hover) !important;
}

button:focus-visible, a:focus-visible, input:focus-visible {
    outline: 2px solid var(--primary) !important;
    outline-offset: 2px;
}

/* Inputs */
input, textarea, [data-baseweb="select"] > div {
    border-radius: 9px !important;
    background-color: var(--surface) !important;
    color: var(--text) !important;
    border-color: var(--border) !important;
    font-size: .86rem !important;
}
[data-testid="stWidgetLabel"] p {
    font-size: .79rem;
    font-weight: 600;
    color: var(--text-sec);
    margin-bottom: .16rem;
}
[data-testid="stForm"] [data-testid="stVerticalBlock"] { gap: .8rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    border-bottom: 1px solid var(--border);
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px 8px 0 0;
    padding: 8px 16px;
    font-weight: 600;
    font-size: .83rem;
    color: var(--muted);
}
.stTabs [aria-selected="true"] {
    color: var(--primary) !important;
    background-color: var(--primary-soft) !important;
    border-bottom: 2px solid var(--primary) !important;
}
.stTabs [data-baseweb="tab-panel"] { padding-top: .95rem; }

/* Expanders & Tables */
[data-testid="stExpander"] {
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    background-color: var(--surface);
    margin-bottom: .15rem;
}
[data-testid="stExpander"] summary { padding: .52rem .85rem !important; }
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
}
hr { border-color: var(--border); margin: .85rem 0; }
[data-testid="stCameraInput"] button { border-radius: 8px !important; }

/* Hospital Login Portal */
.login-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 11px 20px;
    margin-bottom: 1.3rem;
    box-shadow: var(--shadow);
}
.login-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 4px 10px;
    border-radius: 6px;
    background-color: var(--primary-soft);
    border: 1px solid var(--primary-border);
    color: var(--primary);
    font-family: 'JetBrains Mono', monospace;
    font-size: .71rem;
    font-weight: 600;
    letter-spacing: .04em;
    text-transform: uppercase;
    margin-bottom: 12px;
}
.auth-title {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 2.5rem;
    font-weight: 700;
    color: var(--text);
    letter-spacing: -.035em;
    line-height: 1.06;
    margin: 0;
}
.auth-title span { color: var(--primary); }
.auth-sub {
    font-size: 1rem;
    color: var(--text-sec);
    margin: 8px 0 0 0;
    font-weight: 600;
}
.auth-lede {
    color: var(--muted);
    font-size: .89rem;
    margin: 10px 0 0 0;
    max-width: 56ch;
    line-height: 1.62;
}
.spec-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 11px;
    margin: 20px 0 0 0;
}
.spec-card {
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 15px;
    box-shadow: var(--shadow);
}
.spec-code {
    font-family: 'JetBrains Mono', monospace;
    font-size: .68rem;
    font-weight: 600;
    color: var(--primary);
    text-transform: uppercase;
    letter-spacing: .03em;
}
.spec-title {
    font-size: .85rem;
    font-weight: 600;
    color: var(--text);
    margin-top: 4px;
}
.spec-desc {
    font-size: .76rem;
    color: var(--muted);
    margin-top: 3px;
    line-height: 1.45;
}
.pipeline-box {
    margin-top: 16px;
    background-color: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    box-shadow: var(--shadow);
}
.pipeline-head {
    font-family: 'JetBrains Mono', monospace;
    font-size: .68rem;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: .04em;
    margin-bottom: 10px;
}
.pipeline-steps {
    display: grid;
    grid-template-columns: 1fr auto 1fr auto 1fr;
    align-items: center;
    gap: 8px;
}
.pipe-node {
    background-color: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 11px;
}
.pipe-node.primary {
    background-color: var(--primary-soft);
    border-color: var(--primary-border);
}
.pipe-node.accent {
    background-color: var(--accent-soft);
    border-color: var(--ok-border);
}
.pipe-tag {
    font-family: 'JetBrains Mono', monospace;
    font-size: .7rem;
    font-weight: 600;
    color: var(--primary);
}
.pipe-node.accent .pipe-tag { color: var(--accent); }
.pipe-lbl {
    font-size: .75rem;
    color: var(--text-sec);
    margin-top: 2px;
}
.pipe-arrow {
    font-family: 'JetBrains Mono', monospace;
    color: var(--muted);
    font-weight: 600;
    font-size: .85rem;
}
.login-security-note {
    margin-top: 12px;
    padding: 10px 13px;
    border-radius: 8px;
    background-color: var(--surface2);
    border: 1px solid var(--border);
    font-size: .76rem;
    color: var(--muted);
    line-height: 1.48;
}

@media (max-width: 900px) {
    .stepper { grid-template-columns: 1fr 1fr; }
    .spec-grid { grid-template-columns: 1fr; }
    .pipeline-steps { grid-template-columns: 1fr; }
    .pipe-arrow { display: none; }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important; animation: none !important; } }
footer, #MainMenu { visibility: hidden; }
"""


def theme_css(theme_name: str) -> str:
    tokens = THEMES.get(theme_name, THEMES["terang"])
    root = ":root{\n" + "\n".join(f"  --{k}: {v};" for k, v in tokens.items()) + "\n}"
    return f"<style>{root}\n{CSS_BASE}</style>"


# ============================================================
# 3. LAPISAN DATABASE
# ============================================================
def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    IMG_DIR.mkdir(parents=True, exist_ok=True)


def get_conn() -> sqlite3.Connection:
    ensure_dirs()
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id           TEXT PRIMARY KEY,
    username     TEXT UNIQUE NOT NULL,
    pw_hash      TEXT NOT NULL,
    pw_salt      TEXT NOT NULL,
    iterations   INTEGER NOT NULL DEFAULT 200000,
    full_name    TEXT NOT NULL,
    role         TEXT,
    institution  TEXT,
    is_admin     INTEGER NOT NULL DEFAULT 0,
    theme        TEXT NOT NULL DEFAULT 'terang',
    pref         TEXT NOT NULL DEFAULT '{}',
    created_at   TEXT NOT NULL,
    last_login   TEXT
);

CREATE TABLE IF NOT EXISTS patients (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    code        TEXT NOT NULL,
    name        TEXT NOT NULL,
    birth_year  INTEGER,
    sex         TEXT,
    contact     TEXT,
    med_history TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE(user_id, code),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS exams (
    id            TEXT PRIMARY KEY,
    user_id       TEXT NOT NULL,
    patient_id    TEXT,
    created_at    TEXT NOT NULL,
    exam_date     TEXT NOT NULL,
    model_version TEXT,
    conf_thr      REAL,
    iou_thr       REAL,
    file_name     TEXT,
    image_path    TEXT,
    annot_path    TEXT,
    n_detections  INTEGER DEFAULT 0,
    max_conf      REAL DEFAULT 0,
    urgency       TEXT,
    synthesis     TEXT,
    o_onset       TEXT, l_location TEXT, d_duration TEXT, c_character TEXT,
    a_aggravating TEXT, r_relieving TEXT, t_timing TEXT, s_severity INTEGER DEFAULT 0,
    bp_systolic   INTEGER, bp_diastolic INTEGER, pulse_rate INTEGER, resp_rate INTEGER,
    weight_kg     REAL, height_cm REAL, bmi REAL,
    ai_provider   TEXT, ai_model TEXT, ai_pipeline_version TEXT, knowledge_version TEXT,
    agent1_json   TEXT, agent2_json TEXT,
    clinician_note TEXT,
    is_demo       INTEGER DEFAULT 0,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id         TEXT PRIMARY KEY,
    exam_id    TEXT NOT NULL,
    user_id    TEXT NOT NULL,
    label      TEXT NOT NULL,
    confidence REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    FOREIGN KEY(exam_id) REFERENCES exams(id) ON DELETE CASCADE,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS activity (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT,
    ts      TEXT NOT NULL,
    action  TEXT NOT NULL,
    detail  TEXT
);

CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);

CREATE INDEX IF NOT EXISTS ix_exams_user ON exams(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS ix_det_user ON detections(user_id, label);
CREATE INDEX IF NOT EXISTS ix_pat_user ON patients(user_id, name);
"""

EXAM_VITAL_COLUMNS = {
    "bp_systolic": "INTEGER", "bp_diastolic": "INTEGER", "pulse_rate": "INTEGER",
    "resp_rate": "INTEGER", "weight_kg": "REAL", "height_cm": "REAL", "bmi": "REAL",
    "ai_provider": "TEXT", "ai_model": "TEXT", "ai_pipeline_version": "TEXT",
    "knowledge_version": "TEXT", "agent1_json": "TEXT", "agent2_json": "TEXT",
}


def _ensure_exam_vital_columns(conn: sqlite3.Connection) -> None:
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(exams)")}
    for col, sqltype in EXAM_VITAL_COLUMNS.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE exams ADD COLUMN {col} {sqltype}")


def init_db() -> None:
    with closing(get_conn()) as conn:
        conn.executescript(SCHEMA)
        _ensure_exam_vital_columns(conn)
        conn.commit()


def meta_get(key: str) -> Optional[str]:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT v FROM meta WHERE k=?", (key,)).fetchone()
        return row["v"] if row else None


def meta_set(key: str, value: str) -> None:
    with closing(get_conn()) as conn:
        conn.execute("INSERT INTO meta(k,v) VALUES(?,?) ON CONFLICT(k) DO UPDATE SET v=excluded.v", (key, value))
        conn.commit()


def log_activity(user_id: Optional[str], action: str, detail: str = "") -> None:
    with closing(get_conn()) as conn:
        conn.execute(
            "INSERT INTO activity(user_id, ts, action, detail) VALUES(?,?,?,?)",
            (user_id, datetime.now().isoformat(timespec="seconds"), action, detail),
        )
        conn.commit()


# ---------- Autentikasi ----------
def hash_password(password: str, salt: Optional[str] = None, iterations: int = 200_000) -> tuple[str, str, int]:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations)
    return dk.hex(), salt, iterations


def password_issues(pw: str) -> list[str]:
    issues = []
    if len(pw) < 8:
        issues.append("minimal 8 karakter")
    if pw.isdigit() or pw.isalpha():
        issues.append("gabungkan huruf dan angka")
    if pw.lower() in {"password", "12345678", "qwerty123", "mammouth"}:
        issues.append("terlalu umum")
    return issues


def create_user(username: str, password: str, full_name: str, role: str, institution: str = "") -> tuple[bool, str]:
    username = username.strip().lower()
    if not username.isidentifier() and not username.replace(".", "").replace("_", "").isalnum():
        return False, "Username hanya boleh berisi huruf, angka, titik, dan garis bawah."
    if len(username) < 3:
        return False, "Username minimal 3 karakter."
    issues = password_issues(password)
    if issues:
        return False, "Kata sandi " + ", ".join(issues) + "."

    pw_hash, salt, iters = hash_password(password)
    with closing(get_conn()) as conn:
        first_user = conn.execute("SELECT COUNT(*) c FROM users").fetchone()["c"] == 0
        try:
            conn.execute(
                """INSERT INTO users(id, username, pw_hash, pw_salt, iterations, full_name, role,
                                     institution, is_admin, theme, pref, created_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    uuid.uuid4().hex, username, pw_hash, salt, iters, full_name.strip(),
                    role.strip() or "Klinisi", institution.strip(), 1 if first_user else 0,
                    "terang", "{}", datetime.now().isoformat(timespec="seconds"),
                ),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            return False, "Username sudah dipakai. Pilih yang lain."
    log_activity(None, "register", username)
    return True, "Akun dibuat. Silakan masuk."


def verify_login(username: str, password: str) -> Optional[sqlite3.Row]:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT * FROM users WHERE username=?", (username.strip().lower(),)).fetchone()
        if row is None:
            return None

        ok = False
        if row["iterations"] == 0:
            ok = hmac.compare_digest(row["pw_hash"], hashlib.sha256(password.encode()).hexdigest())
            if ok:
                new_hash, new_salt, iters = hash_password(password)
                conn.execute(
                    "UPDATE users SET pw_hash=?, pw_salt=?, iterations=? WHERE id=?",
                    (new_hash, new_salt, iters, row["id"]),
                )
        else:
            calc, _, _ = hash_password(password, row["pw_salt"], row["iterations"])
            ok = hmac.compare_digest(calc, row["pw_hash"])

        if not ok:
            return None

        conn.execute("UPDATE users SET last_login=? WHERE id=?", (datetime.now().isoformat(timespec="seconds"), row["id"]))
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE id=?", (row["id"],)).fetchone()
    log_activity(row["id"], "login", username)
    return row


def change_password(user_id: str, old_pw: str, new_pw: str) -> tuple[bool, str]:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        if row is None:
            return False, "Akun tidak ditemukan."
        if row["iterations"] == 0:
            ok = hmac.compare_digest(row["pw_hash"], hashlib.sha256(old_pw.encode()).hexdigest())
        else:
            calc, _, _ = hash_password(old_pw, row["pw_salt"], row["iterations"])
            ok = hmac.compare_digest(calc, row["pw_hash"])
        if not ok:
            return False, "Kata sandi lama tidak cocok."
        issues = password_issues(new_pw)
        if issues:
            return False, "Kata sandi baru " + ", ".join(issues) + "."
        h, s, i = hash_password(new_pw)
        conn.execute("UPDATE users SET pw_hash=?, pw_salt=?, iterations=? WHERE id=?", (h, s, i, user_id))
        conn.commit()
    log_activity(user_id, "ganti_sandi", "")
    return True, "Kata sandi diperbarui."


def update_profile(user_id: str, full_name: str, role: str, institution: str) -> None:
    with closing(get_conn()) as conn:
        conn.execute(
            "UPDATE users SET full_name=?, role=?, institution=? WHERE id=?",
            (full_name.strip(), role.strip(), institution.strip(), user_id),
        )
        conn.commit()


def set_user_pref(user_id: str, **kwargs) -> None:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT pref, theme FROM users WHERE id=?", (user_id,)).fetchone()
        if row is None:
            return
        pref = json.loads(row["pref"] or "{}")
        theme = kwargs.pop("theme", None)
        pref.update(kwargs)
        if theme:
            conn.execute("UPDATE users SET pref=?, theme=? WHERE id=?", (json.dumps(pref), theme, user_id))
        else:
            conn.execute("UPDATE users SET pref=? WHERE id=?", (json.dumps(pref), user_id))
        conn.commit()


def get_user(user_id: str) -> Optional[sqlite3.Row]:
    with closing(get_conn()) as conn:
        return conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()


# ---------- Pasien ----------
def list_patients(user_id: str) -> pd.DataFrame:
    with closing(get_conn()) as conn:
        return pd.read_sql(
            """SELECT p.*, (SELECT COUNT(*) FROM exams e WHERE e.patient_id = p.id) AS n_exams,
                      (SELECT MAX(e.exam_date) FROM exams e WHERE e.patient_id = p.id) AS last_exam
               FROM patients p WHERE p.user_id = ? ORDER BY p.name COLLATE NOCASE""",
            conn, params=(user_id,),
        )


def add_patient(user_id: str, code: str, name: str, birth_year, sex: str, contact: str, med: str) -> tuple[bool, str]:
    if not name.strip():
        return False, "Nama pasien wajib diisi."
    code = (code or "").strip() or f"RM-{secrets.token_hex(2).upper()}"
    with closing(get_conn()) as conn:
        try:
            conn.execute(
                """INSERT INTO patients(id,user_id,code,name,birth_year,sex,contact,med_history,created_at)
                   VALUES(?,?,?,?,?,?,?,?,?)""",
                (uuid.uuid4().hex, user_id, code, name.strip(), birth_year or None, sex,
                 contact.strip(), med.strip(), datetime.now().isoformat(timespec="seconds")),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            return False, f"Nomor rekam medis “{code}” sudah dipakai di akun ini."
    log_activity(user_id, "pasien_baru", code)
    return True, f"Pasien {name.strip()} tersimpan."


def update_patient(user_id: str, pid: str, **fields) -> None:
    allowed = ["code", "name", "birth_year", "sex", "contact", "med_history"]
    sets = [f"{k}=?" for k in fields if k in allowed]
    vals = [fields[k] for k in fields if k in allowed]
    if not sets:
        return
    with closing(get_conn()) as conn:
        conn.execute(f"UPDATE patients SET {', '.join(sets)} WHERE id=? AND user_id=?", (*vals, pid, user_id))
        conn.commit()


def delete_patient(user_id: str, pid: str) -> None:
    with closing(get_conn()) as conn:
        conn.execute("DELETE FROM patients WHERE id=? AND user_id=?", (pid, user_id))
        conn.commit()
    log_activity(user_id, "pasien_hapus", pid)


# ---------- Pemeriksaan ----------
def save_exam(user_id: str, exam: dict, detections: list[dict]) -> str:
    exam_id = exam.get("id") or uuid.uuid4().hex
    call_ok = _groq_state()["call_ok"]
    with closing(get_conn()) as conn:
        conn.execute(
            """INSERT INTO exams(id,user_id,patient_id,created_at,exam_date,model_version,conf_thr,iou_thr,
                                 file_name,image_path,annot_path,n_detections,max_conf,urgency,synthesis,
                                 o_onset,l_location,d_duration,c_character,a_aggravating,r_relieving,t_timing,
                                 s_severity,bp_systolic,bp_diastolic,pulse_rate,resp_rate,weight_kg,height_cm,bmi,
                                 ai_provider,ai_model,ai_pipeline_version,knowledge_version,agent1_json,agent2_json,
                                 clinician_note,is_demo)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                exam_id, user_id, exam.get("patient_id"), datetime.now().isoformat(timespec="seconds"),
                exam.get("exam_date", datetime.now().strftime("%Y-%m-%d")), exam.get("model_version"),
                exam.get("conf_thr"), exam.get("iou_thr"), exam.get("file_name"), exam.get("image_path"),
                exam.get("annot_path"), len(detections), exam.get("max_conf", 0.0), exam.get("urgency"),
                exam.get("synthesis"), exam.get("o_onset", "-"), exam.get("l_location", "-"),
                exam.get("d_duration", "-"), exam.get("c_character", "-"), exam.get("a_aggravating", "-"),
                exam.get("r_relieving", "-"), exam.get("t_timing", "-"), int(exam.get("s_severity", 0) or 0),
                exam.get("bp_systolic"), exam.get("bp_diastolic"), exam.get("pulse_rate"), exam.get("resp_rate"),
                exam.get("weight_kg"), exam.get("height_cm"), exam.get("bmi"),
                exam.get("ai_provider", "groq" if call_ok else "fallback"),
                exam.get("ai_model", GROQ_MODEL_NAME if call_ok else ""),
                exam.get("ai_pipeline_version", AI_PIPELINE_VERSION),
                exam.get("knowledge_version", KNOWLEDGE_VERSION),
                exam.get("agent1_json", ""), exam.get("agent2_json", ""),
                exam.get("clinician_note", ""), int(exam.get("is_demo", 0)),
            ),
        )
        for d in detections:
            conn.execute(
                "INSERT INTO detections(id,exam_id,user_id,label,confidence,x1,y1,x2,y2) VALUES(?,?,?,?,?,?,?,?,?)",
                (uuid.uuid4().hex, exam_id, user_id, d["label"], float(d["confidence"]),
                 d.get("x1"), d.get("y1"), d.get("x2"), d.get("y2")),
            )
        conn.commit()
    return exam_id


def load_exams(user_id: str, patient_id: Optional[str] = None) -> pd.DataFrame:
    with closing(get_conn()) as conn:
        q = """SELECT e.*, p.name AS patient_name, p.code AS patient_code,
                      (SELECT GROUP_CONCAT(d.label, ', ') FROM detections d WHERE d.exam_id = e.id) AS labels
               FROM exams e LEFT JOIN patients p ON p.id = e.patient_id
               WHERE e.user_id = ?"""
        params: list = [user_id]
        if patient_id:
            q += " AND e.patient_id = ?"
            params.append(patient_id)
        q += " ORDER BY e.created_at DESC"
        return pd.read_sql(q, conn, params=tuple(params))


def load_detections(user_id: str) -> pd.DataFrame:
    with closing(get_conn()) as conn:
        return pd.read_sql(
            """SELECT d.*, e.exam_date, e.s_severity, e.model_version, e.is_demo, e.patient_id
               FROM detections d JOIN exams e ON e.id = d.exam_id
               WHERE d.user_id = ?""",
            conn, params=(user_id,),
        )


def get_exam(user_id: str, exam_id: str) -> Optional[dict]:
    with closing(get_conn()) as conn:
        row = conn.execute(
            """SELECT e.*, p.name AS patient_name, p.code AS patient_code, p.birth_year, p.sex
               FROM exams e LEFT JOIN patients p ON p.id = e.patient_id
               WHERE e.id=? AND e.user_id=?""",
            (exam_id, user_id),
        ).fetchone()
        if row is None:
            return None
        dets = conn.execute(
            "SELECT label, confidence FROM detections WHERE exam_id=? AND user_id=? ORDER BY confidence DESC",
            (exam_id, user_id),
        ).fetchall()
    out = dict(row)
    out["detections"] = [dict(d) for d in dets]
    return out


def delete_exam(user_id: str, exam_id: str) -> None:
    with closing(get_conn()) as conn:
        row = conn.execute("SELECT image_path, annot_path FROM exams WHERE id=? AND user_id=?", (exam_id, user_id)).fetchone()
        conn.execute("DELETE FROM exams WHERE id=? AND user_id=?", (exam_id, user_id))
        conn.commit()
    if row:
        for p in (row["image_path"], row["annot_path"]):
            try:
                if p and Path(p).exists():
                    Path(p).unlink()
            except OSError:
                pass
    log_activity(user_id, "periksa_hapus", exam_id)


def wipe_user_data(user_id: str) -> None:
    with closing(get_conn()) as conn:
        conn.execute("DELETE FROM detections WHERE user_id=?", (user_id,))
        conn.execute("DELETE FROM exams WHERE user_id=?", (user_id,))
        conn.execute("DELETE FROM patients WHERE user_id=?", (user_id,))
        conn.commit()
    folder = IMG_DIR / user_id
    if folder.exists():
        for f in folder.glob("*"):
            try:
                f.unlink()
            except OSError:
                pass
        try:
            folder.rmdir()
        except OSError:
            pass
    log_activity(user_id, "hapus_semua_data", "")


def delete_account(user_id: str) -> None:
    wipe_user_data(user_id)
    with closing(get_conn()) as conn:
        conn.execute("DELETE FROM users WHERE id=?", (user_id,))
        conn.commit()


def migrate_legacy() -> Optional[str]:
    if meta_get("legacy_migrated") == "1" or not LEGACY_DB.exists() or LEGACY_DB.resolve() == DB_FILE.resolve():
        return None
    try:
        with closing(sqlite3.connect(LEGACY_DB)) as old:
            old.row_factory = sqlite3.Row
            tables = {r["name"] for r in old.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"users", "emr_logs"} <= tables:
                meta_set("legacy_migrated", "1")
                return None

            with closing(get_conn()) as conn:
                id_map: dict[str, str] = {}
                n_user = n_exam = 0
                for u in old.execute("SELECT * FROM users"):
                    exists = conn.execute("SELECT id FROM users WHERE username=?", (u["username"],)).fetchone()
                    if exists:
                        id_map[u["username"]] = exists["id"]
                        continue
                    uid = uuid.uuid4().hex
                    id_map[u["username"]] = uid
                    conn.execute(
                        """INSERT INTO users(id,username,pw_hash,pw_salt,iterations,full_name,role,institution,
                                             is_admin,theme,pref,created_at)
                           VALUES(?,?,?,?,0,?,?,'',0,'terang','{}',?)""",
                        (uid, u["username"], u["password"], "", u["full_name"], u["role"],
                         datetime.now().isoformat(timespec="seconds")),
                    )
                    n_user += 1

                for r in old.execute("SELECT * FROM emr_logs"):
                    uid = id_map.get(r["user_id"])
                    if not uid:
                        continue
                    exam_id = uuid.uuid4().hex
                    label = (r["lesi_terdeteksi"] or "").strip()
                    conf = float(r["confidence"] or 0)
                    has_det = bool(label and label.lower() != "tidak terdeteksi")
                    conn.execute(
                        """INSERT INTO exams(id,user_id,patient_id,created_at,exam_date,model_version,conf_thr,iou_thr,
                                             file_name,image_path,annot_path,n_detections,max_conf,urgency,synthesis,
                                             o_onset,l_location,d_duration,c_character,a_aggravating,r_relieving,
                                             t_timing,s_severity,clinician_note,is_demo)
                           VALUES(?,?,NULL,?,?,?,NULL,NULL,?,NULL,NULL,?,?,?,?,?,?,?,?,?,?,?,?,'',0)""",
                        (exam_id, uid, f"{r['tanggal']}T{r['waktu']}", r["tanggal"], r["model_version"],
                         r["nama_file"], 1 if has_det else 0, conf,
                         LESION_INFO.get(label.lower(), {}).get("urgensi", "Rendah"),
                         r["suspek_diagnosis"], r["o_onset"], r["l_location"], r["d_duration"], r["c_character"],
                         r["a_aggravating"], r["r_relieving"], r["t_timing"], int(r["s_severity"] or 0)),
                    )
                    if has_det:
                        conn.execute(
                            "INSERT INTO detections(id,exam_id,user_id,label,confidence) VALUES(?,?,?,?,?)",
                            (uuid.uuid4().hex, exam_id, uid, label, conf),
                        )
                    n_exam += 1

                conn.commit()
        meta_set("legacy_migrated", "1")
        if n_user or n_exam:
            return f"Data versi lama dipindahkan: {n_user} akun, {n_exam} pemeriksaan."
        return None
    except Exception as exc:
        meta_set("legacy_migrated", "1")
        return f"Migrasi data lama dilewati ({exc})."


# ============================================================
# 4. MESIN AI & SINTESIS KLINIS (Groq AI Dual-Agent)
# ============================================================
def find_weights(version: str) -> Optional[Path]:
    for cand in MODEL_FILES.get(version, ["best.pt"]):
        p = Path(cand)
        if p.exists():
            return p
    return None


@st.cache_resource(show_spinner=False)
def load_model(version: str, weight_path: str):
    if YOLO is None or not weight_path:
        return None
    try:
        return YOLO(weight_path)
    except Exception:
        return None


def run_inference(model, image: Image.Image, conf: float, iou: float) -> tuple[list[dict], Optional[Image.Image]]:
    results = model(image, conf=conf, iou=iou, verbose=False)
    res = results[0]
    plotted = res.plot()
    annotated = Image.fromarray(plotted[:, :, ::-1])
    dets = []
    for b in (res.boxes or []):
        xy = b.xyxy[0].tolist()
        dets.append({
            "label": res.names[int(b.cls[0].item())],
            "confidence": float(b.conf[0].item()),
            "x1": xy[0], "y1": xy[1], "x2": xy[2], "y2": xy[3],
        })
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets, annotated


def run_demo_inference(image: Image.Image, conf: float) -> tuple[list[dict], Image.Image]:
    rng = random.Random(hash(image.tobytes()[:2048]) & 0xFFFF)
    n = rng.choice([0, 1, 1, 2, 2, 3])
    w, h = image.size
    dets = []
    for label in rng.sample(DEMO_LABELS, k=min(n, len(DEMO_LABELS))):
        c = round(rng.uniform(max(conf, 0.3), 0.96), 4)
        x1, y1 = rng.uniform(0.05, 0.5) * w, rng.uniform(0.05, 0.5) * h
        dets.append({
            "label": label, "confidence": c,
            "x1": x1, "y1": y1, "x2": x1 + 0.3 * w, "y2": y1 + 0.28 * h,
        })
    dets.sort(key=lambda d: d["confidence"], reverse=True)
    return dets, image.copy()


def urgency_of(labels: list[str], severity: int = 0) -> str:
    rank = 0
    for lb in labels:
        rank = max(rank, URGENCY_RANK.get(LESION_INFO.get(lb.lower(), {}).get("urgensi", "Rendah"), 1))
    if severity >= 7:
        rank = max(rank, 3)
    elif severity >= 4:
        rank = max(rank, 2)
    return RANK_URGENCY.get(rank, "Rendah") if rank else "Rendah"


def fallback_synthesize(detections: list[dict], anam: dict) -> str:
    sev = int(anam.get("s_severity", 0) or 0)
    char = str(anam.get("c_character", "")).lower()
    onset = str(anam.get("o_onset", "")).lower()
    aggr = str(anam.get("a_aggravating", "")).lower()

    if not detections:
        if sev >= 4:
            return (
                f"Tidak ada anomali visual yang terdeteksi, namun pasien melaporkan nyeri VAS {sev}/10. "
                "Pertimbangkan sumber non-visual: pulpa, periodontal, sendi temporomandibula, atau nyeri rujukan. "
                "Lanjutkan pemeriksaan klinis langsung dan radiografis."
            )
        return (
            "Tidak ada anomali visual yang terdeteksi pada citra ini. Hasil negatif tidak menyingkirkan penyakit — "
            "sesuaikan dengan keluhan dan pemeriksaan klinis langsung."
        )

    lines = []
    for d in detections:
        key = d["label"].lower()
        info = LESION_INFO.get(key, {})
        nama = info.get("nama_klinis", d["label"])
        conf_txt = f"{d['confidence']*100:.0f}%"

        if key == "karies":
            if sev >= 6 or "denyut" in char or "spontan" in char or "malam" in char:
                lines.append(
                    f"{nama} ({conf_txt}) dengan nyeri berat/spontan — arahkan ke pulpitis ireversibel; "
                    "perlu tes vitalitas dan radiograf periapikal."
                )
            elif sev >= 3 or "ngilu" in char or "manis" in char or "dingin" in aggr:
                lines.append(
                    f"{nama} ({conf_txt}) dengan hipersensitivitas yang mereda setelah stimulus dihilangkan — "
                    "arahkan ke pulpitis reversibel."
                )
            else:
                lines.append(f"{nama} ({conf_txt}) tanpa keluhan nyeri — karies asimtomatik; tentukan kedalaman secara klinis.")
        elif key in {"ulkus traumatikus", "cheek biting"}:
            lama = any(t in onset for t in ["minggu", "bulan", "tahun"])
            if lama:
                lines.append(
                    f"{nama} ({conf_txt}) yang menetap lebih dari dua minggu — wajib evaluasi ulang dan "
                    "pertimbangkan biopsi untuk menyingkirkan keganasan."
                )
            elif sev >= 5:
                lines.append(
                    f"{nama} ({conf_txt}) fase akut dengan nyeri VAS {sev}/10 — eliminasi faktor trauma dan "
                    "berikan topikal analgesik."
                )
            else:
                lines.append(f"{nama} ({conf_txt}) indolen atau dalam fase penyembuhan — cukup observasi dan habit breaking.")
        elif key == "stain calculus":
            lines.append(
                f"{nama} ({conf_txt}) — indikasi scaling dan root planing; periksa perdarahan gingiva dan "
                "kedalaman poket sebagai tanda periodontitis."
            )
        elif key == "coated tongue":
            extra = " Disertai keluhan nyeri, pertimbangkan kandidiasis." if sev >= 3 else ""
            lines.append(f"{nama} ({conf_txt}) — perbaiki kebersihan lidah dan telusuri xerostomia.{extra}")
        else:
            lines.append(f"{nama} ({conf_txt}) — {info.get('tatalaksana', 'observasi klinis').split('.')[0]}.")

    return " ".join(f"{i}. {t}" for i, t in enumerate(lines, 1))


def agent1_anamnesis(anam: dict) -> str:
    """Kecerdasan 1: Mensintesis suspek diagnosis murni dari data Anamnesis (OLD CARTS)."""
    if MODEL_AI is None:
        _groq_state()["call_ok"] = False
        return "Kecerdasan 1 tidak aktif (Groq API Key tidak tersedia)."

    sev = int(anam.get("s_severity", 0) or 0)
    anam_payload = f"""
- Onset: {anam.get("o_onset", "-")}
- Lokasi: {anam.get("l_location", "-")}
- Durasi: {anam.get("d_duration", "-")}
- Karakteristik: {anam.get("c_character", "-")}
- Memperberat: {anam.get("a_aggravating", "-")}
- Meredakan: {anam.get("r_relieving", "-")}
- Waktu: {anam.get("t_timing", "-")}
- Skala Nyeri (VAS): {sev}/10
    """
    prompt = f"""
    Tugas Anda HANYA menganalisis keluhan pasien berikut tanpa melihat gambar klinis,
    lalu berikan 1-2 suspek diagnosis awal berdasarkan gejala tersebut.

    DATA ANAMNESIS:
    {anam_payload}

    Jawab dengan alasan singkat, padat, dan profesional (1 paragraf).
    """
    text, error = groq_chat(
        [
            {"role": "system", "content": "Anda adalah KECERDASAN 1 (Ahli Analisis Anamnesis) untuk sistem skrining kedokteran gigi."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=1200,
    )
    if text:
        return text
    return f"Kecerdasan 1 tidak tersedia: {error}. Sistem melanjutkan dengan alur fallback."


def agent2_sync(agent1_text: str, detections: list[dict]) -> str:
    """Kecerdasan 2: Mensinkronisasi suspek dari Kecerdasan 1 dengan deteksi visual YOLO."""
    if MODEL_AI is None:
        _groq_state()["call_ok"] = False
        return "Kecerdasan 2 tidak aktif."

    if not detections:
        distribusi = "Tidak ada lesi terdeteksi secara visual pada gambar ini."
    else:
        distribusi = "\n".join(
            f"- Lesi {d['label']} (Keyakinan: {d['confidence']*100:.1f}%)"
            for d in detections
        )

    prompt = f"""
    Anda menerima Suspek Diagnosis Awal dari Kecerdasan 1 (berbasis anamnesis) dan Hasil Deteksi dari model YOLO (berbasis foto).

    SUSPEK AWAL KECERDASAN 1:
    {agent1_text}

    HASIL DETEKSI VISUAL (YOLO):
    {distribusi}

    Tugas Anda:
    1. Sinkronkan apakah hasil visual YOLO mengonfirmasi, membantah, atau menambah informasi dari suspek awal Kecerdasan 1.
    2. Berikan SINTESIS KLINIS AKHIR (1-2 paragraf profesional berbahasa Indonesia).
    3. Bedakan antara probabilitas diagnosis dan angka keyakinan objek YOLO.
    """
    text, error = groq_chat(
        [
            {"role": "system", "content": "Anda adalah KECERDASAN 2 (Ahli Sinkronisasi Klinis). Jangan menyatakan diagnosis definitif, sebutkan sebagai kemungkinan. Jika data kurang, sarankan pemeriksaan klinis."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=1200,
    )
    if text:
        return esc_multiline(text)
    return f"Kecerdasan 2 tidak tersedia: {error}. Sistem menggunakan fallback berbasis aturan."


# ============================================================
# 5. UTILITAS & KOMPONEN UI KLINIS
# ============================================================
def esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""), quote=True)


def esc_multiline(val: Any) -> str:
    return esc(val).replace("\n", "<br>")


def initials_of(name: str) -> str:
    parts = [p[0].upper() for p in (name or "").split() if p and p[0].isalnum()]
    return "".join(parts[:2]) or "KL"


def show_image(img, caption: str = "") -> None:
    try:
        st.image(img, caption=caption or None, width="stretch")
    except TypeError:
        st.image(img, caption=caption or None)


def enhance(img: Image.Image, brightness: float, contrast: float, sharpness: float, auto: bool) -> Image.Image:
    out = ImageOps.exif_transpose(img)
    if auto:
        out = ImageOps.autocontrast(out, cutoff=1)
    if brightness != 1.0:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if contrast != 1.0:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if sharpness != 1.0:
        out = ImageEnhance.Sharpness(out).enhance(sharpness)
    return out


def store_image(user_id: str, exam_id: str, img: Image.Image, kind: str) -> str:
    folder = IMG_DIR / user_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{exam_id}_{kind}.jpg"
    copy = img.convert("RGB")
    copy.thumbnail((1400, 1400))
    copy.save(path, "JPEG", quality=88, optimize=True)
    return str(path)


def load_stored(path: Optional[str]) -> Optional[Image.Image]:
    if path and Path(path).exists():
        try:
            with Image.open(path) as im:
                return im.copy()
        except Exception:
            return None
    return None


def img_to_b64(path: Optional[str], max_px: int = 900) -> Optional[str]:
    img = load_stored(path)
    if img is None:
        return None
    img = img.convert("RGB")
    img.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode()


def pill(text: str, tone: str = "neutral") -> str:
    return f"<span class='pill {tone}'>{esc(text)}</span>"


def urgency_tone(u: Optional[str]) -> str:
    if not u:
        return "neutral"
    return {"Tinggi": "high", "Sedang–Tinggi": "high", "Sedang": "med", "Rendah": "low"}.get(u, "neutral")


def compute_bmi(weight_kg: Optional[float], height_cm: Optional[float]) -> Optional[float]:
    try:
        w, h = float(weight_kg or 0), float(height_cm or 0)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return round(w / ((h / 100) ** 2), 2)


def bmi_category(bmi: Optional[float], age_years: Optional[int] = None) -> tuple[str, str]:
    if bmi is None:
        return "—", "neutral"
    if age_years is not None and age_years < 18:
        return "BMI-for-age diperlukan", "med"
    if bmi < 18.5:
        return "Berat badan kurang", "med"
    if bmi < 23:
        return "Berat badan normal", "low"
    if bmi < 25:
        return "Berat badan lebih", "med"
    if bmi < 30:
        return "Obesitas I", "high"
    return "Obesitas II", "high"


PAGE_LABELS = {
    "Ringkasan": "Ringkasan Klinis",
    "Skrining": "Sesi Skrining Baru",
    "Pasien": "Direktori Pasien",
    "Rekam_medis": "Arsip Rekam Medis",
    "Analitik": "Analitik Epidemiologi",
    "Ensiklopedia": "Formularium Lesi",
    "Pengaturan": "Pengaturan Workstation",
}


def render_workstation_bar(user: dict, weights: Optional[Path]) -> None:
    facility = user.get("institution") or "Unit Skrining Gigi & Mulut"
    active_lbl = PAGE_LABELS.get(st.session_state.page, st.session_state.page)
    ai_ok = MODEL_AI is not None
    ai_chip = (
        f"<span class='status-chip'><span class='status-dot'></span>GROQ CDSS</span>"
        if ai_ok else
        "<span class='status-chip'><span class='status-dot warn'></span>RULE PROTOCOL</span>"
    )
    if weights:
        cv_chip = f"<span class='status-chip'><span class='status-dot info'></span>{esc(st.session_state.model_version)} READY</span>"
    elif st.session_state.demo_mode:
        cv_chip = "<span class='status-chip'><span class='status-dot warn'></span>SIMULATION</span>"
    else:
        cv_chip = "<span class='status-chip'><span class='status-dot warn'></span>NO WEIGHTS</span>"

    ini = initials_of(user["full_name"])
    role_txt = user.get("role") or "Klinisi"
    profile_chip = (
        f"<div class='clinician-pill'>"
        f"<span class='clinician-avatar'>{esc(ini)}</span>"
        f"<div class='clinician-meta'>"
        f"<div class='clinician-name'>{esc(user['full_name'])}</div>"
        f"<div class='clinician-role'>{esc(role_txt)}</div>"
        f"</div></div>"
    )

    st.markdown(
        f"<div class='workstation-bar'>"
        f"<div class='ws-left'>"
        f"<span class='ws-brand'>MAMMOUTH EHR</span>"
        f"<span class='ws-sep'>/</span>"
        f"<span class='ws-module'>{esc(active_lbl)}</span>"
        f"<span class='ws-sep'>·</span>"
        f"<span class='ws-facility'>{esc(facility)}</span>"
        f"</div>"
        f"<div class='ws-right'>{cv_chip}{ai_chip}{profile_chip}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def page_head(title: str, subtitle: str) -> None:
    st.markdown(
        f"<div class='page-head'><div><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div></div>",
        unsafe_allow_html=True,
    )


KPI_ICONS = {
    "clipboard": "<svg width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'><path d='M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2'/><rect x='8' y='2' width='8' height='4' rx='1'/></svg>",
    "users": "<svg width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'><path d='M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2'/><circle cx='9' cy='7' r='4'/><path d='M22 21v-2a4 4 0 0 0-3-3.87'/><path d='M16 3.13a4 4 0 0 1 0 7.75'/></svg>",
    "alert": "<svg width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'><path d='M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z'/><line x1='12' y1='9' x2='12' y2='13'/><line x1='12' y1='17' x2='12.01' y2='17'/></svg>",
    "activity": "<svg width='17' height='17' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2.1' stroke-linecap='round' stroke-linejoin='round'><polyline points='22 12 18 12 15 21 9 3 6 12 2 12'/></svg>",
}


def kpi(
    label: str,
    value: str,
    sub: str = "",
    color: str = "text",
    icon: str = "clipboard",
    icon_tone: str = "blue",
    period: str = "Akumulasi unit",
) -> None:
    svg = KPI_ICONS.get(icon, KPI_ICONS["clipboard"])
    st.markdown(
        f"<div class='kpi'>"
        f"<div class='kpi-top'>"
        f"<div class='kpi-icon {icon_tone}'>{svg}</div>"
        f"<div><p class='label'>{esc(label)}</p><p class='period'>{esc(period)}</p></div>"
        f"</div>"
        f"<p class='value' style='color:var(--{color})'>{esc(value)}</p>"
        f"<p class='sub'>{esc(sub)}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def build_report_html(exam: dict, clinician: str, institution: str) -> str:
    b64 = img_to_b64(exam.get("annot_path") or exam.get("image_path"))
    img_block = (
        f"<img src='data:image/jpeg;base64,{b64}' alt='Citra pemeriksaan'>"
        if b64 else "<p class='muted'>Citra tidak tersimpan pada pemeriksaan ini.</p>"
    )
    rows = "".join(
        f"<tr><td>{esc(d['label'])}</td><td>{esc(LESION_INFO.get(d['label'].lower(), {}).get('nama_klinis', '—'))}</td>"
        f"<td class='num'>{d['confidence']*100:.1f}%</td></tr>"
        for d in exam.get("detections", [])
    ) or "<tr><td colspan='3' class='muted'>Tidak ada anomali terdeteksi.</td></tr>"

    olds = [
        ("Onset", "o_onset"), ("Lokasi", "l_location"), ("Durasi", "d_duration"), ("Karakter", "c_character"),
        ("Memperberat", "a_aggravating"), ("Meredakan", "r_relieving"), ("Waktu", "t_timing"),
    ]
    anam_rows = "".join(f"<tr><th>{esc(lab)}</th><td>{esc(exam.get(k) or '—')}</td></tr>" for lab, k in olds)
    anam_rows += f"<tr><th>Skala nyeri</th><td>{int(exam.get('s_severity', 0) or 0)}/10</td></tr>"

    age_years = None
    if pd.notna(exam.get("birth_year")):
        try:
            age_years = max(0, datetime.now().year - int(exam["birth_year"]))
        except (TypeError, ValueError):
            age_years = None

    has_vitals = any(
        exam.get(k) for k in ("bp_systolic", "bp_diastolic", "pulse_rate", "resp_rate", "weight_kg", "height_cm", "bmi")
    )
    vital_section = ""
    if has_vitals:
        cat, _ = bmi_category(exam.get("bmi"), age_years)
        bmi_txt = f"{exam['bmi']:.1f} kg/m² ({cat})" if exam.get("bmi") else "—"
        vital_rows = (
            f"<tr><th>Tekanan darah</th><td>{esc(exam.get('bp_systolic') or '—')}/{esc(exam.get('bp_diastolic') or '—')} mmHg</td></tr>"
            f"<tr><th>Nadi</th><td>{esc(exam.get('pulse_rate') or '—')} x/menit</td></tr>"
            f"<tr><th>Frekuensi napas</th><td>{esc(exam.get('resp_rate') or '—')} x/menit</td></tr>"
            f"<tr><th>Berat badan</th><td>{esc(exam.get('weight_kg') or '—')} kg</td></tr>"
            f"<tr><th>Tinggi badan</th><td>{esc(exam.get('height_cm') or '—')} cm</td></tr>"
            f"<tr><th>Indeks massa tubuh (IMT)</th><td>{esc(bmi_txt)}</td></tr>"
        )
        vital_section = f"<h2>Tanda-tanda vital</h2>\n<table>{vital_rows}</table>"

    demo_note = (
        "<p class='warn'>Pemeriksaan ini dijalankan dalam mode simulasi/demo. Kotak deteksi bukan keluaran model klinis.</p>"
    ) if exam.get("is_demo") else ""

    birth_txt = str(int(exam["birth_year"])) if pd.notna(exam.get("birth_year")) else "—"
    synth_html = exam.get("synthesis") or "—"
    note_html = f"<h2>Catatan pemeriksa</h2><p>{esc_multiline(exam.get('clinician_note'))}</p>" if exam.get("clinician_note") else ""

    return f"""<!DOCTYPE html>
<html lang="id"><head><meta charset="utf-8">
<title>Laporan Klinis MAMMOUTH — {esc(exam.get('id','')[:8].upper())}</title>
<style>
  @page {{ margin: 16mm; }}
  body {{ font-family: -apple-system, 'Segoe UI', Roboto, sans-serif; color: #0F172A; line-height: 1.55; max-width: 820px; margin: 0 auto; padding: 24px; }}
  header {{ border-bottom: 2px solid #026AA2; padding-bottom: 14px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: flex-end; }}
  .mark {{ font-size: 1.45rem; font-weight: 700; color: #026AA2; letter-spacing: .01em; }}
  .submark {{ font-size: .78rem; color: #64748B; text-transform: uppercase; letter-spacing: .05em; margin-top: 2px; }}
  .meta {{ text-align: right; font-size: .8rem; color: #475569; font-family: monospace; }}
  h2 {{ font-size: .9rem; text-transform: uppercase; letter-spacing: .05em; color: #026AA2; margin: 24px 0 8px; border-bottom: 1px solid #E2E8F0; padding-bottom: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .86rem; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #E2E8F0; vertical-align: top; }}
  th {{ width: 170px; color: #475569; font-weight: 600; background: #F8FAFC; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; font-family: monospace; }}
  img {{ width: 100%; border-radius: 8px; border: 1px solid #CBD5E1; margin-top: 8px; }}
  .synth {{ background: #F0F9FF; border-left: 4px solid #026AA2; padding: 14px 16px; border-radius: 6px; font-size: .88rem; }}
  .muted {{ color: #64748B; }}
  .warn {{ background: #FFFBEB; border-left: 4px solid #D97706; padding: 10px 14px; border-radius: 6px; font-size: .84rem; }}
  footer {{ margin-top: 32px; padding-top: 12px; border-top: 1px solid #E2E8F0; font-size: .74rem; color: #64748B; }}
  .sign {{ margin-top: 36px; font-size: .85rem; }}
  @media print {{ body {{ padding: 0; }} }}
</style></head><body>
<header>
  <div><div class="mark">MAMMOUTH CLINICAL</div><div class="submark">Laporan Skrining Rongga Mulut</div></div>
  <div class="meta">DOC-ID: {esc(exam.get('id','')[:8].upper())}<br>TGL: {esc(exam.get('exam_date',''))}</div>
</header>
{demo_note}
<h2>Identitas Pasien & Pemeriksa</h2>
<table>
  <tr><th>Pasien</th><td>{esc(exam.get('patient_name') or 'Tanpa identitas')} ({esc(exam.get('patient_code') or '—')})</td></tr>
  <tr><th>Tahun lahir</th><td>{esc(birth_txt)}</td></tr>
  <tr><th>Jenis kelamin</th><td>{esc(exam.get('sex') or '—')}</td></tr>
  <tr><th>Pemeriksa</th><td>{esc(clinician)}{(' · ' + esc(institution)) if institution else ''}</td></tr>
</table>
{vital_section}
<h2>Citra Intraoral & Temuan Deteksi</h2>
{img_block}
<table style="margin-top:14px">
  <thead><tr><th style="width:auto">Kelas Model</th><th style="width:auto">Nomenklatur Klinis</th><th class="num">Keyakinan</th></tr></thead>
  <tbody>{rows}</tbody>
</table>
<h2>Anamnesis Terstruktur (OLD CARTS)</h2>
<table>{anam_rows}</table>
<h2>Sintesis Klinis (Decision Support)</h2>
<div class="synth">{synth_html}</div>
{note_html}
<div class="sign">Tingkat Prioritas Tindak Lanjut: <strong>{esc(exam.get('urgency') or '—')}</strong><br><br><br>
  ______________________________<br>{esc(clinician)}</div>
<footer>
  Dihasilkan oleh MAMMOUTH v{APP_VERSION} · Arsitektur {esc(exam.get('model_version') or '—')} ·
  Conf {esc(exam.get('conf_thr') or '—')} / IoU {esc(exam.get('iou_thr') or '—')}.
  Dokumen ini merupakan alat bantu skrining klinis. Diagnosis definitif ditegakkan oleh dokter gigi melalui pemeriksaan langsung.
</footer></body></html>"""


def build_export_zip(user_id: str, include_images: bool = True) -> bytes:
    exams = load_exams(user_id)
    dets = load_detections(user_id)
    pats = list_patients(user_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("pemeriksaan.csv", exams.to_csv(index=False))
        z.writestr("deteksi.csv", dets.to_csv(index=False))
        z.writestr("pasien.csv", pats.to_csv(index=False))
        z.writestr(
            "README.txt",
            f"Ekspor data MAMMOUTH v{APP_VERSION}\n"
            f"Dibuat: {datetime.now():%Y-%m-%d %H:%M}\n"
            f"Berisi seluruh data milik satu akun: pasien, pemeriksaan, deteksi"
            f"{', dan citra' if include_images else ''}.\n",
        )
        if include_images:
            folder = IMG_DIR / user_id
            if folder.exists():
                for f in folder.glob("*.jpg"):
                    z.write(f, f"citra/{f.name}")
    return buf.getvalue()


# ============================================================
# 6. SESI & HALAMAN MASUK (HOSPITAL WORKSTATION LOGIN)
# ============================================================
st.set_page_config(
    page_title=f"{APP_NAME} — {APP_TAGLINE}",
    page_icon="+",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

DEFAULTS = {
    "user": None,
    "theme": "terang",
    "page": "Ringkasan",
    "anamnesis": {},
    "vitals": {},
    "active_patient": None,
    "last_batch": [],
    "open_exam": None,
    "model_version": "YOLOv8",
    "conf_thr": 0.25,
    "iou_thr": 0.45,
    "demo_mode": False,
    "login_fails": 0,
    "migration_note": None,
}
for _k, _v in DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v

if st.session_state.page == "Rekam medis":
    st.session_state.page = "Rekam_medis"

if st.session_state.migration_note is None:
    st.session_state.migration_note = migrate_legacy() or ""

st.markdown(theme_css(st.session_state.theme), unsafe_allow_html=True)


def render_login() -> None:
    st.markdown("<style>section[data-testid='stSidebar']{display:none}</style>", unsafe_allow_html=True)

    st.markdown(
        f"<div class='login-topbar'>"
        f"<div class='ws-left'>"
        f"<span class='ws-brand'>{APP_NAME} CLINICAL WORKSTATION</span>"
        f"<span class='ws-sep'>·</span>"
        f"<span class='ws-facility'>Oral Pathology & Decision Support System</span>"
        f"</div>"
        f"<div class='ws-right'>"
        f"<span class='status-chip'><span class='status-dot'></span>SYSTEM ONLINE · v{APP_VERSION}</span>"
        f"</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    left, gap, right = st.columns([1.22, 0.06, 0.92], gap="large")

    with left:
        st.markdown(
            f"<div class='login-eyebrow'>CLINICAL WORKSTATION · V{APP_VERSION}</div>"
            f"<h1 class='auth-title'>{APP_NAME} <span>HEALTH</span></h1>"
            f"<p class='auth-sub'>{APP_TAGLINE}</p>"
            f"<p class='auth-lede'>Platform pendukung keputusan klinis untuk skrining lesi rongga mulut. "
            f"Mengintegrasikan deteksi citra intraoral berbasis computer vision dengan anamnesis OLD CARTS "
            f"dan tanda-tanda vital dalam satu rekam medis pasien yang terisolasi per akun.</p>"
            f"<div class='spec-grid'>"
            f"<div class='spec-card'><div class='spec-code'>MODUL 01 · VISION</div><div class='spec-title'>Deteksi 8 Kelas Patologi</div><div class='spec-desc'>Karies, ulkus traumatikus, kalkulus, torus, hingga variasi mukosa normal.</div></div>"
            f"<div class='spec-card'><div class='spec-code'>MODUL 02 · INTAKE</div><div class='spec-title'>OLD CARTS & Tanda Vital</div><div class='spec-desc'>Pencatatan keluhan terstruktur, tekanan darah, nadi, respirasi, dan IMT otomatis.</div></div>"
            f"<div class='spec-card'><div class='spec-code'>MODUL 03 · CDSS</div><div class='spec-title'>Sintesis Dual-Agent AI</div><div class='spec-desc'>Korelasi objektif antara gejala anamnesis dan temuan bounding-box visual.</div></div>"
            f"<div class='spec-card'><div class='spec-code'>MODUL 04 · EHR</div><div class='spec-title'>Rekam Medis & Laporan</div><div class='spec-desc'>Arsip pasien terisolasi per akun, ekspor CSV/XLSX/ZIP, serta laporan siap cetak.</div></div>"
            f"</div>"
            f"<div class='pipeline-box'>"
            f"<div class='pipeline-head'>Alur Kerja Skrining Terintegrasi</div>"
            f"<div class='pipeline-steps'>"
            f"<div class='pipe-node primary'><div class='pipe-tag'>01 · YOLO CV</div><div class='pipe-lbl'>Lokalisasi 8 kelas lesi intraoral</div></div>"
            f"<div class='pipe-arrow'>&rarr;</div>"
            f"<div class='pipe-node'><div class='pipe-tag'>02 · OLD CARTS</div><div class='pipe-lbl'>Anamnesis nyeri &amp; tanda vital</div></div>"
            f"<div class='pipe-arrow'>&rarr;</div>"
            f"<div class='pipe-node accent'><div class='pipe-tag'>03 · GROQ CDSS</div><div class='pipe-lbl'>Sintesis klinis &amp; prioritas triase</div></div>"
            f"</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    with right:
        with st.container(border=True):
            tab_in, tab_new = st.tabs(["Akses Klinisi", "Registrasi Akun"])

            with tab_in:
                with st.form("form_login"):
                    st.markdown("### Masuk ke Workstation")
                    st.caption("Masukkan kredensial klinisi Anda untuk membuka direktori pasien dan rekam medis.")
                    u = st.text_input("Username", placeholder="mis. drg.rina")
                    p = st.text_input("Kata sandi", type="password", placeholder="Masukkan kata sandi")
                    if st.form_submit_button("Masuk ke Sistem", type="primary", width="stretch"):
                        if st.session_state.login_fails >= 5:
                            st.error("Terlalu banyak percobaan gagal. Muat ulang halaman untuk mencoba lagi.")
                        else:
                            row = verify_login(u, p)
                            if row:
                                st.session_state.user = dict(row)
                                st.session_state.theme = row["theme"] or "terang"
                                pref = json.loads(row["pref"] or "{}")
                                mv = pref.get("model_version", "YOLOv8")
                                st.session_state.model_version = mv if mv in MODEL_FILES else "YOLOv8"
                                st.session_state.conf_thr = pref.get("conf_thr", 0.25)
                                st.session_state.iou_thr = pref.get("iou_thr", 0.45)
                                st.session_state.login_fails = 0
                                st.session_state.page = "Ringkasan"
                                st.rerun()
                            else:
                                st.session_state.login_fails += 1
                                st.error("Username atau kata sandi tidak cocok.")
                if st.session_state.migration_note:
                    st.info(st.session_state.migration_note)

            with tab_new:
                with st.form("form_register"):
                    st.markdown("### Buat Akun Klinisi")
                    st.caption("Setiap akun memiliki ruang penyimpanan rekam medis yang terpisah sepenuhnya.")
                    n = st.text_input("Nama lengkap & gelar", placeholder="drg. Rina Pratiwi")
                    r = st.text_input("Peran klinis", placeholder="Dokter gigi, koas, operator klinis")
                    inst = st.text_input("Rumah sakit / klinik (opsional)", placeholder="RSGM / Klinik Gigi")
                    nu = st.text_input("Username", placeholder="Huruf, angka, titik, atau garis bawah")
                    np1 = st.text_input("Kata sandi", type="password", placeholder="Minimal 8 karakter, huruf dan angka")
                    np2 = st.text_input("Ulangi kata sandi", type="password")
                    if st.form_submit_button("Daftarkan Akun", type="primary", width="stretch"):
                        if not all([n.strip(), r.strip(), nu.strip(), np1]):
                            st.warning("Lengkapi nama, peran, username, dan kata sandi.")
                        elif np1 != np2:
                            st.warning("Kedua kata sandi belum sama.")
                        else:
                            ok, msg = create_user(nu, np1, n, r, inst)
                            (st.success if ok else st.error)(msg)
                            if ok:
                                st.info("Buka tab Akses Klinisi untuk masuk.")

            st.markdown(
                "<div class='login-security-note'>"
                "<strong>Isolasi Data Klinis:</strong> Seluruh data pasien, citra intraoral, dan log pemeriksaan "
                "terisolasi per akun klinisi. Sistem ini merupakan alat bantu skrining dan bukan pengganti diagnosis definitif."
                "</div>",
                unsafe_allow_html=True,
            )


# ============================================================
# 7. SIDEBAR (CLEAN STRUCTURED NAVIGATION RAIL)
# ============================================================
NAV_SECTIONS = [
    ("Pelayanan Klinis", [
        ("Ringkasan", "Ringkasan"),
        ("Skrining", "Skrining Baru"),
        ("Pasien", "Daftar Pasien"),
        ("Rekam_medis", "Rekam Medis"),
    ]),
    ("Mutu & Referensi", [
        ("Analitik", "Analitik Klinis"),
        ("Ensiklopedia", "Formularium Lesi"),
    ]),
    ("Sistem", [
        ("Pengaturan", "Pengaturan"),
    ]),
]


def render_sidebar(user: dict) -> None:
    with st.sidebar:
        st.markdown(
            f"<div class='brand-box'>"
            f"<div class='brand-mark-box'>+</div>"
            f"<div><div class='brand-title'>{APP_NAME}</div>"
            f"<div class='brand-sub'>Clinical Workstation v{APP_VERSION}</div></div>"
            f"</div>",
            unsafe_allow_html=True,
        )

        for idx, (section_title, items) in enumerate(NAV_SECTIONS):
            first_cls = " first" if idx == 0 else ""
            st.markdown(f"<div class='nav-section{first_cls}'>{esc(section_title)}</div>", unsafe_allow_html=True)
            for key, label in items:
                active = st.session_state.page == key
                if st.button(
                    label,
                    key=f"nav_{key}",
                    width="stretch",
                    type="primary" if active else "secondary",
                ):
                    st.session_state.page = key
                    st.rerun()

        st.markdown("<div class='sidebar-sep'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            mode_label = "Mode Gelap" if st.session_state.theme == "terang" else "Mode Terang"
            if st.button(mode_label, key="btn_theme", width="stretch", help="Ganti tema antarmuka"):
                st.session_state.theme = "gelap" if st.session_state.theme == "terang" else "terang"
                set_user_pref(user["id"], theme=st.session_state.theme)
                st.rerun()
        with c2:
            if st.button("Keluar", key="btn_logout", width="stretch"):
                set_user_pref(
                    user["id"],
                    model_version=st.session_state.model_version,
                    conf_thr=st.session_state.conf_thr,
                    iou_thr=st.session_state.iou_thr,
                )
                log_activity(user["id"], "logout", "")
                for k in ["user", "anamnesis", "vitals", "active_patient", "last_batch", "open_exam"]:
                    st.session_state[k] = DEFAULTS[k]
                st.rerun()


# ============================================================
# 8. HALAMAN: RINGKASAN (CLINICAL COMMAND CENTER)
# ============================================================
def page_overview(user: dict, weights: Optional[Path]) -> None:
    page_head(
        "Ringkasan Klinis",
        "Ikhtisar beban pemeriksaan, antrean tindak lanjut, dan distribusi temuan patologi.",
    )

    qa1, qa2, qa3, _ = st.columns([1.2, 1.2, 1.2, 1.4])
    with qa1:
        if st.button("+ Sesi Skrining Baru", type="primary", width="stretch"):
            st.session_state.page = "Skrining"
            st.rerun()
    with qa2:
        if st.button("+ Registrasi Pasien", width="stretch"):
            st.session_state.page = "Pasien"
            st.rerun()
    with qa3:
        if st.button("Buka Arsip Rekam Medis", width="stretch"):
            st.session_state.page = "Rekam_medis"
            st.rerun()

    exams = load_exams(user["id"])
    dets = load_detections(user["id"])
    pats = list_patients(user["id"])

    week_ago = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
    recent = exams[exams["exam_date"] >= week_ago] if not exams.empty else exams
    urgent = exams[exams["urgency"].isin(["Tinggi", "Sedang–Tinggi"])] if not exams.empty else exams
    avg_conf = f"{dets['confidence'].mean() * 100:.0f}%" if not dets.empty else "—"
    top = dets["label"].mode()[0].title() if not dets.empty else "Belum ada temuan"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi("Total Pemeriksaan", f"{len(exams)}", f"+{len(recent)} dalam 7 hari terakhir", "text", "clipboard", "blue", "Hari & minggu ini")
    with c2:
        kpi("Pasien Terdaftar", f"{len(pats)}", "Tersimpan di direktori akun", "text", "users", "teal", "Direktori aktif")
    with c3:
        kpi(
            "Prioritas Tindak Lanjut",
            f"{len(urgent)}",
            "Kategori sedang–tinggi & tinggi",
            "danger" if len(urgent) else "text",
            "alert",
            "red" if len(urgent) else "amber",
            "Antrean triase",
        )
    with c4:
        kpi("Rerata Keyakinan CV", avg_conf, f"Dominan: {top}", "text", "activity", "green", "Performa deteksi")

    if exams.empty:
        left, right = st.columns([1.45, 1], gap="large")
        with left:
            with st.container(border=True):
                st.markdown("### Alur Pemeriksaan Standar")
                st.markdown(
                    "<div class='det-row'><div><div class='det-name'>01 · Registrasi Identitas Pasien</div>"
                    "<div class='det-sub'>Simpan No. Rekam Medis, tahun lahir, dan riwayat sistemik/alergi di menu Daftar Pasien.</div></div>"
                    "<span class='pill info'>Tahap 1</span></div>"
                    "<div class='det-row'><div><div class='det-name'>02 · Pencatatan Vital & OLD CARTS</div>"
                    "<div class='det-sub'>Input hemodinamik, antropometri (IMT otomatis), dan skala nyeri VAS di Sesi Skrining Baru.</div></div>"
                    "<span class='pill neutral'>Tahap 2</span></div>"
                    "<div class='det-row'><div><div class='det-name'>03 · Akuisisi Citra & Sintesis CDSS</div>"
                    "<div class='det-sub'>Unggah foto intraoral untuk deteksi 8 kelas lesi dan sintesis klinis dual-agent AI.</div></div>"
                    "<span class='pill low'>Tahap 3</span></div>",
                    unsafe_allow_html=True,
                )
        with right:
            with st.container(border=True):
                st.markdown("### Kesiapan Workstation")
                w_badge = pill(f"{weights.name}", "low") if weights else pill("Bobot belum terpasang", "med")
                g_badge = pill("Terhubung", "low") if MODEL_AI else pill("Fallback Aktif", "med")
                st.markdown(
                    f"<div class='det-row'><span class='det-sub'>Arsitektur Deteksi</span><span class='det-name mono'>{esc(st.session_state.model_version)}</span></div>"
                    f"<div class='det-row'><span class='det-sub'>Berkas Bobot</span><span class='det-name'>{w_badge}</span></div>"
                    f"<div class='det-row'><span class='det-sub'>Groq Dual-Agent CDSS</span><span class='det-name'>{g_badge}</span></div>"
                    f"<div class='det-row'><span class='det-sub'>Isolasi Penyimpanan</span><span class='det-name mono'>{esc(user['username'])}</span></div>",
                    unsafe_allow_html=True,
                )
        return

    left, right = st.columns([1.45, 1], gap="large")

    with left:
        st.markdown("### Antrean Pemeriksaan Terbaru")
        for _, row in exams.head(6).iterrows():
            with st.container(border=True):
                a, b = st.columns([3.2, 1])
                with a:
                    who = esc(row["patient_name"] or "Pasien Tanpa Identitas")
                    rm = (
                        f"<span class='mono' style='font-size:.75rem;color:var(--primary)'>[{esc(row['patient_code'])}]</span> "
                        if row.get("patient_code") else ""
                    )
                    labels = esc(row["labels"] or "Tidak ada anomali terdeteksi")
                    fname = esc(row["file_name"] or "—")
                    st.markdown(
                        f"{rm}<strong>{who}</strong> &nbsp; {pill(row['urgency'] or 'Rendah', urgency_tone(row['urgency']))}<br>"
                        f"<span class='det-sub'><span class='mono'>{esc(row['exam_date'])}</span> · {labels} · {fname}</span>",
                        unsafe_allow_html=True,
                    )
                with b:
                    if st.button("Buka Rekam", key=f"ov_{row['id']}", width="stretch"):
                        st.session_state.open_exam = row["id"]
                        st.session_state.page = "Rekam_medis"
                        st.rerun()

    with right:
        with st.container(border=True):
            st.markdown("### Distribusi Temuan Patologi")
            if not dets.empty and alt is not None:
                vc = dets["label"].value_counts().reset_index()
                vc.columns = ["label", "jumlah"]
                chart = (
                    alt.Chart(vc)
                    .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                    .encode(
                        x=alt.X("jumlah:Q", title=None),
                        y=alt.Y("label:N", sort="-x", title=None),
                        color=alt.value(THEMES[st.session_state.theme]["primary"]),
                        tooltip=["label", "jumlah"],
                    )
                    .properties(height=max(170, 30 * len(vc)))
                )
                st.altair_chart(chart, width="stretch")
            elif not dets.empty:
                st.bar_chart(dets["label"].value_counts())
            else:
                st.caption("Belum ada temuan positif yang tercatat.")

        with st.container(border=True):
            st.markdown("### Stratifikasi Triase")
            counts = exams["urgency"].fillna("Rendah").value_counts()
            total_ex = max(len(exams), 1)
            for level in ["Tinggi", "Sedang–Tinggi", "Sedang", "Rendah"]:
                cnt = int(counts.get(level, 0))
                pct = int(round(cnt / total_ex * 100))
                st.markdown(
                    f"<div class='prog-row'>"
                    f"<div class='prog-head'><span class='prog-title'>{esc(level)}</span>"
                    f"<span class='prog-meta'>{cnt} kasus ({pct}%)</span></div>"
                    f"<div class='prog-track'><div class='prog-fill' style='width:{pct}%'></div></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ============================================================
# 9. HALAMAN: SKRINING (CLINICAL ENCOUNTER WORKFLOW)
# ============================================================
def page_screening(user: dict, model, weights: Optional[Path]) -> None:
    page_head(
        "Sesi Skrining Klinis",
        "Lengkapi tanda vital, anamnesis OLD CARTS, dan citra intraoral untuk menghasilkan sintesis klinis.",
    )

    with st.expander(
        f"Kalibrasi Mesin Computer Vision · {st.session_state.model_version} · "
        f"Conf {st.session_state.conf_thr:.2f} · IoU {st.session_state.iou_thr:.2f}",
        expanded=False,
    ):
        k1, k2, k3 = st.columns([1.2, 1, 1])
        versions = list(MODEL_FILES.keys())
        cur_mv = st.session_state.model_version if st.session_state.model_version in versions else versions[0]
        with k1:
            new_mv = st.selectbox("Arsitektur Model Deteksi", versions, index=versions.index(cur_mv))
            if new_mv != st.session_state.model_version:
                st.session_state.model_version = new_mv
                st.rerun()
            if weights:
                st.caption(f"Bobot terpasang: `{weights.name}`")
            else:
                st.caption("Berkas bobot belum ditemukan di direktori utama.")
        with k2:
            st.session_state.conf_thr = st.slider(
                "Ambang Keyakinan (Confidence)", 0.05, 0.95, float(st.session_state.conf_thr), 0.05
            )
        with k3:
            st.session_state.iou_thr = st.slider(
                "Ambang IoU (Non-Max Suppression)", 0.05, 0.95, float(st.session_state.iou_thr), 0.05
            )

    demo = st.session_state.demo_mode and model is None
    if model is None and not demo:
        with st.container(border=True):
            st.markdown("### Berkas Bobot Model Belum Terpasang")
            st.write(
                f"Letakkan berkas bobot untuk {st.session_state.model_version} "
                f"(`{'`, `'.join(MODEL_FILES[st.session_state.model_version])}`) di direktori utama aplikasi, "
                "lalu muat ulang halaman."
            )
            if YOLO is None:
                st.write("Paket `ultralytics` juga belum terpasang. Jalankan `pip install ultralytics`.")
            if st.button("Aktifkan Mode Simulasi (Demo)", help="Menjelajah alur kerja klinis dengan deteksi simulasi"):
                st.session_state.demo_mode = True
                st.rerun()
        return

    if demo:
        st.warning("Mode Simulasi aktif. Kotak deteksi bersifat tiruan dan ditandai pada rekam medis — tidak untuk keputusan klinis.")

    if MODEL_AI is None:
        st.info("Groq API belum terhubung. Sintesis klinis otomatis menggunakan protokol berbasis aturan (fallback).")

    has_vit = bool(st.session_state.vitals)
    has_ana = bool(st.session_state.anamnesis)
    has_res = bool(st.session_state.last_batch)
    st.markdown(
        f"<div class='stepper'>"
        f"<div class='step-item {'done' if has_vit else ''}'><span class='step-num'>01</span><div><div class='step-title'>Identitas & Vital</div><div class='step-meta'>{'Tercatat' if has_vit else 'Opsional'}</div></div></div>"
        f"<div class='step-item {'done' if has_ana else ''}'><span class='step-num'>02</span><div><div class='step-title'>OLD CARTS</div><div class='step-meta'>{'Tercatat' if has_ana else 'Keluhan pasien'}</div></div></div>"
        f"<div class='step-item'><span class='step-num'>03</span><div><div class='step-title'>Citra Intraoral</div><div class='step-meta'>Unggah / Kamera</div></div></div>"
        f"<div class='step-item {'done' if has_res else ''}'><span class='step-num'>04</span><div><div class='step-title'>Sintesis CDSS</div><div class='step-meta'>{'Selesai' if has_res else 'Menunggu proses'}</div></div></div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    pats = list_patients(user["id"])
    opts = {"— Pemeriksaan Tanpa Identitas Pasien —": None}
    opts.update({f"{r['name']} · {r['code']}": r["id"] for _, r in pats.iterrows()})

    with st.container(border=True):
        c_pat, c_date = st.columns([2.2, 1])
        with c_pat:
            choice = st.selectbox(
                "Pilih Pasien Terdaftar",
                list(opts.keys()),
                help="Kaitkan pemeriksaan ini ke nomor rekam medis pasien.",
            )
            patient_id = opts[choice]
        with c_date:
            exam_date = st.date_input("Tanggal Pemeriksaan", value=datetime.now())

        selected_age = None
        if patient_id:
            try:
                selected_row = pats[pats["id"] == patient_id].iloc[0]
                birth_year = selected_row.get("birth_year")
                if pd.notna(birth_year):
                    selected_age = max(0, datetime.now().year - int(birth_year))
                age_lbl = f"{selected_age} th" if selected_age is not None else "Usia —"
                med_note = selected_row.get("med_history") or "Tidak ada catatan riwayat sistemik/alergi."
                st.markdown(
                    f"<div class='patient-strip'>"
                    f"<div><span class='mono' style='font-weight:600;color:var(--primary)'>{esc(selected_row['code'])}</span> · "
                    f"<strong>{esc(selected_row['name'])}</strong> <span class='p-meta'>({esc(age_lbl)} · {esc(selected_row.get('sex') or '—')})</span></div>"
                    f"<div class='p-meta'><strong>Riwayat Medis:</strong> {esc(med_note)}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            except Exception:
                selected_age = None

    with st.expander("01 · Tanda-Tanda Vital & Antropometri", expanded=not st.session_state.vitals):
        with st.form("form_vitals"):
            curv = st.session_state.vitals
            v1, v2, v3 = st.columns(3, gap="large")
            with v1:
                st.markdown("**Hemodinamik**")
                sistol = st.number_input(
                    "Tekanan Sistolik (mmHg)", min_value=0, max_value=300,
                    value=int(curv.get("bp_systolic") or 0), step=1
                )
                diastol = st.number_input(
                    "Tekanan Diastolik (mmHg)", min_value=0, max_value=200,
                    value=int(curv.get("bp_diastolic") or 0), step=1
                )
            with v2:
                st.markdown("**Frekuensi Kardiorespirasi**")
                nadi = st.number_input(
                    "Nadi (x/menit)", min_value=0, max_value=250,
                    value=int(curv.get("pulse_rate") or 0), step=1
                )
                napas = st.number_input(
                    "Respirasi (x/menit)", min_value=0, max_value=80,
                    value=int(curv.get("resp_rate") or 0), step=1
                )
            with v3:
                st.markdown("**Antropometri**")
                berat = st.number_input(
                    "Berat Badan (kg)", min_value=0.0, max_value=400.0,
                    value=float(curv.get("weight_kg") or 0.0), step=0.1, format="%.1f"
                )
                tinggi = st.number_input(
                    "Tinggi Badan (cm)", min_value=0.0, max_value=250.0,
                    value=float(curv.get("height_cm") or 0.0), step=0.5, format="%.1f"
                )
            vb1, vb2 = st.columns([1, 1])
            with vb1:
                vsaved = st.form_submit_button("Simpan Tanda Vital", type="primary", width="stretch")
            with vb2:
                vcleared = st.form_submit_button("Reset", width="stretch", key="vitals_clear")
            if vsaved:
                bmi_val = compute_bmi(berat, tinggi)
                cat, _ = bmi_category(bmi_val, selected_age)
                st.session_state.vitals = {
                    "bp_systolic": int(sistol) or None,
                    "bp_diastolic": int(diastol) or None,
                    "pulse_rate": int(nadi) or None,
                    "resp_rate": int(napas) or None,
                    "weight_kg": float(berat) or None,
                    "height_cm": float(tinggi) or None,
                    "bmi": bmi_val,
                    "bmi_category": cat,
                }
                st.rerun()
            if vcleared:
                st.session_state.vitals = {}
                st.rerun()

    if st.session_state.vitals:
        v = st.session_state.vitals
        bmi_txt = f"{v['bmi']:.1f}" if v.get("bmi") else "—"
        cat, tone = bmi_category(v.get("bmi"), selected_age)
        unit = "<span style='font-size:.68rem;font-weight:500;color:var(--muted)'>{}</span>"
        st.markdown(
            "<div class='vital-grid'>"
            f"<div class='vital-cell'><p class='vlabel'>Tekanan Darah</p>"
            f"<p class='vvalue'>{v.get('bp_systolic') or '—'}/{v.get('bp_diastolic') or '—'} {unit.format('mmHg')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Nadi</p>"
            f"<p class='vvalue'>{v.get('pulse_rate') or '—'} {unit.format('bpm')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Respirasi</p>"
            f"<p class='vvalue'>{v.get('resp_rate') or '—'} {unit.format('x/mnt')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Berat Badan</p>"
            f"<p class='vvalue'>{v.get('weight_kg') or '—'} {unit.format('kg')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Tinggi Badan</p>"
            f"<p class='vvalue'>{v.get('height_cm') or '—'} {unit.format('cm')}</p></div>"
            f"<div class='vital-cell'><p class='vlabel'>Indeks Massa Tubuh</p>"
            f"<p class='vvalue'>{bmi_txt} {pill(cat, tone)}</p></div>"
            "</div>",
            unsafe_allow_html=True,
        )

    with st.expander("02 · Anamnesis Terstruktur (OLD CARTS)", expanded=not st.session_state.anamnesis):
        with st.form("form_anamnesis"):
            a1, a2 = st.columns(2, gap="large")
            cur = st.session_state.anamnesis
            with a1:
                o = st.text_input("Onset — sejak kapan keluhan muncul", cur.get("o_onset", ""))
                l = st.text_input("Location — regio anatomis / elemen gigi", cur.get("l_location", ""))
                d = st.text_input("Duration — durasi tiap episode", cur.get("d_duration", ""))
                ch = st.text_input("Character — sifat nyeri (tajam, berdenyut, ngilu)", cur.get("c_character", ""))
            with a2:
                ag = st.text_input("Aggravating — faktor pemicu / memperberat", cur.get("a_aggravating", ""))
                rl = st.text_input("Relieving — faktor pereda", cur.get("r_relieving", ""))
                tm = st.text_input("Timing — pola waktu kemunculan", cur.get("t_timing", ""))
                sv = st.slider("Skala Nyeri (VAS 0–10)", 0, 10, int(cur.get("s_severity", 0)))
            b1, b2 = st.columns([1, 1])
            with b1:
                saved = st.form_submit_button("Simpan Anamnesis", type="primary", width="stretch")
            with b2:
                cleared = st.form_submit_button("Reset", width="stretch")
            if saved:
                st.session_state.anamnesis = {
                    "o_onset": o or "-",
                    "l_location": l or "-",
                    "d_duration": d or "-",
                    "c_character": ch or "-",
                    "a_aggravating": ag or "-",
                    "r_relieving": rl or "-",
                    "t_timing": tm or "-",
                    "s_severity": sv,
                }
                st.rerun()
            if cleared:
                st.session_state.anamnesis = {}
                st.rerun()

    if st.session_state.anamnesis:
        a = st.session_state.anamnesis
        st.markdown(
            f"<div class='patient-strip'><div><strong>Ringkasan OLD CARTS:</strong> "
            f"Lokasi <span class='mono'>{esc(a.get('l_location', '-'))}</span> · "
            f"Karakter <span class='mono'>{esc(a.get('c_character', '-'))}</span> · "
            f"Onset <span class='mono'>{esc(a.get('o_onset', '-'))}</span></div>"
            f"<div>{pill('VAS ' + str(a.get('s_severity', 0)) + '/10', 'high' if int(a.get('s_severity', 0)) >= 6 else ('med' if int(a.get('s_severity', 0)) >= 3 else 'low'))}</div></div>",
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.markdown("### 03 · Akuisisi & Kalibrasi Citra Intraoral")
        tab_up, tab_cam = st.tabs(["Unggah Berkas Citra", "Kamera Intraoral Langsung"])
        raw: list[Image.Image] = []
        names: list[str] = []

        with tab_up:
            files = st.file_uploader(
                "Pilih satu atau beberapa foto klinis",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                accept_multiple_files=True,
                label_visibility="collapsed",
            )
            for f in files or []:
                try:
                    raw.append(Image.open(f).convert("RGB"))
                    names.append(f.name)
                except Exception:
                    st.error(f"Berkas {f.name} tidak dapat dibaca sebagai citra.")

        with tab_cam:
            shot = st.camera_input("Arahkan kamera intraoral ke regio yang diperiksa", label_visibility="collapsed")
            if shot:
                try:
                    raw.append(Image.open(shot).convert("RGB"))
                    names.append(f"kamera_{datetime.now():%Y%m%d_%H%M%S}.jpg")
                except Exception:
                    st.error("Tangkapan kamera gagal diproses.")

        if not raw:
            st.caption("Unggah foto klinis intraoral (JPG/PNG/WEBP) atau ambil gambar melalui kamera untuk melanjutkan analisis.")
        else:
            st.markdown("**Penyesuaian Pencahayaan & Ketajaman**")
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                bright = st.slider("Kecerahan", 0.5, 2.0, 1.0, 0.05)
            with e2:
                contrast = st.slider("Kontras", 0.5, 2.0, 1.0, 0.05)
            with e3:
                sharp = st.slider("Ketajaman", 0.5, 2.5, 1.0, 0.05)
            with e4:
                auto = st.toggle("Auto-kontras", value=False)

            processed = [enhance(img, bright, contrast, sharp, auto) for img in raw]
            cols = st.columns(min(len(processed), 4))
            for i, img in enumerate(processed):
                with cols[i % len(cols)]:
                    show_image(img, names[i])

            note = st.text_area(
                "Catatan Pemeriksaan Objektif (Opsional)",
                placeholder="Tuliskan hasil palpasi, perkusi, sondasi, vitalitas pulpa, atau rencana rujukan.",
            )

            run = st.button(
                f"Jalankan Deteksi & Sintesis Klinis ({len(processed)} Citra)",
                type="primary",
                width="stretch",
            )

            if run:
                anam = st.session_state.anamnesis
                vit = st.session_state.vitals
                results_view = []

                bar = st.progress(0.0, text="Tahap 1/3 · Kecerdasan 1 menganalisis profil anamnesis...")
                hasil_agen1 = agent1_anamnesis(anam) if not demo else "Mode Simulasi: Suspek anamnesis disimulasikan."
                agen1_ok = False if demo else _groq_state()["call_ok"]

                for i, (img, fname) in enumerate(zip(processed, names), start=1):
                    bar.progress((i - 0.5) / len(processed), text=f"Tahap 2/3 · Deteksi objek patologi pada {fname}...")
                    try:
                        if demo:
                            dets, annotated = run_demo_inference(img, st.session_state.conf_thr)
                        else:
                            dets, annotated = run_inference(model, img, st.session_state.conf_thr, st.session_state.iou_thr)
                    except Exception as exc:
                        st.error(f"{fname} gagal diproses: {exc}")
                        continue

                    bar.progress((i - 0.2) / len(processed), text="Tahap 3/3 · Kecerdasan 2 mensinkronisasi temuan klinis...")
                    if demo or not agen1_ok:
                        hasil_agen2 = esc(fallback_synthesize(dets, anam))
                        groq_used = False
                    else:
                        hasil_agen2 = agent2_sync(hasil_agen1, dets)
                        groq_used = _groq_state()["call_ok"]
                        if not groq_used:
                            hasil_agen2 = esc(fallback_synthesize(dets, anam))

                    exam_id = uuid.uuid4().hex
                    labels = [d["label"] for d in dets]
                    exam = {
                        "id": exam_id,
                        "patient_id": patient_id,
                        "exam_date": exam_date.strftime("%Y-%m-%d"),
                        "model_version": "DEMO" if demo else st.session_state.model_version,
                        "conf_thr": st.session_state.conf_thr,
                        "iou_thr": st.session_state.iou_thr,
                        "file_name": fname,
                        "image_path": store_image(user["id"], exam_id, img, "asli"),
                        "annot_path": store_image(user["id"], exam_id, annotated, "anotasi"),
                        "max_conf": max([d["confidence"] for d in dets], default=0.0),
                        "urgency": urgency_of(labels, int(anam.get("s_severity", 0) or 0)),
                        "synthesis": hasil_agen2,
                        "ai_provider": "groq" if groq_used else "fallback",
                        "ai_model": GROQ_MODEL_NAME if groq_used else "",
                        "ai_pipeline_version": AI_PIPELINE_VERSION,
                        "knowledge_version": KNOWLEDGE_VERSION,
                        "agent1_json": hasil_agen1,
                        "agent2_json": hasil_agen2,
                        "clinician_note": note.strip(),
                        "is_demo": 1 if demo else 0,
                        **anam,
                        **{k: v for k, v in vit.items() if k != "bmi_category"},
                    }
                    save_exam(user["id"], exam, dets)
                    results_view.append({"exam": exam, "dets": dets, "annotated": annotated})

                bar.progress(1.0, text="Selesai")
                bar.empty()
                log_activity(user["id"], "skrining", f"{len(results_view)} citra")
                st.session_state.last_batch = [r["exam"]["id"] for r in results_view]
                st.toast(f"{len(results_view)} pemeriksaan tersimpan ke rekam medis.")

                st.markdown("### 04 · Hasil Skrining & Sintesis Klinis")
                for r in results_view:
                    render_result(user, r["exam"], r["dets"], r["annotated"])
                return

    if st.session_state.last_batch:
        saved_items = []
        for eid in st.session_state.last_batch:
            ex = get_exam(user["id"], eid)
            if ex:
                ann = load_stored(ex.get("annot_path")) or load_stored(ex.get("image_path"))
                if ann is not None:
                    saved_items.append((ex, ex.get("detections", []), ann))
        if saved_items:
            st.markdown("### Hasil Pemeriksaan Sesi Ini")
            for ex, dets_saved, ann in saved_items:
                render_result(user, ex, dets_saved, ann)


def render_result(user: dict, exam: dict, dets: list[dict], annotated: Image.Image) -> None:
    with st.container(border=True):
        head, badge = st.columns([3, 1])
        with head:
            st.markdown(
                f"<span class='mono' style='font-size:.74rem;color:var(--muted)'>EXAM-{esc(exam['id'][:8].upper())}</span>"
                f"<h4 style='margin:2px 0 0 0'>{esc(exam['file_name'])}</h4>",
                unsafe_allow_html=True,
            )
        with badge:
            st.markdown(
                f"<div style='text-align:right;padding-top:6px'>{pill('Prioritas: ' + str(exam['urgency']), urgency_tone(exam['urgency']))}</div>",
                unsafe_allow_html=True,
            )

        img_col, info_col = st.columns([1.08, 1], gap="large")
        with img_col:
            show_image(annotated, "Citra Intraoral Beranotasi")
        with info_col:
            st.markdown("**Temuan Deteksi Visual**")
            if dets:
                for d in dets:
                    info = LESION_INFO.get(d["label"].lower(), {})
                    pct = d["confidence"] * 100
                    st.markdown(
                        f"<div class='det-row'><div><div class='det-name'>{esc(info.get('nama_klinis', d['label']))}</div>"
                        f"<div class='det-sub'>{esc(info.get('awam', d['label']))}</div></div>"
                        f"<div style='text-align:right'><div class='meter'><span style='width:{pct:.0f}%'></span></div>"
                        f"<div class='det-sub mono'>{pct:.1f}%</div></div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.markdown(
                    "<div class='det-sub'>Tidak ada lesi yang melampaui ambang keyakinan model.</div>",
                    unsafe_allow_html=True,
                )

        tone = urgency_tone(exam["urgency"])
        cls = {"high": "u-tinggi", "med": "u-sedang", "low": "u-rendah"}.get(tone, "")
        provider_badge = "GROQ DUAL-AGENT CDSS" if exam.get("ai_provider") == "groq" else "CLINICAL RULE PROTOCOL"
        st.markdown(
            f"<div class='verdict {cls}'>"
            f"<div class='v-head'><p class='title'>Sintesis Klinis Terpadu</p>{pill(provider_badge, 'info')}</div>"
            f"<p class='body'>{exam['synthesis']}</p></div>",
            unsafe_allow_html=True,
        )

        if exam.get("agent1_json"):
            with st.expander("Jejak Penalaran Kecerdasan 1 (Analisis Anamnesis Awal)"):
                st.write(exam["agent1_json"])

        if dets:
            with st.expander("Protokol Tatalaksana & Tanda Bahaya (Red Flags)"):
                for d in dets:
                    info = LESION_INFO.get(d["label"].lower())
                    if not info:
                        continue
                    st.markdown(f"**{info['nama_klinis']}** — {info['tatalaksana']}")
                    st.caption(f"Red flag: {info['red_flag']} · Diagnosis banding: {info['banding']}")

        full = get_exam(user["id"], exam["id"])
        if full:
            st.download_button(
                "Unduh Laporan Klinis (HTML / Cetak PDF)",
                data=build_report_html(full, user["full_name"], user.get("institution") or ""),
                file_name=f"laporan_klinis_{exam['id'][:8]}.html",
                mime="text/html",
                key=f"rep_{exam['id']}",
                width="stretch",
            )


# ============================================================
# 10. HALAMAN: PASIEN (HOSPITAL PATIENT DIRECTORY)
# ============================================================
def page_patients(user: dict) -> None:
    page_head("Direktori Pasien", "Manajemen identitas pasien, riwayat sistemik, dan rekam kunjungan klinis.")

    with st.expander("+ Registrasi Pasien Baru", expanded=False):
        with st.form("form_pasien", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                code = st.text_input("Nomor Rekam Medis (No. RM)", placeholder="Otomatis jika dikosongkan")
                name = st.text_input("Nama Lengkap Pasien")
            with c2:
                by = st.number_input("Tahun Lahir", min_value=1900, max_value=datetime.now().year, value=1995, step=1)
                sex = st.selectbox("Jenis Kelamin", ["Perempuan", "Laki-laki", "Tidak disebutkan"])
            with c3:
                contact = st.text_input("Nomor Kontak / Telepon", placeholder="08xx-xxxx-xxxx")
                med = st.text_area(
                    "Riwayat Medis & Alergi",
                    placeholder="Alergi obat, hipertensi, diabetes, obat rutin",
                    height=88,
                )
            if st.form_submit_button("Simpan ke Direktori", type="primary"):
                ok, msg = add_patient(user["id"], code, name, int(by), sex, contact, med)
                (st.success if ok else st.error)(msg)

    pats = list_patients(user["id"])
    if pats.empty:
        st.info("Direktori pasien masih kosong. Tambahkan pasien pertama melalui panel Registrasi Pasien Baru di atas.")
        return

    s1, s2 = st.columns([3, 1])
    with s1:
        q = st.text_input(
            "Cari pasien",
            placeholder="Ketik nama pasien atau nomor rekam medis...",
            label_visibility="collapsed",
        )
    with s2:
        st.markdown(
            f"<div style='text-align:right;padding-top:6px'><span class='status-chip'>TOTAL PASIEN: {len(pats)}</span></div>",
            unsafe_allow_html=True,
        )

    if q:
        mask = pats["name"].str.contains(q, case=False, na=False) | pats["code"].str.contains(q, case=False, na=False)
        pats = pats[mask]
        if pats.empty:
            st.warning(f"Tidak ditemukan pasien dengan kata kunci “{q}”.")
            return

    for _, p in pats.iterrows():
        with st.container(border=True):
            c1, c2, c3 = st.columns([3.2, 1.4, 1])
            usia = f"{datetime.now().year - int(p['birth_year'])} th" if pd.notna(p["birth_year"]) else "Usia —"
            ini = initials_of(p["name"])
            with c1:
                st.markdown(
                    f"<div style='display:flex;align-items:center;gap:12px'>"
                    f"<div class='clinician-avatar' style='width:34px;height:34px;border-radius:9px;font-size:.78rem'>{esc(ini)}</div>"
                    f"<div><span class='mono' style='font-size:.74rem;font-weight:600;color:var(--primary)'>{esc(p['code'])}</span> · "
                    f"<strong>{esc(p['name'])}</strong>"
                    f"<div class='det-sub'>{esc(usia)} · {esc(p['sex'] or '—')} · {esc(p['contact'] or 'Tanpa kontak')}</div></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
            with c2:
                st.markdown(
                    f"<span class='det-sub'><strong>{int(p['n_exams'])}</strong> kunjungan<br>"
                    f"Terakhir: <span class='mono'>{esc(p['last_exam'] or '—')}</span></span>",
                    unsafe_allow_html=True,
                )
            with c3:
                if st.button("Rekam Kunjungan", key=f"pat_{p['id']}", width="stretch"):
                    st.session_state.active_patient = None if st.session_state.active_patient == p["id"] else p["id"]
                    st.rerun()

            if st.session_state.active_patient == p["id"]:
                st.markdown("---")
                if p["med_history"]:
                    st.markdown(
                        f"<div class='patient-strip'><div><strong>Catatan Riwayat Sistemik & Alergi:</strong> {esc(p['med_history'])}</div></div>",
                        unsafe_allow_html=True,
                    )
                hist = load_exams(user["id"], p["id"])
                if hist.empty:
                    st.caption("Belum ada riwayat pemeriksaan tercatat untuk pasien ini.")
                else:
                    for _, e in hist.iterrows():
                        h1, h2 = st.columns([4, 1])
                        with h1:
                            st.markdown(
                                f"<div class='det-row'><div><div class='det-name'><span class='mono'>{esc(e['exam_date'])}</span> — "
                                f"{esc(e['labels'] or 'Tidak ada anomali')}</div>"
                                f"<div class='det-sub'>{esc(e['file_name'] or '—')} · VAS {int(e['s_severity'] or 0)}/10</div></div>"
                                f"{pill(e['urgency'] or 'Rendah', urgency_tone(e['urgency']))}</div>",
                                unsafe_allow_html=True,
                            )
                        with h2:
                            if st.button("Buka Detail", key=f"phist_{e['id']}", width="stretch"):
                                st.session_state.open_exam = e["id"]
                                st.session_state.page = "Rekam_medis"
                                st.rerun()

                d1, d2, _ = st.columns([1, 1, 2.2])
                with d1:
                    if st.button("Sunting Identitas", key=f"edit_{p['id']}", width="stretch"):
                        st.session_state[f"editing_{p['id']}"] = not st.session_state.get(f"editing_{p['id']}", False)
                        st.rerun()
                with d2:
                    if st.button("Hapus Pasien", key=f"del_{p['id']}", width="stretch"):
                        st.session_state[f"confirm_del_{p['id']}"] = True
                        st.rerun()

                if st.session_state.get(f"confirm_del_{p['id']}"):
                    st.warning(f"Hapus profil {p['name']}? Arsip pemeriksaan yang sudah tersimpan tetap dipertahankan.")
                    y, n = st.columns(2)
                    with y:
                        if st.button("Konfirmasi Hapus", key=f"yes_{p['id']}", type="primary", width="stretch"):
                            delete_patient(user["id"], p["id"])
                            st.session_state[f"confirm_del_{p['id']}"] = False
                            st.rerun()
                    with n:
                        if st.button("Batal", key=f"no_{p['id']}", width="stretch"):
                            st.session_state[f"confirm_del_{p['id']}"] = False
                            st.rerun()

                if st.session_state.get(f"editing_{p['id']}"):
                    with st.form(f"form_edit_{p['id']}"):
                        n1 = st.text_input("Nama Lengkap", p["name"])
                        n2 = st.text_input("Kontak", p["contact"] or "")
                        n3 = st.text_area("Riwayat Medis", p["med_history"] or "")
                        if st.form_submit_button("Simpan Perubahan", type="primary"):
                            update_patient(user["id"], p["id"], name=n1, contact=n2, med_history=n3)
                            st.session_state[f"editing_{p['id']}"] = False
                            st.rerun()


# ============================================================
# 11. HALAMAN: REKAM MEDIS (EHR ARCHIVE)
# ============================================================
def page_records(user: dict) -> None:
    page_head("Arsip Rekam Medis", "Basis data seluruh pemeriksaan klinis, citra intraoral, vital, dan sintesis diagnostik.")

    exams = load_exams(user["id"])
    if exams.empty:
        st.info("Arsip rekam medis masih kosong. Jalankan sesi pertama di halaman Skrining Baru.")
        return

    if st.session_state.open_exam:
        render_exam_detail(user, st.session_state.open_exam)
        st.markdown("---")

    with st.container(border=True):
        f1, f2, f3 = st.columns([1.4, 1, 1])
        with f1:
            all_labels = sorted({l.strip() for s in exams["labels"].dropna() for l in s.split(",") if l.strip()})
            picked = st.multiselect("Filter Kelas Patologi", all_labels, placeholder="Semua kelas")
        with f2:
            urg = st.multiselect("Tingkat Prioritas", ["Tinggi", "Sedang–Tinggi", "Sedang", "Rendah"], placeholder="Semua")
        with f3:
            min_conf = st.slider("Keyakinan Minimum (%)", 0, 100, 0, 5)

        g1, g2 = st.columns(2)
        dates = pd.to_datetime(exams["exam_date"], errors="coerce").dropna()
        with g1:
            rng = st.date_input(
                "Rentang Tanggal",
                value=(dates.min().date(), dates.max().date()) if not dates.empty else (),
            )
        with g2:
            q = st.text_input(
                "Pencarian Rekam Medis",
                placeholder="Cari nama pasien, No. RM, berkas, atau kata kunci sintesis...",
            )

    view = exams.copy()
    if picked:
        picked_set = set(picked)
        view = view[view["labels"].fillna("").apply(
            lambda s: bool(picked_set & {lbl.strip() for lbl in s.split(",") if lbl.strip()})
        )]
    if urg:
        view = view[view["urgency"].isin(urg)]
    if min_conf:
        view = view[pd.to_numeric(view["max_conf"], errors="coerce").fillna(0) >= min_conf / 100]
    if isinstance(rng, tuple) and len(rng) == 2:
        d = pd.to_datetime(view["exam_date"], errors="coerce")
        view = view[(d >= pd.to_datetime(rng[0])) & (d <= pd.to_datetime(rng[1]))]
    if q:
        blob = (
            view["patient_name"].fillna("") + " " + view["patient_code"].fillna("") + " "
            + view["file_name"].fillna("") + " " + view["synthesis"].fillna("") + " " + view["labels"].fillna("")
        )
        view = view[blob.str.contains(q, case=False, na=False)]

    st.caption(f"Menampilkan {len(view)} dari {len(exams)} rekaman pemeriksaan.")
    if view.empty:
        st.warning("Tidak ada rekaman yang memenuhi kriteria filter.")
        return

    table = view[
        ["exam_date", "patient_name", "patient_code", "labels", "max_conf", "urgency", "s_severity", "model_version", "file_name", "id"]
    ].copy()
    table.columns = ["Tanggal", "Pasien", "No. RM", "Temuan", "Keyakinan", "Prioritas", "VAS", "Model", "Berkas", "ID"]
    table["Keyakinan"] = pd.to_numeric(table["Keyakinan"], errors="coerce").fillna(0)

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
        column_config={
            "Keyakinan": st.column_config.ProgressColumn("Keyakinan", min_value=0, max_value=1, format="%.2f"),
            "VAS": st.column_config.NumberColumn("VAS", format="%d/10"),
            "ID": st.column_config.TextColumn("ID", width="small"),
        },
    )

    with st.container(border=True):
        st.markdown("### Buka Lembar Pemeriksaan Lengkap")
        o1, o2 = st.columns([3.2, 1])
        with o1:
            labels = {
                f"{r['exam_date']} · {r['patient_name'] or 'Tanpa identitas'} · {r['labels'] or 'Normal'}"
                f" · [{r['id'][:8].upper()}]": r["id"]
                for _, r in view.head(60).iterrows()
            }
            sel = st.selectbox("Pilih pemeriksaan", list(labels.keys()), label_visibility="collapsed")
        with o2:
            if st.button("Buka Lembar Klinis", type="primary", width="stretch"):
                st.session_state.open_exam = labels[sel]
                st.rerun()

    st.markdown("### Ekspor Data Klinis")
    e1, e2, e3 = st.columns(3)
    export = view.drop(columns=["user_id"], errors="ignore")
    with e1:
        st.download_button(
            "Ekspor Tabel CSV",
            export.to_csv(index=False).encode("utf-8"),
            file_name=f"mammouth_rekam_{user['username']}.csv",
            mime="text/csv",
            width="stretch",
        )
    with e2:
        try:
            buf = io.BytesIO()
            with pd.ExcelWriter(buf, engine="openpyxl") as w:
                export.to_excel(w, index=False, sheet_name="Pemeriksaan")
            st.download_button(
                "Ekspor Excel (.xlsx)",
                buf.getvalue(),
                file_name=f"mammouth_rekam_{user['username']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
        except Exception:
            st.button("Excel butuh openpyxl", disabled=True, width="stretch")
    with e3:
        st.download_button(
            "Arsip Lengkap + Citra (ZIP)",
            build_export_zip(user["id"]),
            file_name=f"mammouth_arsip_{user['username']}.zip",
            mime="application/zip",
            width="stretch",
        )


def render_exam_detail(user: dict, exam_id: str) -> None:
    exam = get_exam(user["id"], exam_id)
    if exam is None:
        st.session_state.open_exam = None
        st.warning("Rekam pemeriksaan tidak ditemukan pada akun ini.")
        return

    with st.container(border=True):
        h1, h2 = st.columns([3.2, 1])
        with h1:
            rm_tag = (
                f"<span class='mono' style='font-size:.78rem;color:var(--primary)'>[{esc(exam['patient_code'])}]</span> "
                if exam.get("patient_code") else ""
            )
            st.markdown(
                f"<span class='mono' style='font-size:.74rem;color:var(--muted)'>EHR-RECORD · {esc(exam_id[:8].upper())}</span>"
                f"<h3 style='margin:2px 0 0 0'>{rm_tag}{esc(exam.get('patient_name') or 'Pasien Tanpa Identitas')}</h3>",
                unsafe_allow_html=True,
            )
            st.caption(
                f"Tanggal: {exam['exam_date']} · Berkas: {exam.get('file_name') or '—'} · "
                f"Arsitektur: {exam.get('model_version') or '—'}"
            )
        with h2:
            st.markdown(
                f"<div style='text-align:right;padding-bottom:6px'>"
                f"{pill(exam.get('urgency') or 'Rendah', urgency_tone(exam.get('urgency')))}</div>",
                unsafe_allow_html=True,
            )
            if st.button("Tutup Lembar", key="close_detail", width="stretch"):
                st.session_state.open_exam = None
                st.rerun()

        if exam.get("is_demo"):
            st.warning("Rekam pemeriksaan ini dibuat dalam mode simulasi (demo).")

        age_years = None
        if pd.notna(exam.get("birth_year")):
            try:
                age_years = max(0, datetime.now().year - int(exam["birth_year"]))
            except (TypeError, ValueError):
                age_years = None

        has_vitals = any(
            exam.get(k) for k in ("bp_systolic", "bp_diastolic", "pulse_rate", "resp_rate", "weight_kg", "height_cm", "bmi")
        )
        if has_vitals:
            st.markdown("**Tanda-Tanda Vital**")
            cat, tone = bmi_category(exam.get("bmi"), age_years)
            bmi_txt = f"{exam['bmi']:.1f}" if exam.get("bmi") else "—"
            unit = "<span style='font-size:.68rem;font-weight:500;color:var(--muted)'>{}</span>"
            st.markdown(
                "<div class='vital-grid'>"
                f"<div class='vital-cell'><p class='vlabel'>Tekanan Darah</p>"
                f"<p class='vvalue'>{exam.get('bp_systolic') or '—'}/{exam.get('bp_diastolic') or '—'} {unit.format('mmHg')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Nadi</p>"
                f"<p class='vvalue'>{exam.get('pulse_rate') or '—'} {unit.format('bpm')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Respirasi</p>"
                f"<p class='vvalue'>{exam.get('resp_rate') or '—'} {unit.format('x/mnt')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Berat Badan</p>"
                f"<p class='vvalue'>{exam.get('weight_kg') or '—'} {unit.format('kg')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Tinggi Badan</p>"
                f"<p class='vvalue'>{exam.get('height_cm') or '—'} {unit.format('cm')}</p></div>"
                f"<div class='vital-cell'><p class='vlabel'>Indeks Massa Tubuh</p>"
                f"<p class='vvalue'>{bmi_txt} {pill(cat, tone)}</p></div>"
                "</div>",
                unsafe_allow_html=True,
            )

        i1, i2 = st.columns(2, gap="large")
        with i1:
            annot = load_stored(exam.get("annot_path"))
            orig = load_stored(exam.get("image_path"))
            if annot or orig:
                t1, t2 = st.tabs(["Citra Beranotasi (PACS)", "Citra Asli"])
                with t1:
                    show_image(annot or orig, "")
                with t2:
                    show_image(orig or annot, "")
            else:
                st.caption("Citra tidak tersimpan pada rekaman ini.")
        with i2:
            st.markdown("**Temuan Patologi**")
            if exam["detections"]:
                for d in exam["detections"]:
                    info = LESION_INFO.get(d["label"].lower(), {})
                    pct = d["confidence"] * 100
                    st.markdown(
                        f"<div class='det-row'><div><div class='det-name'>{esc(info.get('nama_klinis', d['label']))}</div>"
                        f"<div class='det-sub'>{esc(info.get('awam', ''))}</div></div>"
                        f"<div style='text-align:right'><div class='meter'><span style='width:{pct:.0f}%'></span></div>"
                        f"<div class='det-sub mono'>{pct:.1f}%</div></div></div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("Tidak ada anomali visual terdeteksi.")

            st.markdown("**Anamnesis OLD CARTS**")
            olds = [
                ("Onset", "o_onset"), ("Lokasi", "l_location"), ("Durasi", "d_duration"),
                ("Karakter", "c_character"), ("Memperberat", "a_aggravating"),
                ("Meredakan", "r_relieving"), ("Waktu", "t_timing"),
            ]
            st.markdown(
                "".join(
                    f"<div class='det-row'><span class='det-sub'>{esc(lab)}</span>"
                    f"<span class='det-name' style='font-weight:500'>{esc(exam.get(k) or '—')}</span></div>"
                    for lab, k in olds
                )
                + f"<div class='det-row'><span class='det-sub'>Skala Nyeri (VAS)</span>"
                f"<span class='det-name mono'>{int(exam.get('s_severity', 0) or 0)}/10</span></div>",
                unsafe_allow_html=True,
            )

        tone = urgency_tone(exam.get("urgency"))
        cls = {"high": "u-tinggi", "med": "u-sedang", "low": "u-rendah"}.get(tone, "")
        provider_badge = "GROQ DUAL-AGENT CDSS" if exam.get("ai_provider") == "groq" else "CLINICAL RULE PROTOCOL"
        st.markdown(
            f"<div class='verdict {cls}'>"
            f"<div class='v-head'><p class='title'>Sintesis Klinis</p>{pill(provider_badge, 'info')}</div>"
            f"<p class='body'>{exam.get('synthesis') or '—'}</p></div>",
            unsafe_allow_html=True,
        )

        if exam.get("agent1_json"):
            with st.expander("Jejak Penalaran Kecerdasan 1 (Anamnesis)"):
                st.write(exam["agent1_json"])

        with st.form(f"note_{exam_id}"):
            note = st.text_area(
                "Catatan Objektif & Rencana Terapi Dokter",
                exam.get("clinician_note") or "",
                placeholder="Tambahkan hasil pemeriksaan klinis langsung, diagnosis kerja, atau rujukan spesialis.",
            )
            if st.form_submit_button("Simpan Catatan Klinis", type="primary"):
                with closing(get_conn()) as conn:
                    conn.execute(
                        "UPDATE exams SET clinician_note=? WHERE id=? AND user_id=?",
                        (note.strip(), exam_id, user["id"]),
                    )
                    conn.commit()
                st.success("Catatan klinis diperbarui.")
                st.rerun()

        a1, a2 = st.columns(2)
        with a1:
            st.download_button(
                "Unduh Laporan Klinis (HTML)",
                build_report_html(exam, user["full_name"], user.get("institution") or ""),
                file_name=f"laporan_klinis_{exam_id[:8]}.html",
                mime="text/html",
                key=f"dl_{exam_id}",
                width="stretch",
            )
        with a2:
            if st.button("Hapus Rekam Pemeriksaan", key=f"delx_{exam_id}", width="stretch"):
                st.session_state[f"confirm_exam_{exam_id}"] = True
                st.rerun()

        if st.session_state.get(f"confirm_exam_{exam_id}"):
            st.warning("Rekam pemeriksaan beserta arsip citranya akan dihapus permanen.")
            y, n = st.columns(2)
            with y:
                if st.button("Ya, Hapus Permanen", key=f"yesx_{exam_id}", type="primary", width="stretch"):
                    delete_exam(user["id"], exam_id)
                    st.session_state[f"confirm_exam_{exam_id}"] = False
                    st.session_state.open_exam = None
                    st.rerun()
            with n:
                if st.button("Batal", key=f"nox_{exam_id}", width="stretch"):
                    st.session_state[f"confirm_exam_{exam_id}"] = False
                    st.rerun()


# ============================================================
# 12. HALAMAN: ANALITIK KLINIS
# ============================================================
def page_analytics(user: dict) -> None:
    page_head("Analitik Epidemiologi & Mutu", "Distribusi prevalensi lesi dan performa keyakinan deteksi pada unit Anda.")

    exams = load_exams(user["id"])
    dets = load_detections(user["id"])
    if exams.empty:
        st.info("Analitik akan tersedia setelah terdapat rekaman pemeriksaan tersimpan.")
        return

    primary = THEMES[st.session_state.theme]["primary"]

    hide_demo = st.toggle("Kecualikan rekaman mode simulasi (demo)", value=True)
    if hide_demo:
        exams = exams[exams["is_demo"] == 0]
        dets = dets[dets["is_demo"] == 0]
        if exams.empty:
            st.info("Seluruh data pada akun ini berasal dari mode simulasi.")
            return

    c1, c2, c3, c4 = st.columns(4)
    positive = exams[exams["n_detections"] > 0]
    with c1:
        kpi("Total Citra Dianalisis", f"{len(exams)}", "Rekam klinis valid", "text", "clipboard", "blue", "Volume pemeriksaan")
    with c2:
        rate = len(positive) / len(exams) * 100 if len(exams) else 0
        kpi("Prevalensi Temuan Positif", f"{rate:.0f}%", f"{len(positive)} dari {len(exams)} citra", "text", "activity", "teal", "Rasio deteksi")
    with c3:
        kpi(
            "Akumulasi Deteksi Lesi",
            f"{len(dets)}",
            f"{len(dets)/len(exams):.1f} lesi per citra" if len(exams) else "",
            "text",
            "users",
            "green",
            "Total bounding-box",
        )
    with c4:
        kpi(
            "Rerata Skor Nyeri (VAS)",
            f"{pd.to_numeric(exams['s_severity'], errors='coerce').fillna(0).mean():.1f}/10",
            "Skala nyeri pasien",
            "text",
            "alert",
            "amber",
            "Keluhan subjektif",
        )

    g1, g2 = st.columns(2, gap="large")

    with g1:
        with st.container(border=True):
            st.markdown("### Prevalensi Berdasarkan Kelas Lesi")
            if dets.empty:
                st.caption("Belum ada deteksi positif.")
            elif alt is not None:
                vc = dets["label"].value_counts().reset_index()
                vc.columns = ["Kelas", "Jumlah"]
                st.altair_chart(
                    alt.Chart(vc)
                    .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                    .encode(
                        x=alt.X("Jumlah:Q", title=None),
                        y=alt.Y("Kelas:N", sort="-x", title=None),
                        color=alt.value(primary),
                        tooltip=["Kelas", "Jumlah"],
                    )
                    .properties(height=max(210, 34 * len(vc))),
                    width="stretch",
                )
            else:
                st.bar_chart(dets["label"].value_counts())

    with g2:
        with st.container(border=True):
            st.markdown("### Sebaran Confidence Score per Kelas")
            if dets.empty:
                st.caption("Belum ada deteksi positif.")
            elif alt is not None:
                st.altair_chart(
                    alt.Chart(dets)
                    .mark_boxplot(extent="min-max", color=primary)
                    .encode(
                        x=alt.X("confidence:Q", title="Keyakinan Model", scale=alt.Scale(domain=[0, 1])),
                        y=alt.Y("label:N", title=None),
                    )
                    .properties(height=max(210, 34 * dets["label"].nunique())),
                    width="stretch",
                )
            else:
                st.dataframe(dets.groupby("label")["confidence"].describe(), width="stretch")


# ============================================================
# 13. HALAMAN: ENSIKLOPEDIA (FORMULARIUM LESI)
# ============================================================
def page_encyclopedia() -> None:
    page_head(
        "Formularium & Referensi Lesi",
        "Panduan nomenklatur klinis, etiologi, protokol tatalaksana, dan red flags untuk 8 kelas deteksi.",
    )

    c1, c2 = st.columns([2.2, 1])
    with c1:
        q = st.text_input(
            "Cari",
            placeholder="Cari nomenklatur klinis, gejala, atau tatalaksana...",
            label_visibility="collapsed",
        )
    with c2:
        level = st.selectbox(
            "Filter Prioritas",
            ["Semua", "Rendah", "Sedang", "Sedang–Tinggi"],
            label_visibility="collapsed",
        )

    items = []
    for key, info in LESION_INFO.items():
        blob = " ".join(str(v) for v in info.values()) + " " + key
        if q and q.lower() not in blob.lower():
            continue
        if level != "Semua" and info["urgensi"] != level:
            continue
        items.append((key, info))

    if not items:
        st.warning("Tidak ada entri formularium yang cocok dengan pencarian.")
        return

    for i in range(0, len(items), 2):
        cols = st.columns(2, gap="large")
        for col, (key, info) in zip(cols, items[i : i + 2]):
            with col, st.container(border=True):
                a, b = st.columns([3, 1])
                with a:
                    st.markdown(
                        f"<span class='mono' style='font-size:.72rem;color:var(--primary)'>CLASS: {esc(key.upper())}</span>"
                        f"<h4 style='margin:2px 0 2px 0'>{esc(info['nama_klinis'])}</h4>"
                        f"<div class='det-sub'>{esc(info['awam'])}</div>",
                        unsafe_allow_html=True,
                    )
                with b:
                    st.markdown(
                        f"<div style='text-align:right;padding-top:4px'>{pill(info['urgensi'], urgency_tone(info['urgensi']))}</div>",
                        unsafe_allow_html=True,
                    )
                st.write(info["deskripsi"])
                st.markdown(f"**Etiologi:** {info['etiologi']}")
                st.markdown(f"**Protokol Tatalaksana:** {info['tatalaksana']}")
                with st.expander("Diagnosis Banding & Red Flags"):
                    st.markdown(f"**Diagnosis Banding:** {info['banding']}")
                    st.markdown(f"**Tanda Bahaya (Red Flag):** {info['red_flag']}")


# ============================================================
# 14. HALAMAN: PENGATURAN SISTEM
# ============================================================
def page_settings(user: dict, weights: Optional[Path]) -> None:
    page_head("Pengaturan Workstation", "Konfigurasi kredensial klinisi, diagnostik mesin AI/CV, dan cadangan arsip.")

    t_prof, t_sec, t_model, t_data, t_about = st.tabs(
        ["Profil Klinisi", "Keamanan Akses", "Diagnostik Mesin AI", "Manajemen Arsip", "Tentang Sistem"]
    )

    with t_prof:
        with st.container(border=True):
            with st.form("form_profil"):
                c1, c2 = st.columns(2)
                with c1:
                    fn = st.text_input("Nama Lengkap & Gelar", user["full_name"])
                    rl = st.text_input("Peran / Jabatan Klinis", user.get("role") or "")
                with c2:
                    inst = st.text_input("Rumah Sakit / Klinik", user.get("institution") or "")
                    st.text_input("Username Sistem", user["username"], disabled=True)
                if st.form_submit_button("Simpan Profil", type="primary"):
                    update_profile(user["id"], fn, rl, inst)
                    updated = get_user(user["id"])
                    if updated:
                        st.session_state.user = dict(updated)
                    st.success("Profil klinisi diperbarui.")
                    st.rerun()

    with t_sec:
        with st.container(border=True):
            st.markdown("### Pembaruan Kata Sandi")
            with st.form("form_sandi"):
                old = st.text_input("Kata sandi saat ini", type="password")
                n1 = st.text_input("Kata sandi baru", type="password")
                n2 = st.text_input("Konfirmasi kata sandi baru", type="password")
                if st.form_submit_button("Perbarui Kata Sandi", type="primary"):
                    if n1 != n2:
                        st.error("Konfirmasi kata sandi baru tidak cocok.")
                    else:
                        ok, msg = change_password(user["id"], old, n1)
                        (st.success if ok else st.error)(msg)

    with t_model:
        with st.container(border=True):
            st.markdown("### Telemetri & Koneksi Groq CDSS")
            st.caption("Uji konektivitas antara deployment aplikasi dan layanan inferensi Groq AI untuk sintesis klinis.")

            if st.button("Jalankan Tes Koneksi Groq", key="test_groq_connection", width="stretch", type="primary"):
                with st.spinner("Memverifikasi endpoint Groq..."):
                    ok, msg = test_groq_connection()
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

            gstate = _groq_state()
            diag = gstate["diagnostic"]
            diagnostic_rows = [
                ("Kredensial API Key", pill("TERBACA", "low") if GROQ_API_KEY else pill("TIDAK DITEMUKAN", "high")),
                ("Paket Groq SDK", pill("TERPASANG", "low") if Groq else pill("BELUM TERPASANG", "high")),
                ("Inisialisasi Client", pill("SIAP", "low") if MODEL_AI else pill("BELUM SIAP", "high")),
                (
                    "Status Koneksi Endpoint",
                    pill(diag.get("status", "Belum dites"), "low" if diag.get("status") == "BERHASIL" else "neutral"),
                ),
                ("Model LLM Aktif", f"<span class='mono'>{esc(GROQ_MODEL_NAME)}</span>"),
            ]
            st.markdown(
                "".join(
                    f"<div class='det-row'><span class='det-sub'>{esc(k)}</span>"
                    f"<span class='det-name'>{v}</span></div>"
                    for k, v in diagnostic_rows
                ),
                unsafe_allow_html=True,
            )

            if diag.get("status") == "KONEKSI GAGAL":
                st.info(
                    "API key terbaca, tetapi permintaan ke server Groq gagal. "
                    "Deteksi YOLO dan protokol fallback berbasis aturan tetap beroperasi normal."
                )
            elif diag.get("status") == "API OK, MODEL TIDAK TERSEDIA":
                st.warning("Koneksi ke Groq berhasil, namun model yang dikonfigurasi tidak tersedia untuk API key ini.")

            if GROQ_INIT_ERROR:
                st.caption(f"Log inisialisasi: {GROQ_INIT_ERROR}")
            if gstate.get("last_error"):
                st.caption(f"Log error terakhir: {gstate['last_error']}")

            st.markdown("### Status Mesin Computer Vision (YOLO)")
            local_rows = [
                ("Pustaka Ultralytics", pill("TERPASANG", "low") if YOLO else pill("BELUM TERPASANG", "high")),
                ("Arsitektur Aktif", f"<span class='mono'>{esc(st.session_state.model_version)}</span>"),
                ("Berkas Bobot", f"<span class='mono'>{esc(weights.name)}</span>" if weights else pill("TIDAK DITEMUKAN", "med")),
                ("Ambang Keyakinan (Conf)", f"<span class='mono'>{st.session_state.conf_thr:.2f}</span>"),
                ("Ambang IoU (NMS)", f"<span class='mono'>{st.session_state.iou_thr:.2f}</span>"),
            ]
            st.markdown(
                "".join(
                    f"<div class='det-row'><span class='det-sub'>{esc(k)}</span>"
                    f"<span class='det-name'>{v}</span></div>"
                    for k, v in local_rows
                ),
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown("### Mode Simulasi (Demo)")
            demo = st.toggle("Aktifkan deteksi simulasi saat bobot model tidak tersedia", value=st.session_state.demo_mode)
            if demo != st.session_state.demo_mode:
                st.session_state.demo_mode = demo
                st.rerun()

    with t_data:
        exams = load_exams(user["id"])
        pats = list_patients(user["id"])
        folder = IMG_DIR / user["id"]
        size_mb = sum(f.stat().st_size for f in folder.glob("*")) / 1e6 if folder.exists() else 0

        c1, c2, c3 = st.columns(3)
        with c1:
            kpi("Total Pemeriksaan", f"{len(exams)}", "Rekam tersimpan", "text", "clipboard", "blue", "Basis data")
        with c2:
            kpi("Direktori Pasien", f"{len(pats)}", "Identitas terdaftar", "text", "users", "teal", "Pasien")
        with c3:
            kpi("Kapasitas Citra", f"{size_mb:.1f} MB", str(folder), "text", "activity", "green", "Penyimpanan lokal")

        with st.container(border=True):
            st.markdown("### Cadangan & Ekspor Penuh")
            inc = st.toggle("Sertakan berkas citra intraoral dalam arsip ZIP", value=True)
            st.download_button(
                "Unduh Arsip Akun (ZIP)",
                build_export_zip(user["id"], inc),
                file_name=f"mammouth_arsip_{user['username']}.zip",
                mime="application/zip",
                type="primary",
            )

    with t_about:
        with st.container(border=True):
            st.markdown(f"### {APP_NAME} Clinical Workstation v{APP_VERSION}")
            st.write(
                "Platform pendukung keputusan klinis (CDSS) untuk skrining lesi rongga mulut berbasis computer vision "
                "dan sintesis anamnesis terstruktur."
            )


# ============================================================
# 15. ROUTER
# ============================================================
def main() -> None:
    if st.session_state.user is None:
        render_login()
        return

    user = st.session_state.user
    fresh = get_user(user["id"])
    if fresh is None:
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()
    user = dict(fresh)
    st.session_state.user = user

    weights = find_weights(st.session_state.model_version)
    model = load_model(st.session_state.model_version, str(weights) if weights else "")
    render_sidebar(user)
    render_workstation_bar(user, weights)

    page = st.session_state.page
    if page == "Ringkasan":
        page_overview(user, weights)
    elif page == "Skrining":
        page_screening(user, model, weights)
    elif page == "Pasien":
        page_patients(user)
    elif page in ("Rekam_medis", "Rekam medis"):
        page_records(user)
    elif page == "Analitik":
        page_analytics(user)
    elif page == "Ensiklopedia":
        page_encyclopedia()
    elif page == "Pengaturan":
        page_settings(user, weights)
    else:
        page_overview(user, weights)

    st.markdown(
        f"<hr><p style='font-size:.75rem;color:var(--muted);text-align:center'>"
        f"{APP_NAME} Clinical Workstation v{APP_VERSION} · Sistem pendukung keputusan skrining klinis, bukan pengganti diagnosis dokter gigi.</p>",
        unsafe_allow_html=True,
    )


main()
