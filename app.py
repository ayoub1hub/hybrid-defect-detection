from pathlib import Path

import streamlit as st

from ui.inspection import render_inspection

APP_DIR = Path(__file__).resolve().parent
st.set_page_config(
    page_title="WoodDefect AI | Inspection Studio",
    page_icon="🪵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# PREMIUM UI THEME
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
      --bg: #f5f0e8;
      --panel: #fffdf8;
      --ink: #30261f;
      --muted: #81756a;
      --line: #e4dccf;
      --navy: #34271f;
      --wood: #89583b;
      --amber: #c89546;
      --sage: #74785a;
    }

    html, body, [class*="css"] {
      font-family: 'DM Sans', 'Manrope', sans-serif;
    }
    .stApp { background: var(--bg); }
    [data-testid="stHeader"] { background: rgba(245,240,232,.88); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container {
      max-width: 1480px;
      padding-top: 1.5rem;
      padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
      background: #34271f;
      border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #e9eff8; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
      color: #aebbd0;
    }
    [data-testid="stSidebar"] .stSlider [data-baseweb="slider"] { padding-top: .5rem; }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
      background: rgba(255,255,255,.06);
      border: 1px dashed rgba(255,255,255,.25);
      border-radius: 12px;
      padding: .5rem;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section,
    [data-testid="stSidebar"] [data-testid="stFileUploader"] small {
      color: #dbe5f4 !important;
    }
    h1, h2, h3 { color: var(--ink); letter-spacing: -.035em; }
    h1 { font-size: 2rem !important; font-weight: 800 !important; }
    h2 { font-size: 1.2rem !important; font-weight: 750 !important; }
    h3 { font-size: 1rem !important; font-weight: 700 !important; }

    .topline {
      display:flex; align-items:center; justify-content:space-between;
      gap:1rem; margin-bottom:1.1rem;
    }
    .brand {
      display:flex; align-items:center; gap:.8rem;
    }
    .brand-mark {
      width:44px; height:44px; border-radius:14px;
      display:flex; align-items:center; justify-content:center;
      background:linear-gradient(135deg,#89583b,#c89546);
      color:white; font-size:1.35rem; box-shadow:0 8px 22px rgba(137,88,59,.24);
    }
    .brand-name { font-size:1.08rem; font-weight:800; color:#30261f; line-height:1.15; }
    .brand-sub { font-size:.72rem; color:#81756a; margin-top:.18rem; letter-spacing:.08em; text-transform:uppercase; }
    .status-pill {
      border:1px solid #ded1bd; background:#f7efdf; color:#76502f;
      border-radius:999px; padding:.42rem .75rem; font-size:.76rem; font-weight:700;
      white-space:nowrap;
    }
    .hero {
      background:linear-gradient(115deg,#34271f 0%,#654633 58%,#9a7048 100%);
      border-radius:22px; padding:1.55rem 1.8rem; color:white;
      box-shadow:0 14px 36px rgba(52,39,31,.16);
      margin-bottom:1.35rem; position:relative; overflow:hidden;
    }
    .hero:after {
      content:""; position:absolute; width:260px; height:260px; border-radius:50%;
      border:1px solid rgba(255,255,255,.10); right:8%; top:-150px;
      box-shadow:0 0 0 28px rgba(255,255,255,.025),0 0 0 58px rgba(255,255,255,.02);
    }
    .hero-kicker { color:#e4c99d; font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
    .hero-title { font-size:1.7rem; line-height:1.2; font-weight:800; margin:.45rem 0; color:#fff; }
    .hero-copy { color:#eadfd2; font-size:.91rem; max-width:700px; line-height:1.55; }
    .hero-chip {
      display:inline-block; margin-top:.9rem; padding:.36rem .65rem; border-radius:8px;
      background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.13);
      color:#e8f2fa; font-size:.72rem; font-weight:600;
    }
    .section-head {
      display:flex; align-items:center; justify-content:space-between;
      margin:1.35rem 0 .75rem;
    }
    .section-caption { color:#81756a; font-size:.78rem; }
    .metric-card {
      background:var(--panel); border:1px solid var(--line); border-radius:16px;
      padding:1rem 1.05rem; min-height:112px;
      box-shadow:0 3px 12px rgba(52,39,31,.035);
    }
    .metric-label { color:#81756a; font-size:.76rem; font-weight:650; }
    .metric-value { color:#30261f; font-size:1.65rem; font-weight:800; margin-top:.35rem; line-height:1.1; }
    .metric-note { color:#9b8f82; font-size:.7rem; margin-top:.35rem; }
    .panel {
      background:var(--panel); border:1px solid var(--line); border-radius:17px;
      padding:1rem; box-shadow:0 3px 12px rgba(52,39,31,.035);
    }
    .panel-title { font-weight:750; color:#30261f; font-size:.94rem; margin-bottom:.2rem; }
    .panel-sub { color:#81756a; font-size:.75rem; margin-bottom:.8rem; }
    .empty-state {
      border:1.5px dashed #d8cbbb; border-radius:18px; padding:2.2rem 1rem;
      text-align:center; background:rgba(255,253,248,.65);
    }
    .empty-icon { font-size:2.2rem; margin-bottom:.6rem; }
    .empty-title { color:#30261f; font-weight:750; font-size:1rem; }
    .empty-copy { color:#81756a; font-size:.82rem; margin-top:.3rem; }
    .small-label { font-size:.7rem; color:#81756a; text-transform:uppercase; letter-spacing:.08em; font-weight:800; }
    div.stButton > button[kind="primary"] {
      background:linear-gradient(100deg,#89583b,#b47a3c); border:0; border-radius:11px;
      min-height:2.85rem; font-weight:750; box-shadow:0 7px 16px rgba(137,88,59,.20);
    }
    div.stButton > button[kind="primary"]:hover { background:linear-gradient(100deg,#74472f,#9b6534); }
    .stDownloadButton > button {
      border-radius:10px; border:1px solid #ded4c5; color:#594537; font-weight:700;
      background:var(--panel);
    }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    .footer {
      margin-top:2.2rem; padding-top:1rem; border-top:1px solid #e2dacd;
      color:#9b8f82; font-size:.72rem; display:flex; justify-content:space-between; gap:1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)



render_inspection(APP_DIR)
