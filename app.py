from __future__ import annotations

from pathlib import Path
from io import BytesIO
from typing import Optional
import time
import hashlib

import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO
from models.dl.swin_inference import load_swin_checkpoint, classify_image


# ============================================================
# CONFIGURATION
# ============================================================
APP_DIR = Path(__file__).resolve().parent
SWIN_PATH = APP_DIR / "results" / "dl_multilabel" / "swin_t" / "best.pt"
MODEL_CANDIDATES = [
    APP_DIR / "models" / "weights" / "yolo" / "best.pt",
    APP_DIR / "best.pt",
    APP_DIR / "runs" / "detect" / "runs" / "wood_defects" / "weights" / "best.pt",
    APP_DIR / "runs" / "detect" / "wood_defects" / "weights" / "best.pt",
    APP_DIR / "runs" / "wood_defects" / "weights" / "best.pt",
]

st.set_page_config(
    page_title="WoodDefect AI | Inspection Studio",
    page_icon="🪵",
    layout="wide",
    initial_sidebar_state="expanded",
)


def find_model() -> Optional[Path]:
    return next((p for p in MODEL_CANDIDATES if p.is_file()), None)


@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    return YOLO(model_path)


@st.cache_resource(show_spinner=False)
def load_swin_model(model_path: str, modified_ns: int):
    return load_swin_checkpoint(model_path)


def class_name(names, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), f"Classe {class_id}")))
    if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
        return str(names[class_id])
    return f"Classe {class_id}"


def make_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def make_image_bytes(rgb_array) -> bytes:
    image = Image.fromarray(rgb_array)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# ============================================================
# PREMIUM UI THEME
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
      --bg: #f4f7fb;
      --panel: #ffffff;
      --ink: #172235;
      --muted: #758198;
      --line: #e7ecf3;
      --navy: #14243a;
      --blue: #356df3;
      --cyan: #18a7a1;
      --green: #159b76;
    }

    html, body, [class*="css"] {
      font-family: 'DM Sans', 'Manrope', sans-serif;
    }
    .stApp { background: var(--bg); }
    [data-testid="stHeader"] { background: rgba(244,247,251,.88); }
    [data-testid="stToolbar"] { right: 1rem; }
    .block-container {
      max-width: 1480px;
      padding-top: 1.5rem;
      padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
      background: #14243a;
      border-right: 1px solid rgba(255,255,255,.07);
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
      background:linear-gradient(135deg,#356df3,#18a7a1);
      color:white; font-size:1.35rem; box-shadow:0 8px 22px rgba(53,109,243,.22);
    }
    .brand-name { font-size:1.08rem; font-weight:800; color:#172235; line-height:1.15; }
    .brand-sub { font-size:.72rem; color:#8290a5; margin-top:.18rem; letter-spacing:.08em; text-transform:uppercase; }
    .status-pill {
      border:1px solid #d8eee7; background:#effaf6; color:#168363;
      border-radius:999px; padding:.42rem .75rem; font-size:.76rem; font-weight:700;
      white-space:nowrap;
    }
    .hero {
      background:linear-gradient(115deg,#14243a 0%,#203d60 58%,#246c78 100%);
      border-radius:22px; padding:1.55rem 1.8rem; color:white;
      box-shadow:0 14px 36px rgba(20,36,58,.13);
      margin-bottom:1.35rem; position:relative; overflow:hidden;
    }
    .hero:after {
      content:""; position:absolute; width:260px; height:260px; border-radius:50%;
      border:1px solid rgba(255,255,255,.10); right:8%; top:-150px;
      box-shadow:0 0 0 28px rgba(255,255,255,.025),0 0 0 58px rgba(255,255,255,.02);
    }
    .hero-kicker { color:#9edbd6; font-size:.72rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; }
    .hero-title { font-size:1.7rem; line-height:1.2; font-weight:800; margin:.45rem 0; color:#fff; }
    .hero-copy { color:#c8d5e5; font-size:.91rem; max-width:700px; line-height:1.55; }
    .hero-chip {
      display:inline-block; margin-top:.9rem; padding:.36rem .65rem; border-radius:8px;
      background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.13);
      color:#e8f2fa; font-size:.72rem; font-weight:600;
    }
    .section-head {
      display:flex; align-items:center; justify-content:space-between;
      margin:1.35rem 0 .75rem;
    }
    .section-caption { color:#8490a4; font-size:.78rem; }
    .metric-card {
      background:white; border:1px solid var(--line); border-radius:16px;
      padding:1rem 1.05rem; min-height:112px;
      box-shadow:0 3px 12px rgba(28,45,75,.025);
    }
    .metric-label { color:#8290a5; font-size:.76rem; font-weight:650; }
    .metric-value { color:#172235; font-size:1.65rem; font-weight:800; margin-top:.35rem; line-height:1.1; }
    .metric-note { color:#9aa5b6; font-size:.7rem; margin-top:.35rem; }
    .panel {
      background:#fff; border:1px solid var(--line); border-radius:17px;
      padding:1rem; box-shadow:0 3px 12px rgba(28,45,75,.025);
    }
    .panel-title { font-weight:750; color:#1c2b40; font-size:.94rem; margin-bottom:.2rem; }
    .panel-sub { color:#8a96a9; font-size:.75rem; margin-bottom:.8rem; }
    .empty-state {
      border:1.5px dashed #d6deea; border-radius:18px; padding:2.2rem 1rem;
      text-align:center; background:rgba(255,255,255,.65);
    }
    .empty-icon { font-size:2.2rem; margin-bottom:.6rem; }
    .empty-title { color:#26364d; font-weight:750; font-size:1rem; }
    .empty-copy { color:#8995a8; font-size:.82rem; margin-top:.3rem; }
    .small-label { font-size:.7rem; color:#8a96a9; text-transform:uppercase; letter-spacing:.08em; font-weight:800; }
    div.stButton > button[kind="primary"] {
      background:linear-gradient(100deg,#356df3,#287fca); border:0; border-radius:11px;
      min-height:2.85rem; font-weight:750; box-shadow:0 7px 16px rgba(53,109,243,.18);
    }
    div.stButton > button[kind="primary"]:hover { background:linear-gradient(100deg,#285bd4,#176daF); }
    .stDownloadButton > button {
      border-radius:10px; border:1px solid #dce4ef; color:#30425d; font-weight:700;
      background:white;
    }
    [data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
    .footer {
      margin-top:2.2rem; padding-top:1rem; border-top:1px solid #e5eaf1;
      color:#9aa5b5; font-size:.72rem; display:flex; justify-content:space-between; gap:1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div style="padding:.3rem 0 1.25rem">
          <div style="font-size:1.4rem;font-weight:800;color:white">WOOD<span style="color:#55c8c0">DEFECT</span></div>
          <div style="font-size:.68rem;letter-spacing:.16em;color:#91a4bd;text-transform:uppercase">AI inspection studio</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Configuration du modèle")

    found_model = find_model()
    if found_model:
        model_path = str(found_model)
        st.success(f"Modèle prêt · {found_model.name}")
    else:
        st.warning("Checkpoint non détecté")
        model_upload = st.file_uploader(
            "Importer un modèle YOLO (.pt)",
            type=["pt"],
            key="model_upload",
        )
        model_path = None
        if model_upload:
            model_folder = APP_DIR / ".streamlit_models"
            model_folder.mkdir(exist_ok=True)
            saved = model_folder / model_upload.name
            saved.write_bytes(model_upload.getvalue())
            model_path = str(saved)
            st.success(f"Modèle chargé · {saved.name}")

    st.markdown("---")
    st.markdown("### Classification Swin-T")
    if SWIN_PATH.is_file():
        st.success("Checkpoint Swin-T disponible")
    else:
        st.warning("Checkpoint Swin-T absent")
        st.caption("Placez best.pt dans results/dl_multilabel/swin_t/.")

    st.markdown("### Paramètres d'inférence")
    confidence = st.slider("Confiance minimale", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("Seuil IoU / NMS", 0.10, 0.90, 0.45, 0.05)
    imgsz = st.select_slider("Résolution d'analyse", [320, 416, 512, 640, 768, 960, 1280], value=640)
    st.markdown("---")
    st.markdown("### Affichage")
    draw_labels = st.toggle("Afficher les classes", value=True)
    draw_conf = st.toggle("Afficher les confiances", value=True)
    st.caption("Les paramètres sont appliqués à chaque nouvelle analyse.")


# ============================================================
# HEADER
# ============================================================
st.markdown(
    """
    <div class="topline">
      <div class="brand">
        <div class="brand-mark">⌁</div>
        <div>
          <div class="brand-name">WoodDefect AI</div>
          <div class="brand-sub">Inspection & analysis platform</div>
        </div>
      </div>
      <div class="status-pill">● &nbsp; Plateforme prête</div>
    </div>
    <div class="hero">
      <div class="hero-kicker">Computer vision · Quality control</div>
      <div class="hero-title">Inspection intelligente des défauts du bois</div>
      <div class="hero-copy">
        Analysez une image avec YOLO pour localiser les défauts et Swin-T pour
        classifier leur présence dans l’image entière.
      </div>
      <span class="hero-chip">YOLO · Localisation &nbsp; | &nbsp; Swin-T · Classification</span>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MAIN WORKSPACE
# ============================================================
st.markdown(
    '<div class="section-head"><div><h2 style="margin:0">Espace d’inspection</h2>'
    '<div class="section-caption">Importez une image pour démarrer une nouvelle analyse.</div></div></div>',
    unsafe_allow_html=True,
)

upload_col, info_col = st.columns([1.45, 1], gap="large")

with upload_col:
    uploaded = st.file_uploader(
        "Importer une image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        label_visibility="collapsed",
        help="Formats acceptés : JPG, JPEG, PNG, BMP, WEBP.",
        key="image_upload",
    )

with info_col:
    st.markdown(
        """
        <div class="panel" style="height:100%">
          <div class="panel-title">Guide rapide</div>
          <div class="panel-sub">Votre workflow en trois étapes</div>
          <div style="display:flex;gap:.7rem;align-items:flex-start;margin:.65rem 0">
            <span style="background:#edf3ff;color:#356df3;border-radius:9px;padding:.35rem .55rem;font-weight:800">01</span>
            <div><b style="color:#26364d;font-size:.83rem">Importer</b><div style="color:#8995a8;font-size:.74rem">Choisissez une photo du bois à inspecter.</div></div>
          </div>
          <div style="display:flex;gap:.7rem;align-items:flex-start;margin:.65rem 0">
            <span style="background:#eaf8f6;color:#159b91;border-radius:9px;padding:.35rem .55rem;font-weight:800">02</span>
            <div><b style="color:#26364d;font-size:.83rem">Analyser</b><div style="color:#8995a8;font-size:.74rem">Lancez la prédiction avec le checkpoint entraîné.</div></div>
          </div>
          <div style="display:flex;gap:.7rem;align-items:flex-start;margin:.65rem 0">
            <span style="background:#f1efff;color:#7863d8;border-radius:9px;padding:.35rem .55rem;font-weight:800">03</span>
            <div><b style="color:#26364d;font-size:.83rem">Consulter</b><div style="color:#8995a8;font-size:.74rem">Examinez les détections et exportez le rapport.</div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if uploaded is None:
    st.markdown(
        """
        <div class="empty-state">
          <div class="empty-icon">🖼️</div>
          <div class="empty-title">Aucune image sélectionnée</div>
          <div class="empty-copy">Déposez une image dans la zone d'import ci-dessus pour préparer l'inspection.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    try:
        source_image = Image.open(uploaded).convert("RGB")
    except Exception as exc:
        st.error(f"Le fichier image n'a pas pu être lu : {exc}")
        st.stop()

    st.markdown(
        '<div class="section-head"><div><h2 style="margin:0">Image sélectionnée</h2>'
        '<div class="section-caption">Vérifiez le fichier avant de lancer la détection.</div></div></div>',
        unsafe_allow_html=True,
    )
    preview_col, details_col = st.columns([1.25, 1], gap="large")
    with preview_col:
        st.image(source_image, use_container_width=True)
    with details_col:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Détails du fichier</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="small-label">Nom du fichier</div><div style="font-weight:700;color:#26364d;margin:.2rem 0 .8rem">{uploaded.name}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="small-label">Dimensions</div><div style="font-weight:700;color:#26364d;margin:.2rem 0 .8rem">{source_image.width} × {source_image.height} px</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="small-label">Format</div><div style="font-weight:700;color:#26364d;margin:.2rem 0 .8rem">{source_image.format or uploaded.type or "Image"}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="small-label">Taille</div><div style="font-weight:700;color:#26364d;margin:.2rem 0 .8rem">{len(uploaded.getvalue()) / 1024:.1f} Ko</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<div style='height:.8rem'></div>", unsafe_allow_html=True)
    run_col, hint_col = st.columns([1, 2])
    with run_col:
        launch = st.button(
            "▶  Lancer l'inspection",
            type="primary",
            use_container_width=True,
            disabled=(model_path is None),
        )
    with hint_col:
        if model_path is None:
            st.warning("Ajoutez `best.pt` dans models/weights/yolo ou importez-le dans la barre latérale.")
        else:
            st.caption("Le modèle entraîné sera utilisé avec les paramètres définis dans la barre latérale.")

    if launch:
        try:
            start = time.perf_counter()
            with st.spinner("Analyse en cours · le modèle examine votre image..."):
                model = load_model(model_path)
                prediction = model.predict(
                    source=source_image,
                    conf=confidence,
                    iou=iou,
                    imgsz=imgsz,
                    verbose=False,
                )[0]
            elapsed = time.perf_counter() - start

            annotated_bgr = prediction.plot(labels=draw_labels, conf=draw_conf)
            annotated_rgb = annotated_bgr[:, :, ::-1]

            detections = []
            boxes = prediction.boxes
            if boxes is not None and len(boxes):
                coords = boxes.xyxy.cpu().tolist()
                class_ids = boxes.cls.cpu().tolist()
                scores = boxes.conf.cpu().tolist()
                for box, cid, score in zip(coords, class_ids, scores):
                    x1, y1, x2, y2 = box
                    detections.append({
                        "Classe": class_name(model.names, int(cid)),
                        "Confiance": float(score),
                        "X min": round(x1, 1),
                        "Y min": round(y1, 1),
                        "X max": round(x2, 1),
                        "Y max": round(y2, 1),
                    })

            classification = None
            classification_error = None
            classification_seconds = None
            if SWIN_PATH.is_file():
                try:
                    cls_start = time.perf_counter()
                    with st.spinner("Classification multi-étiquette avec Swin-T..."):
                        bundle = load_swin_model(str(SWIN_PATH), SWIN_PATH.stat().st_mtime_ns)
                        classification = classify_image(source_image, bundle)
                    classification_seconds = time.perf_counter() - cls_start
                except Exception as exc:
                    classification_error = str(exc)
            else:
                classification_error = "Checkpoint Swin-T absent."

            df = pd.DataFrame(detections, columns=[
                "Classe", "Confiance", "X min", "Y min", "X max", "Y max"
            ])
            st.session_state["inspection_result"] = {
                "image": annotated_rgb,
                "data": df,
                "elapsed": elapsed,
                "filename": uploaded.name,
                "model": Path(model_path).name,
                "image_hash": hashlib.sha256(uploaded.getvalue()).hexdigest(),
                "confidence": confidence,
                "imgsz": imgsz,
                "classification": classification,
                "classification_error": classification_error,
                "classification_seconds": classification_seconds,
            }
        except Exception as exc:
            st.error(f"Échec de l'inspection : {exc}")
            st.exception(exc)

# ============================================================
# RESULTS (persist across Streamlit reruns)
# ============================================================
result_data = st.session_state.get("inspection_result")
if result_data and (uploaded is None or result_data.get("image_hash") != hashlib.sha256(uploaded.getvalue()).hexdigest()):
    result_data = None
if result_data:
    df = result_data["data"]
    count = len(df)
    mean_conf = float(df["Confiance"].mean()) if count else 0.0
    best_conf = float(df["Confiance"].max()) if count else 0.0

    st.markdown(
        '<div class="section-head"><div><h2 style="margin:0">Rapport d’inspection</h2>'
        '<div class="section-caption">Résultats de la dernière analyse exécutée.</div></div>'
        '<span class="status-pill">✓ Analyse terminée</span></div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    metrics = [
        ("Défauts détectés", str(count), "Nombre total de bounding boxes"),
        ("Confiance moyenne", f"{mean_conf:.1%}" if count else "—", "Sur les détections retenues"),
        ("Meilleure confiance", f"{best_conf:.1%}" if count else "—", "Score maximal observé"),
        ("Temps d'analyse", f"{result_data['elapsed']:.2f} s", "Durée de l'inférence"),
    ]
    for col, (label, value, note) in zip([m1, m2, m3, m4], metrics):
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    image_tab, table_tab, summary_tab, classification_tab = st.tabs(["🖼️  Image annotée", "📋  Détails des détections", "📈  Analyse par classe", "🧠  Classification Swin-T"])

    with image_tab:
        img_col, meta_col = st.columns([1.55, 1], gap="large")
        with img_col:
            st.image(result_data["image"], use_container_width=True)
        with meta_col:
            st.markdown(
                f"""
                <div class="panel">
                  <div class="panel-title">Synthèse de l'exécution</div>
                  <div class="panel-sub">Informations associées à cette inspection</div>
                  <div class="small-label">Image analysée</div>
                  <div style="font-weight:700;color:#26364d;margin:.2rem 0 .85rem;overflow-wrap:anywhere">{result_data['filename']}</div>
                  <div class="small-label">Checkpoint</div>
                  <div style="font-weight:700;color:#26364d;margin:.2rem 0 .85rem">{result_data['model']}</div>
                  <div class="small-label">Seuil de confiance</div>
                  <div style="font-weight:700;color:#26364d;margin:.2rem 0 .85rem">{result_data['confidence']:.2f}</div>
                  <div class="small-label">Résolution</div>
                  <div style="font-weight:700;color:#26364d;margin:.2rem 0 .85rem">{result_data['imgsz']}px</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button(
                "⬇  Télécharger l'image annotée",
                data=make_image_bytes(result_data["image"]),
                file_name="wood_defect_detection.png",
                mime="image/png",
                use_container_width=True,
            )

    with table_tab:
        if count:
            display_df = df.copy()
            display_df["Confiance"] = display_df["Confiance"].map(lambda x: f"{x:.2%}")
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇  Exporter le rapport CSV",
                data=make_csv(df),
                file_name="rapport_inspection_bois.csv",
                mime="text/csv",
            )
        else:
            st.info("Aucune détection n'a été produite pour cette image avec le seuil actuel.")

    with summary_tab:
        if count:
            counts = df["Classe"].value_counts().rename_axis("Classe").reset_index(name="Nombre")
            st.markdown('<div class="panel-title">Répartition des défauts détectés</div>', unsafe_allow_html=True)
            chart_col, table_col = st.columns([1.3, 1], gap="large")
            with chart_col:
                st.bar_chart(counts.set_index("Classe"), use_container_width=True)
            with table_col:
                st.dataframe(counts, use_container_width=True, hide_index=True)
                st.caption("Comptage calculé à partir des détections de cette image.")
        else:
            st.info("La répartition par classe sera disponible lorsqu'au moins un défaut sera détecté.")

    with classification_tab:
        rows = result_data.get("classification")
        if rows is None:
            st.warning(f"Classification indisponible : {result_data.get('classification_error') or 'checkpoint absent'}")
        else:
            cls_df = pd.DataFrame(rows)
            positives = cls_df.loc[cls_df["Présent"], "Classe"].tolist()
            st.subheader("Défauts présents selon Swin-T")
            if positives:
                st.write(", ".join(positives))
            else:
                st.info("Aucune classe ne dépasse son seuil de décision.")
            st.caption("Classification de l’image entière. Les scores sont indépendants des boîtes YOLO.")
            st.dataframe(cls_df.style.format({"Score": "{:.1%}", "Seuil": "{:.1%}"}),
                         use_container_width=True, hide_index=True)
            st.caption(f"Temps Swin-T : {result_data['classification_seconds']:.2f} s, chargement éventuel inclus.")
            st.download_button("⬇  Exporter la classification CSV", data=make_csv(cls_df),
                               file_name="classification_swin_t.csv", mime="text/csv")

st.markdown(
    """
    <div class="footer">
      <span>WOODDEFECT AI · Inspection Studio</span>
      <span>YOLO + Swin-T · Local project</span>
    </div>
    """,
    unsafe_allow_html=True,
)
