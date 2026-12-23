"""Streamlit workspace for selecting an image and a trained model."""
import hashlib
import threading
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from models.inspection import discover_models, inspect_image, load_inspector


@st.cache_resource(show_spinner=False, max_entries=2)
def cached_inspector(backend, path, modified_ns, size):
    # Streamlit shares cached resources between sessions. Some predictors mutate
    # internal state during inference.
    return load_inspector(backend, path), threading.Lock()


def image_png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def render_inspection(root):
    root = Path(root)
    models = discover_models(root)
    by_key = {model.key: model for model in models}

    with st.sidebar:
        st.markdown("### WoodDefect AI")
        st.caption("Studio d’inspection du bois")
        st.markdown("### Modèle d’analyse")
        if not models:
            st.warning("Aucun modèle entraîné trouvé.")
            st.info("Placez les checkpoints dans les dossiers indiqués dans le README.")
            st.stop()
        selected = st.selectbox("Choisir un modèle entraîné", list(by_key),
                                format_func=lambda key: by_key[key].label)
        spec = by_key[selected]
        detection = spec.backend in ("yolo", "retinanet")
        segmentation = spec.backend == "unet"
        st.caption("Segmentation pixel par pixel" if segmentation else
                   "Détection avec boîtes" if detection else "Classification multi-étiquette")
        st.success(f"{len(models)} modèle(s) disponible(s)")

        confidence, iou, imgsz, show_labels, show_scores = 0.25, 0.45, 640, True, True
        if detection:
            st.markdown("### Paramètres de détection")
            confidence = st.slider("Confiance minimale", 0.05, 0.95, 0.25, 0.05)
            with st.expander("Paramètres avancés"):
                iou = st.slider("Seuil IoU / NMS", 0.10, 0.90, 0.45, 0.05)
                if spec.backend == "yolo":
                    imgsz = st.select_slider("Résolution YOLO", [320, 416, 512, 640, 768, 960, 1280],
                                             value=640)
                show_labels = st.toggle("Afficher les classes", value=True)
                show_scores = st.toggle("Afficher les scores", value=True)
        elif not segmentation:
            st.caption("Chaque classe utilise son seuil enregistré pendant la validation.")

    st.markdown(
        """<div class="topline"><div class="brand"><div class="brand-mark">⌁</div>
        <div><div class="brand-name">WoodDefect AI</div>
        <div class="brand-sub">Inspection & analysis platform</div></div></div></div>
        <div class="hero"><div class="hero-kicker">Computer vision · Quality control</div>
        <div class="hero-title">Inspection des défauts du bois</div>
        <div class="hero-copy">Choisissez une image et un modèle entraîné pour lancer
        une analyse et consulter ses résultats.</div></div>""",
        unsafe_allow_html=True,
    )
    st.subheader("1. Choisir une image")
    samples_root = root / "data/wood_yolo/images"
    splits = [split for split in ("val", "test", "train")
              if (samples_root / split).is_dir()]
    examples = sorted((root / "examples/wood").glob("*.jpg"))
    sources = ["Importer une image"]
    if examples:
        sources.append("Exemple fourni")
    if splits:
        sources.append("Exemple du dataset")
    source = st.radio("Source de l’image", sources, horizontal=True) if len(sources) > 1 else sources[0]
    image_bytes, filename = None, None
    if source == "Importer une image":
        uploaded = st.file_uploader("Sélectionner une image", type=["jpg", "jpeg", "png", "bmp", "webp"])
        if uploaded is not None:
            image_bytes, filename = uploaded.getvalue(), uploaded.name
    elif source == "Exemple fourni":
        example = st.selectbox("Image d’exemple", examples, format_func=lambda p: p.stem.replace("_", " "))
        image_bytes, filename = example.read_bytes(), example.name
    else:
        split = st.selectbox("Partition", splits, format_func=lambda s: {
            "val": "Validation", "test": "Test", "train": "Entraînement"}[s])
        paths = sorted(p for p in (samples_root / split).iterdir()
                       if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        if paths:
            sample = st.selectbox("Image du dataset", paths, format_func=lambda p: p.name)
            image_bytes, filename = sample.read_bytes(), sample.name
        else:
            st.info("Cette partition ne contient aucune image compatible.")

    if image_bytes is None:
        st.info("Sélectionnez une image pour préparer l’analyse.")
        return
    try:
        with Image.open(BytesIO(image_bytes)) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError) as exc:
        st.error(f"Impossible de lire cette image · {exc}")
        return

    preview, details = st.columns([1.5, 1], gap="large")
    with preview:
        st.image(image, caption="Image sélectionnée", width="stretch")
    with details:
        st.markdown("#### Image sélectionnée")
        st.write(filename)
        st.caption(f"{image.width} × {image.height} px")
        st.markdown("#### Modèle sélectionné")
        st.write(spec.label)
        st.caption("Segmentation des pixels" if segmentation else
                   "Localisation des défauts" if detection else "Présence de chaque classe dans l’image entière")

    version = spec.version
    settings = (confidence, iou, imgsz, show_labels, show_scores) if detection else ()
    signature = (spec.key, version, hashlib.sha256(image_bytes).hexdigest(), settings)
    if st.button("Lancer l’analyse", type="primary", width="stretch"):
        st.session_state.pop("inspection_result", None)
        try:
            start = time.perf_counter()
            with st.spinner("Chargement et analyse de l’image…"):
                bundle, lock = cached_inspector(spec.backend, spec.key, *version)
                with lock:
                    output = inspect_image(spec.backend, bundle, image, confidence=confidence,
                                           iou=iou, imgsz=imgsz, show_labels=show_labels,
                                           show_scores=show_scores)
            st.session_state["inspection_result"] = {
                "signature": signature, "output": output, "model": spec.label,
                "elapsed": time.perf_counter() - start,
            }
        except Exception as exc:
            st.error(f"Analyse impossible avec {spec.label} · {exc}")

    result = st.session_state.get("inspection_result")
    if not result or result["signature"] != signature:
        return
    output = result["output"]
    df = pd.DataFrame(output["rows"])
    st.subheader("2. Résultats de l’analyse")
    st.caption(f"Modèle · {result['model']} | Durée avec chargement éventuel · {result['elapsed']:.2f} s")

    if output["task"] == "detection":
        st.metric("Détections retenues", len(df))
        image_tab, table_tab = st.tabs(["Image annotée", "Détails"])
        with image_tab:
            source_col, annotated_col = st.columns(2, gap="large")
            with source_col:
                st.caption("Image source")
                st.image(image, width="stretch")
            with annotated_col:
                st.caption("Image avec boîtes de détection")
                st.image(output["image"], width="stretch")
            if df.empty:
                st.info("Aucune boîte à afficher au seuil choisi. L’image annotée correspond à l’image source.")
            st.download_button("Télécharger l’image avec les boîtes", image_png(output["image"]),
                               "inspection_avec_boites.png", "image/png")
        with table_tab:
            if df.empty:
                st.info("Aucune détection au seuil choisi.")
            else:
                st.dataframe(df, width="stretch", hide_index=True)
                st.bar_chart(df["Classe"].value_counts())
    elif output["task"] == "segmentation":
        st.image(output["image"], caption="Masque superposé", width="stretch")
        st.download_button("Télécharger la superposition", image_png(output["image"]),
                           "segmentation_unet.png", "image/png")
        st.dataframe(df.style.format({"Part de l’image": "{:.2%}"}), width="stretch", hide_index=True)
        st.bar_chart(df.set_index("Classe")[["Pixels"]])
    else:
        present = df.loc[df["Présent"], "Classe"].tolist()
        st.metric("Classes retenues", len(present))
        if present:
            st.write(" · ".join(present))
        else:
            st.info("Aucune classe ne dépasse son seuil.")
        st.caption(f"Type de score · {output['score_type']}. Une image peut avoir plusieurs étiquettes.")
        fmt = "{:.3f}" if output["score_type"] == "Marge SVM" else "{:.1%}"
        st.dataframe(df.style.format({"Score": fmt, "Seuil": fmt}),
                     width="stretch", hide_index=True)
        st.bar_chart(df.set_index("Classe")[["Score"]])
    if not df.empty:
        st.download_button("Exporter les résultats CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           "rapport_inspection.csv", "text/csv")
