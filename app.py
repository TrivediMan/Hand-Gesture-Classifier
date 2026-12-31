"""Hand Gesture Classifier — Teachable Machine + Streamlit.

Supports two input modes:
  1. Camera (live webcam snapshot)
  2. Upload file (JPG, JPEG, PNG, WebP)

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import altair as alt
import h5py
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Hand gesture classifier",
    page_icon=":material/pan_tool:",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
SEARCH_DIRS = [
    BASE_DIR,
    BASE_DIR / "Models",
    BASE_DIR / "models",
    BASE_DIR / "model",
]

MODEL_FILENAME = "keras_model.h5"
LABELS_FILENAME = "labels.txt"

DEFAULT_LABELS = [
    "Thums_up",
    "Thumps_down",
    "Open Palm",
    "Fist",
    "peace Sign",
]

# Friendly display names & emojis for common gesture labels
DISPLAY_MAP = {
    "thums_up": ("Thumbs Up", "👍"),
    "thumbs_up": ("Thumbs Up", "👍"),
    "thumps_down": ("Thumbs Down", "👎"),
    "thumbs_down": ("Thumbs Down", "👎"),
    "open palm": ("Open Palm", "🖐️"),
    "open_palm": ("Open Palm", "🖐️"),
    "fist": ("Fist", "✊"),
    "peace sign": ("Peace Sign", "✌️"),
    "peace_sign": ("Peace Sign", "✌️"),
}


def prettify_label(raw_label: str) -> tuple[str, str]:
    """Return (clean_name, emoji) for display while keeping raw labels intact for mapping."""
    key = raw_label.strip().lower()
    if key in DISPLAY_MAP:
        return DISPLAY_MAP[key]
    return raw_label.replace("_", " ").title(), "✋"


def find_file(filename: str, dirs: list[Path]) -> Path | None:
    """Return the first matching file path across candidate directories."""
    for d in dirs:
        candidate = d / filename
        if candidate.is_file():
            return candidate
    return None


def load_labels(labels_path: Path | None) -> tuple[list[str], bool]:
    """Read labels.txt (stripping leading '0 ', '1 ' prefixes). Falls back to defaults."""
    if labels_path is None:
        return list(DEFAULT_LABELS), False

    labels: list[str] = []
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[0].isdigit():
                labels.append(parts[1].strip())
            else:
                labels.append(line)
    return (labels, True) if labels else (list(DEFAULT_LABELS), False)


def _walk_h5_weights(group: h5py.Group) -> dict[str, np.ndarray]:
    """Flatten an HDF5 weight group into { 'layer/weight': ndarray } without trailing ':0'."""
    out: dict[str, np.ndarray] = {}

    def _walk(g, prefix: str = ""):
        for k in g.keys():
            obj = g[k]
            if isinstance(obj, h5py.Group):
                _walk(obj, f"{prefix}{k}/")
            else:
                key = f"{prefix}{k}".split(":", 1)[0]
                out[key] = np.asarray(obj)

    _walk(group)
    return out


def _build_keras3_from_tm_h5(model_path: str):
    """Rebuild a Teachable Machine Keras 2.4 MobileNetV2 .h5 export cleanly in Keras 3."""
    import tensorflow as tf

    with h5py.File(model_path, "r") as f:
        raw_cfg = f.attrs["model_config"]
        cfg = json.loads(raw_cfg.decode("utf-8") if isinstance(raw_cfg, bytes) else raw_cfg)
        top_layers = cfg["config"]["layers"]

        # Find backbone Sequential (contains Functional MobileNetV2) & head Sequential (Dense layers)
        seq_layers = [l for l in top_layers if l.get("class_name") == "Sequential"]
        backbone_seq = next(
            l for l in seq_layers
            if any(sl.get("class_name") == "Functional" for sl in l["config"]["layers"])
        )
        head_seq = next(
            l for l in seq_layers
            if any(sl.get("class_name") == "Dense" for sl in l["config"]["layers"])
        )

        func_cfg = next(sl for sl in backbone_seq["config"]["layers"] if sl.get("class_name") == "Functional")
        # Auto-detect MobileNetV2 alpha width multiplier from block_16_project filter count
        b16_filters = next(
            l["config"]["filters"]
            for l in func_cfg["config"]["layers"]
            if l.get("config", {}).get("name") == "block_16_project"
        )
        alpha_map = {112: 0.35, 160: 0.5, 240: 0.75, 320: 1.0, 416: 1.3, 448: 1.4}
        alpha = alpha_map.get(b16_filters, round(b16_filters / 320.0, 2))

        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(224, 224, 3),
            alpha=alpha,
            include_top=False,
            weights=None,
        )

        bb_name = backbone_seq["config"]["name"]
        bb_weights = _walk_h5_weights(f["model_weights"][bb_name])
        for layer in backbone.layers:
            if not layer.weights:
                continue
            vals = []
            for w in layer.weights:
                wname = w.name
                alt_names = [wname]
                # Keras 2 HDF5 stores DepthwiseConv2D weights under 'depthwise_kernel'
                if wname == "kernel" and isinstance(layer, tf.keras.layers.DepthwiseConv2D):
                    alt_names.append("depthwise_kernel")

                found = None
                for an in alt_names:
                    for candidate in (f"{layer.name}/{an}", f"{layer.name}/{w.path}", w.path):
                        if candidate in bb_weights:
                            found = bb_weights[candidate]
                            break
                    if found is not None:
                        break
                if found is None:
                    for an in alt_names:
                        matches = [
                            v for k, v in bb_weights.items()
                            if k.startswith(f"{layer.name}/") and k.endswith(f"/{an}")
                        ]
                        if len(matches) == 1:
                            found = matches[0]
                            break
                if found is None:
                    raise KeyError(f"Missing backbone weight: {layer.name}/{wname}")
                vals.append(found)
            layer.set_weights(vals)

        inp = tf.keras.Input(shape=(224, 224, 3), name="tm_input")
        x = backbone(inp)
        x = tf.keras.layers.GlobalAveragePooling2D(name="tm_gap")(x)

        head_name = head_seq["config"]["name"]
        head_weights = _walk_h5_weights(f["model_weights"][head_name])
        dense_objs = []
        for sl in head_seq["config"]["layers"]:
            if sl.get("class_name") != "Dense":
                continue
            dcfg = sl["config"]
            dlayer = tf.keras.layers.Dense(
                units=dcfg["units"],
                activation=dcfg.get("activation", "linear"),
                use_bias=dcfg.get("use_bias", True),
                name=dcfg["name"],
            )
            x = dlayer(x)
            dense_objs.append(dlayer)

        full_model = tf.keras.Model(inp, x, name="TeachableMachine_HandGesture")
        for dlayer in dense_objs:
            vals = []
            for w in dlayer.weights:
                found = head_weights.get(f"{dlayer.name}/{w.name}")
                if found is None:
                    raise KeyError(f"Missing head weight: {dlayer.name}/{w.name}")
                vals.append(found)
            dlayer.set_weights(vals)

    return full_model, f"Keras 3 rebuild (MobileNetV2 α={alpha})"


@st.cache_resource(show_spinner="Loading hand gesture model...")
def load_tm_model(model_path: str):
    """Load keras_model.h5 cleanly on both Keras 2 (TF <=2.15) and Keras 3 (TF >=2.16)."""
    import tensorflow as tf

    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        return model, "Direct Keras load"
    except (TypeError, ValueError):
        return _build_keras3_from_tm_h5(model_path)


def preprocess_for_tm(img: Image.Image, center_crop: bool) -> tuple[Image.Image, np.ndarray]:
    """Resize to 224x224 RGB and normalise pixels to [-1, 1] matching Teachable Machine."""
    if center_crop:
        img_224 = ImageOps.fit(img, (224, 224), method=Image.Resampling.LANCZOS)
    else:
        img_224 = img.resize((224, 224), resample=Image.Resampling.LANCZOS)

    arr = np.asarray(img_224, dtype=np.float32)
    normalised = (arr / 127.5) - 1.0
    batch = np.expand_dims(normalised, axis=0)
    return img_224, batch


def confidence_badge(conf: float, threshold: float) -> str:
    if conf >= threshold:
        return ":green-badge[High confidence]"
    if conf >= 0.45:
        return ":orange-badge[Uncertain]"
    return ":red-badge[Low confidence]"


def make_prob_chart(df: pd.DataFrame, top_label: str) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5)
        .encode(
            x=alt.X(
                "Probability:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%", title=None),
            ),
            y=alt.Y("Gesture:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.Gesture == top_label,
                alt.value("#16a34a"),
                alt.value("#64748b"),
            ),
            tooltip=[
                alt.Tooltip("Gesture:N"),
                alt.Tooltip("Raw label:N"),
                alt.Tooltip("Probability:Q", format=".1%"),
            ],
        )
        .properties(height=210)
    )


# ---------------------------------------------------------------------------
# Header & Sidebar (fast UI renders before heavy model load)
# ---------------------------------------------------------------------------
st.title("Hand gesture classifier", icon=":material/pan_tool:")
st.caption(
    "Classify 5 hand gestures (Thumbs Up, Thumbs Down, Open Palm, Fist, Peace Sign) "
    "using your Teachable Machine MobileNetV2 model — via live camera or image upload."
)

model_path = find_file(MODEL_FILENAME, SEARCH_DIRS)
labels_path = find_file(LABELS_FILENAME, SEARCH_DIRS)
raw_labels, labels_from_file = load_labels(labels_path)

with st.sidebar:
    st.header("Controls", icon=":material/tune:")

    input_mode = st.segmented_control(
        "Input mode",
        options=["Camera", "Upload file"],
        default="Camera",
        key="input_mode",
    )
    if input_mode is None:
        input_mode = "Camera"

    center_crop = st.toggle(
        "Center-crop to square",
        value=True,
        help="Matches Teachable Machine's square webcam crop without stretching the hand.",
    )
    conf_thresh = st.slider(
        "High-confidence threshold",
        min_value=0.50,
        max_value=0.95,
        value=0.70,
        step=0.05,
        format="%.2f",
    )
    show_224 = st.toggle("Preview 224×224 model input", value=False)

    with st.container(border=True):
        st.markdown("**Detected files**")
        if model_path:
            st.caption(f":material/check_circle: Model: `{model_path.name}`")
        else:
            st.caption(f":material/error: Missing `{MODEL_FILENAME}`")
        if labels_from_file and labels_path:
            st.caption(f":material/check_circle: Labels: `{labels_path.name}`")
        else:
            st.caption(":material/info: Using built-in 5 gesture labels")

if model_path is None:
    st.error(
        "Could not find `keras_model.h5`. Place it in the same folder as `app.py` "
        "(or inside a `Models/` folder).",
        icon=":material/error:",
    )
    st.stop()

# ---------------------------------------------------------------------------
# Input Widget — Camera or Upload file
# ---------------------------------------------------------------------------
pil_image: Image.Image | None = None

if input_mode == "Camera":
    captured = st.camera_input("Take a photo of your hand gesture", key="gesture_camera")
    if captured is not None:
        pil_image = ImageOps.exif_transpose(Image.open(captured)).convert("RGB")
else:
    uploaded = st.file_uploader(
        "Upload a hand gesture photo (JPG, PNG, or WebP)",
        type=["jpg", "jpeg", "png", "webp"],
        key="gesture_upload",
    )
    if uploaded is not None:
        pil_image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")

# ---------------------------------------------------------------------------
# Load cached model (auto-handles Keras 2.4 -> Keras 3)
# ---------------------------------------------------------------------------
model, load_mode = load_tm_model(str(model_path))

with st.sidebar:
    with st.expander("Model specs", icon=":material/memory:"):
        st.caption(
            f"- Loader: `{load_mode}`\n"
            f"- Input: `{model.input_shape}` (`[-1, 1]` RGB)\n"
            f"- Output: `{model.output_shape}`\n"
            f"- Params: `{model.count_params():,}`"
        )
    st.caption(
        "Supported classes: "
        + ", ".join(f"{prettify_label(lbl)[1]} {prettify_label(lbl)[0]}" for lbl in raw_labels)
    )

# Validate label count vs model output units
num_outputs = int(model.output_shape[-1])
if len(raw_labels) != num_outputs:
    st.warning(
        f"`labels.txt` has {len(raw_labels)} classes, but the model outputs {num_outputs}. "
        "Please make sure both files come from the same Teachable Machine export.",
        icon=":material/warning:",
    )
    if len(raw_labels) < num_outputs:
        raw_labels = raw_labels + [f"Class {i}" for i in range(len(raw_labels), num_outputs)]

# ---------------------------------------------------------------------------
# Prediction & Results
# ---------------------------------------------------------------------------
if pil_image is None:
    st.info(
        "Capture a gesture with your **Camera** or switch to **Upload file** "
        "to see the predicted gesture and class probabilities.",
        icon=":material/pan_tool:",
    )
else:
    img_224, batch = preprocess_for_tm(pil_image, center_crop=center_crop)

    with st.spinner("Classifying hand gesture..."):
        probs = np.asarray(model.predict(batch, verbose=0)[0], dtype=np.float32)

    top_idx = int(np.argmax(probs))
    top_raw = raw_labels[top_idx]
    top_pretty, top_emoji = prettify_label(top_raw)
    top_conf = float(probs[top_idx])

    col_img, col_pred = st.columns([1, 1.15])

    with col_img:
        with st.container(border=True):
            st.subheader("Input image", icon=":material/image:")
            if show_224:
                st.image(img_224, caption="Exact 224×224 model input", width="stretch")
            else:
                orig_w, orig_h = pil_image.size
                st.image(pil_image, caption=f"Original photo ({orig_w}×{orig_h} px)", width="stretch")

    with col_pred:
        with st.container(border=True):
            st.subheader("Prediction", icon=":material/analytics:")
            st.metric(
                label="Detected gesture",
                value=f"{top_emoji} {top_pretty}",
            )
            st.metric(
                label="Confidence",
                value=f"{top_conf * 100:.1f}%",
            )
            st.markdown(confidence_badge(top_conf, conf_thresh))

            rows = []
            for i, p in enumerate(probs):
                pretty, emoji = prettify_label(raw_labels[i])
                rows.append(
                    {
                        "Index": i,
                        "Gesture": f"{emoji} {pretty}",
                        "Raw label": raw_labels[i],
                        "Probability": float(p),
                    }
                )
            df = pd.DataFrame(rows).sort_values("Probability", ascending=False)

            st.altair_chart(
                make_prob_chart(df, top_label=f"{top_emoji} {top_pretty}"),
                width="stretch",
            )

    exp_table = st.expander(
        "All class probabilities",
        icon=":material/table_chart:",
        on_change="rerun",
    )
    if exp_table.open:
        with exp_table:
            st.dataframe(
                df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Probability": st.column_config.ProgressColumn(
                        "Probability", min_value=0.0, max_value=1.0, format="percent"
                    )
                },
            )
