<!-- Animated Hero Banner -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f766e,50:2563eb,100:7c3aed&height=210&section=header&text=Hand%20Gesture%20Classifier&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Teachable%20Machine%20(MobileNetV2)%20%E2%80%A2%20Deployed%20with%20Streamlit&descAlignY=60&descSize=18" width="100%" alt="Hand Gesture Classifier Banner"/>
</p>

<!-- Animated Typing Subtitle -->
<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=2800&pause=900&color=38BDF8&center=true&vCenter=true&width=760&lines=%F0%9F%91%8D+Thumbs+Up+%E2%80%A2+%F0%9F%91%8E+Thumbs+Down+%E2%80%A2+%F0%9F%96%90%EF%B8%8F+Open+Palm+%E2%80%A2+%E2%9C%8A+Fist+%E2%80%A2+%E2%9C%8C%EF%B8%8F+Peace+Sign;97.0%25+Verified+Accuracy+(97%2F100+Samples)+%F0%9F%9A%80;Live+Camera+%26+File+Upload+Modes;Keras+2.4+%E2%86%92+Keras+3+Auto-Rebuild+Built+In!" alt="Animated Subtitle" />
</p>

<!-- Badges -->
<p align="center">
  <img src="https://img.shields.io/badge/Teachable%20Machine-Image%20Project-2563EB?style=for-the-badge&logo=google&logoColor=white" alt="Teachable Machine"/>
  <img src="https://img.shields.io/badge/Test%20Accuracy-97.0%25-16A34A?style=for-the-badge" alt="97.0% Accuracy"/>
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/TensorFlow-2.x%20%7C%20Keras%203-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
</p>

---

> ### 📌 Project Overview
> **Project:** Hand Gesture Classifier *(Google Teachable Machine → Python / Streamlit)*  
> **Course Context:** Red & White Skill Education — Deep Learning PR 3 (Project B · Image Model)  
> **Author:** Man Trivedi  
> **Live App:** `<https://hand-gesture-classifier-by-mantrivedi.streamlit.app/>`

---

## ✨ Key Features

- **Two input modes:** Switch instantly between **Camera** (`st.camera_input` live webcam capture) and **Upload file** (`JPG`, `JPEG`, `PNG`, `WebP`).
- **Real-time preprocessing:** Automatic **EXIF orientation fix** for mobile photos, optional **square center-crop** (matches Teachable Machine's webcam frame), and `224×224` RGB normalisation to **`[-1, 1]`** via `(pixel / 127.5) - 1.0`.
- **Interactive results UI:** Displays detected gesture + emoji, confidence metric with adjustable threshold badge (`High confidence` / `Uncertain` / `Low confidence`), **Altair horizontal probability bar chart**, and an expandable **full 5-class table** with progress bars.
- **224×224 model input preview:** Optional sidebar toggle to inspect the exact cropped tensor seen by MobileNetV2.
- **Zero-crash Keras 3 loader:** Automatically detects and rebuilds Teachable Machine's **Keras 2.4.0** `.h5` export in **Keras 3 / TensorFlow 2.22+** — no `tf_keras` package or environment flags needed.
- **Fast reruns:** Model is loaded once and cached across interactions via `@st.cache_resource`.

---

## 🖐️ Supported Hand Gestures & Verified Results

Evaluated on a diverse **100-image test set** (`20` webcam-style images per class across varied skin tones, left/right hands, lighting, and indoor backgrounds):

| Index | Raw Label (`Model/labels.txt`) | Display Name | Correct / Tested | Accuracy |
| :---: | :--- | :--- | :---: | :---: |
| `0` | `Thums_up` | 👍 Thumbs Up | `19 / 20` | `95.0%` |
| `1` | `Thumps_down` | 👎 Thumbs Down | `18 / 20` | `90.0%` |
| `2` | `Open Palm` | 🖐️ Open Palm | `20 / 20` | `100.0%` |
| `3` | `Fist` | ✊ Fist | `20 / 20` | `100.0%` |
| `4` | `peace Sign` | ✌️ Peace Sign | `20 / 20` | `100.0%` |
| **All** | **5 Classes** | **Overall** | **`97 / 100`** | **`97.0%`** |

### Visual Accuracy Bars

```text
👍 Thumbs Up   (95.0%)   ███████████████████
👎 Thumbs Down (90.0%)   ██████████████████
🖐️ Open Palm  (100.0%)   ████████████████████
✊ Fist       (100.0%)   ████████████████████
✌️ Peace Sign (100.0%)   ████████████████████
```

---

## 🧠 Model Architecture & How It Works

```mermaid
flowchart LR
    A["Input Photo<br/>Camera or Upload"] --> B["EXIF Fix + RGB<br/>Square Center-Crop"]
    B --> C["Resize 224×224<br/>Scale [-1, 1]"]
    C --> D["MobileNetV2 (α=0.35)<br/>Frozen Feature Extractor"]
    D --> E["GlobalAveragePooling2D<br/>(1280,)"]
    E --> F["Dense(100, ReLU)<br/>→ Dense(5, Softmax)"]
    F --> G["Gesture + Confidence<br/>+ Altair Chart"]
```

| Specification | Detail |
| :--- | :--- |
| **Training Platform** | Google Teachable Machine — Image Project |
| **Transfer Learning Method** | Feature Extraction (frozen ImageNet backbone + custom Dense head) |
| **Backbone** | `MobileNetV2` (`alpha=0.35`, `include_top=False`) |
| **Classification Head** | `GlobalAveragePooling2D` → `Dense(100, relu)` → `Dense(5, softmax)` |
| **Input Shape** | `(None, 224, 224, 3)` float32, RGB, scaled to `[-1, 1]` |
| **Output Shape** | `(None, 5)` probability distribution |
| **Total Parameters** | `538,808` |
| **Original Export Format** | Keras `2.4.0` HDF5 (`Model/keras_model.h5`) |

<details>
<summary><b>🔧 Technical Deep-Dive: Why Built-In Keras 2.4 → Keras 3 Reconstruction Matters</b></summary>

Teachable Machine exports Image models using legacy **Keras 2.4.0** `.h5` format. Loading that file directly with `tf.keras.models.load_model()` on **TensorFlow 2.16+ / Keras 3** fails with two separate errors:
1. `TypeError`: `DepthwiseConv2D` rejects the legacy `groups=1` keyword argument.
2. `ValueError`: `Layer "functional_4" expects 1 named input(s)... but received 2 input tensors` (nested Sequential/Functional deserialization bug).

`app.py` handles both transparently:
1. Tries direct `tf.keras.models.load_model(path, compile=False)` first (works on TF `2.12–2.15`).
2. On Keras 3 (`TF >= 2.16`), reads `model_config` and `model_weights` straight from `Model/keras_model.h5` via `h5py`, auto-detects `alpha` from `block_16_project` filters (`112 → 0.35`), builds a clean `MobileNetV2` + `GlobalAveragePooling2D` + `Dense` head, and transfers all **260 backbone weight tensors** (mapping legacy `depthwise_kernel` → `kernel`) plus both Dense head layers.
</details>

---

## 🗂️ Repository Structure

```text
Hand Gesture/
├── app.py                   # Streamlit app (Camera & Upload modes + Keras 3 loader)
├── requirements.txt         # Dependencies (includes numpy<2.6 fix for TF Cloud)
├── README.md                # Project documentation
└── Model/
    ├── keras_model.h5       # Teachable Machine export (MobileNetV2 α=0.35, 5 classes)
    └── labels.txt           # Class index-to-label mapping
```

> **Note:** Keep the folder name **`Model`** with a capital **`M`** — Linux servers (including Streamlit Community Cloud) are case-sensitive.

---

## ⚙️ Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
cd <YOUR_REPO_NAME>

# 2. Create & activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the Streamlit app
streamlit run app.py
```

---

## ☁️ Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt`, `README.md`, and `Model/` (`keras_model.h5` + `labels.txt`) to a public GitHub repo.
2. Go to **[share.streamlit.io](https://hand-gesture-classifier-by-mantrivedi.streamlit.app/)** → **Create app** → select your repo, branch, and main file **`app.py`**.
3. Click **Deploy!**

> **Why `numpy<2.6` is pinned in `requirements.txt`:** On Streamlit Cloud, unpinned `numpy` installs NumPy `2.6+`, where `np.issubdtype` is a read-only built-in function — causing `import tensorflow` to crash with `AttributeError` inside `tf_export.py`. Pinning `numpy<2.6` prevents this error cleanly.

---

## 🛠️ Tools & Technologies

<p align="left">
  <img src="https://img.shields.io/badge/Google%20Teachable%20Machine-4285F4?style=flat-square&logo=google&logoColor=white" alt="Teachable Machine"/>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
  <img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras"/>
  <img src="https://img.shields.io/badge/h5py-0F172A?style=flat-square" alt="h5py"/>
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Altair-4B8BBE?style=flat-square" alt="Altair"/>
  <img src="https://img.shields.io/badge/Pillow-3776AB?style=flat-square" alt="Pillow"/>
</p>

---

<!-- Animated Footer Wave -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:7c3aed,50:2563eb,100:0f766e&height=110&section=footer" width="100%" alt="Footer Wave"/>
</p>
