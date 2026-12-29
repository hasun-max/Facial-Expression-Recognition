<div align="center">

# 🧠 Facial Expression Recognition
### FER for Mental Health Detection

**Reading emotion from a face — and turning those signals into early, human-in-the-loop mental-health insight.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)](#-roadmap)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](#-license)

[Overview](#-overview) · [Features](#-features) · [How It Works](#-how-it-works) · [Install](#-installation) · [Usage](#-usage) · [Results](#-results) · [Ethics](#%EF%B8%8F-ethical-use--disclaimer) · [Roadmap](#-roadmap)

</div>

---

## 📖 Overview

**Facial Expression Recognition (FER) for Mental Health Detection** is a deep-learning pipeline that detects a human face in an image or video stream, classifies the expressed emotion, and maps the resulting emotional pattern to **interpretable mental-health indicators** such as sustained low mood, anxiety-linked tension, or flat affect.

Most FER projects stop at *"which of seven emotions is this?"*. This one goes one step further and asks a more useful question:

> **What does a person's emotional behaviour over time suggest about how they might be feeling — and when should a human be alerted?**

The system is built as a research/educational prototype. It is a **signal, never a diagnosis** (see [Ethical Use](#%EF%B8%8F-ethical-use--disclaimer)).

---

## ✨ Features

<table>
<tr>
<td width="50%" valign="top">

**🎯 Recognition**
- 7-class emotion detection (Anger · Disgust · Fear · Happiness · Sadness · Surprise · Neutral)
- Real-time inference from webcam
- Single-image and batch-folder prediction
- Automatic face detection & alignment before classification

</td>
<td width="50%" valign="top">

**🧠 Mental-Health Layer**
- Emotion → indicator mapping with configurable thresholds
- Temporal smoothing over a video window (reduces flicker)
- Distress-pattern flags with severity levels
- Clear "this is not a diagnosis" reporting

</td>
</tr>
<tr>
<td width="50%" valign="top">

**⚙️ Engineering**
- Transfer-learned CNN with augmentation
- Class-balanced training for skewed datasets
- Reproducible seeds + checkpointing
- Per-class confusion matrix & classification report

</td>
<td width="50%" valign="top">

**📊 Insight**
- Per-frame confidence scores
- Emotion distribution over a session
- Exportable session summary
- *(Optional)* web UI for live demo

</td>
</tr>
</table>

---

## 🔬 How It Works

```mermaid
flowchart LR
    A[📷 Input<br/>image / video / webcam] --> B[🙂 Face Detection<br/>Haar / MTCNN]
    B --> C[✂️ Preprocess<br/>crop · align · resize<br/>48×48 grayscale · normalize]
    C --> D[🧠 CNN Classifier<br/>Transfer-learned backbone]
    D --> E[📈 Softmax<br/>7 emotion probabilities]
    E --> F[🧵 Temporal Smoothing<br/>rolling window]
    F --> G[🗺️ Aggregation<br/>emotion → indicators]
    G --> H[🔔 Output<br/>label · confidence · flag · summary]
```

**Stage by stage**

| # | Stage | Description |
|---|-------|-------------|
| 1 | **Capture** | Frame is read from webcam, a static image, or a video file. |
| 2 | **Detect** | A face detector locates and crops the largest/most confident face. |
| 3 | **Preprocess** | Crop → grayscale → resize to model input → normalise to `[0, 1]`. |
| 4 | **Classify** | The CNN outputs a probability distribution over the 7 emotion classes. |
| 5 | **Smooth** | Probabilities are averaged over a short rolling window so brief muscle twitches don't masquerade as an emotion. |
| 6 | **Interpret** | Dominant emotions and their persistence are mapped to mental-health indicators using explicit, documented rules. |
| 7 | **Report** | Result is shown live and/or written to a session summary. |

---

## 🗂️ Emotion → Mental-Health Indicators

The mapping layer is **rule-based and fully transparent** — you can read, audit and change every threshold.

| Emotion | Observable signal | Possible indicator | Example threshold |
|---|---|---|---|
| 😢 **Sadness** | Sustained low-mood expression | Depressive-mood indicator | Sadness dominant for > 60% of observed frames |
| 😨 **Fear** | Recurrent fear/startle expression | Anxiety / hypervigilance indicator | Fear + Surprise above 30% for > 2 min |
| 😠 **Anger** | Frequent hostility expression | Irritability / agitation indicator | Anger spikes > 50% in ≥ 3 windows |
| 🤢 **Disgust** | Persistent aversion expression | Withdrawal / avoidance indicator | Disgust dominant across consecutive windows |
| 😐 **Neutral** | Near-absent affect | Flat-affect indicator | Neutral > 85% with low total variance |
| 😄 **Happiness** | Positive expression | Protective / well-being factor | Happiness > 40% sustained |
| 😲 **Surprise** | Short reactive expression | Context-dependent, low weight | Transient only — not scored alone |

> ⚠️ **Indicators are not diagnoses.** They are weak, noisy, single-modality signals that must be interpreted by a qualified professional alongside the person's own account.

---

## 🏗️ Model Architecture

A compact CNN is used for speed plus a transfer-learned backbone variant for accuracy.

```text
Input (1 × 48 × 48 grayscale)
│
├── Conv3×3 (32) ─ BatchNorm ─ ReLU ─ MaxPool2×2 ─ Dropout(0.25)
├── Conv3×3 (64) ─ BatchNorm ─ ReLU ─ MaxPool2×2 ─ Dropout(0.25)
├── Conv3×3 (128) ─ BatchNorm ─ ReLU ─ MaxPool2×2 ─ Dropout(0.25)
├── Conv3×3 (256) ─ BatchNorm ─ ReLU ─ MaxPool2×2
│
├── Flatten
├── Dense(512) ─ ReLU ─ Dropout(0.5)
└── Dense(7, softmax)  →  Anger · Disgust · Fear · Happiness · Sadness · Surprise · Neutral
```

**Training recipe**

| Setting | Value |
|---|---|
| Loss | Categorical cross-entropy *(class-weighted optional)* |
| Optimiser | Adam |
| Learning rate | `1e-3` with `ReduceLROnPlateau` |
| Batch size | 64 |
| Epochs | Up to 50 with early stopping |
| Augmentation | Rotation, horizontal flip, width/height shift, zoom |
| Callbacks | Early stopping · checkpointing · LR scheduler |

*Sampling-independent notes:* seeds are fixed for reproducibility; the best validation checkpoint is kept, not the last epoch.

---

## 📚 Dataset

Trained on a standard FER benchmark. `FER-2013` is the default.

| Property | Details |
|---|---|
| Name | FER-2013 *(recommended)* / RAF-DB / CK+ *(alternatives)* |
| Images | ~35,887 grayscale faces |
| Resolution | 48 × 48 px |
| Classes | 7 |
| Split | 28,709 train · 3,589 validation · 3,589 test |
| Source | [Kaggle — Challenges in Representation Learning (FER-2013)](https://www.kaggle.com/datasets/msambare/fer2013) |

**Expected layout**

```text
data/
├── train/
│   ├── angry/       *.jpg
│   ├── disgust/     *.jpg
│   ├── fear/        *.jpg
│   ├── happy/       *.jpg
│   ├── neutral/     *.jpg
│   ├── sad/         *.jpg
│   └── surprise/    *.jpg
├── test/            (same 7 sub-folders)
└── validation/      (optional — same 7 sub-folders)
```

> The dataset is **not** committed to this repository. Download it and place it at `data/`.

---

## 🚀 Installation

**1. Clone**

```bash
git clone https://github.com/hasun-max/Facial-Expression-Recognition.git
cd Facial-Expression-Recognition
```

**2. Create an environment**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

**3. Install dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

<details>
<summary><b>Minimal dependency set (if there's no requirements.txt yet)</b></summary>

```bash
pip install torch torchvision opencv-python numpy matplotlib scikit-learn
```

| Package | Purpose |
|---|---|
| `torch`, `torchvision` | Model, training, transforms |
| `opencv-python` | Camera capture, face detection, drawing |
| `numpy` | Array math |
| `matplotlib` | Training curves, plots |
| `scikit-learn` | Metrics, confusion matrix |

</details>

<details>
<summary><b>Optional: enable GPU acceleration</b></summary>

Install the CUDA build of PyTorch matching your driver, then verify:

```python
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
```

</details>

---

## 🛠️ Usage

### Train the model

```bash
python train.py --data-dir data/train --epochs 50 --batch-size 64 --lr 1e-3
```

Checkpoints and training curves are written to `outputs/`.

### Evaluate

```bash
python evaluate.py --data-dir data/test --weights outputs/best_model.pt
```

Prints accuracy, per-class precision/recall/F1 and a confusion matrix.

### Predict a single image

```bash
python predict.py --image path/to/face.jpg --weights outputs/best_model.pt
```

```text
Prediction : Happy
Confidence : 0.93
Distribution: happy 0.93 | neutral 0.04 | surprise 0.02 | ...
```

### Real-time webcam demo

```bash
python realtime.py --source 0 --weights outputs/best_model.pt
```

Press `q` to quit. The overlay shows the detected face box, emotion label, confidence and the current indicator flag.

### *(Optional)* Web interface

```bash
streamlit run app.py
```

> 📝 **Filenames above are indicative** — rename the commands to match the scripts in your actual project.

---

## 📊 Results

> 🔧 **Replace the placeholder values below with your own measured results.** Honest numbers (including where the model struggles) make a far stronger README than optimistic ones.

### Overall performance

| Metric | Validation | Test |
|---|---|---|
| Accuracy | `TBD` | `TBD` |
| Macro F1 | `TBD` | `TBD` |
| Weighted F1 | `TBD` | `TBD` |

### Per-class performance *(test set)*

| Emotion | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Angry | `TBD` | `TBD` | `TBD` | `TBD` |
| Disgust | `TBD` | `TBD` | `TBD` | `TBD` |
| Fear | `TBD` | `TBD` | `TBD` | `TBD` |
| Happy | `TBD` | `TBD` | `TBD` | `TBD` |
| Neutral | `TBD` | `TBD` | `TBD` | `TBD` |
| Sad | `TBD` | `TBD` | `TBD` | `TBD` |
| Surprise | `TBD` | `TBD` | `TBD` | `TBD` |

**Known challenges** *(true of virtually every FER-2013 model — keep as-is or adapt)*
- **Disgust** and **Fear** are under-represented and consistently the hardest classes.
- **Neutral ↔ Sad** and **Fear ↔ Surprise** are the most common confusions.
- Labels are single-annotator and noisy; a human ceiling around ~65–75% is expected.

### Training curves

```text
docs/training_accuracy.png
docs/training_loss.png
docs/confusion_matrix.png
```

<details>
<summary><b>📸 Add screenshots here</b></summary>

Drop your images in `docs/` and reference them:

```markdown
![Real-time demo](docs/demo.png)
![Confusion matrix](docs/confusion_matrix.png)
```

</details>

---

## 📁 Project Structure

```text
Facial-Expression-Recognition/
├── data/                  # Dataset (not committed)
├── docs/                  # Screenshots, plots, diagrams
├── models/                # Model definition(s)
├── outputs/               # Checkpoints, logs, curves
├── train.py               # Training entry point
├── evaluate.py            # Evaluation + metrics
├── predict.py             # Single-image inference
├── realtime.py            # Webcam inference
├── app.py                 # Optional web UI
├── requirements.txt       # Python dependencies
├── .gitignore             # Excludes .venv, data, weights, caches
├── .gitattributes
├── LICENSE                # MIT
└── README.md
```

> ⚠️ The current repository does not yet contain these source files — see [Repo Cleanup](#-repo-cleanup) below.

---

## 🧹 Repo Cleanup

A few things worth fixing before sharing this project widely:

- [ ] **Remove** `Facial-Expression-Recognition-FER-for-Mental-Health-Detection--main.rar` — it only contains leftover `.venv/Lib/site-packages/torch/**/__pycache__/*.pyc` files (~4.5 KB), no project source.
- [ ] **Commit the actual source code** (`.py` / `.ipynb` files) as real files, not an archive.
- [ ] **Never commit `.venv/`** — add it to `.gitignore`.
- [x] **`.gitignore`** added — covers `.venv/`, `__pycache__/`, `*.pyc`, `outputs/`, `data/`, `*.pt`, `*.h5`, archives.
- [x] **`requirements.txt`** added — verify with `pip install -r requirements.txt`, then `pip freeze > requirements.lock.txt` if you want exact pins.
- [x] **`LICENSE`** (MIT) added to match the badge above.
- [ ] Add **repo topics**: `deep-learning`, `pytorch`, `facial-expression-recognition`, `fer2013`, `mental-health`, `computer-vision`, `cnn`.
- [ ] Fill in the **Results** table with real numbers and add **screenshots**.

Suggested `.gitignore`:

```gitignore
.venv/
venv/
env/
__pycache__/
*.py[cod]
.ipynb_checkpoints/
data/
outputs/
*.pt
*.pth
*.h5
*.rar
.DS_Store
```

---

## 🗺️ Roadmap

- [x] 7-class emotion classifier
- [x] Real-time webcam inference
- [x] Rule-based mental-health indicator layer
- [ ] Temporal model (LSTM / Transformer over frame sequences)
- [ ] Multi-face tracking with per-person sessions
- [ ] Audio + text modality fusion
- [ ] Attention visualisation (Grad-CAM)
- [ ] Validated clinical questionnaire correlation study
- [ ] Dockerised deployment + REST API

---

## ⚖️ Ethical Use & Disclaimer

> **This project is a research and educational prototype. It is NOT a medical device and NOT a diagnostic tool.**

- **No diagnosis.** A facial expression is not a symptom. Emotion recognition cannot detect depression, anxiety, or any clinical condition.
- **Expressions are cultural and individual.** Display rules vary enormously across cultures, ages, neurotypes and disabilities; a neutral face is not an empty one.
- **High error rates.** FER models are sensitive to lighting, pose, occlusion, eyewear, facial hair and skin tone. Documented performance disparities across demographics exist in published FER research.
- **Consent is mandatory.** Never run this on someone without their explicit, informed, revocable consent. Never use it covertly.
- **No high-stakes use.** Do not deploy for hiring, policing, surveillance, insurance, immigration, or student/employee assessment.
- **Human in the loop.** Any real-world wellbeing use must involve a qualified professional and the person's own self-report as the primary source of truth.
- **Privacy.** Video frames are personal data. Process locally where possible, store nothing by default, and say clearly what is retained.
- **If someone is in crisis,** this software is the wrong tool. Direct them to a local emergency service or crisis line.

---

## 🤝 Contributing

Contributions, issues and feature requests are welcome.

```bash
# 1. Fork and branch
git checkout -b feature/your-idea

# 2. Make changes and test

# 3. Commit and push
git commit -m "feat: add temporal smoothing window config"
git push origin feature/your-idea
```

Then open a Pull Request describing **what changed and why**. Please keep the ethical-use constraints above intact.

---

## 📄 License

Released under the **MIT License** — see the `LICENSE` file for details.
*(Update this section if you choose a different license.)*

---

## 🙏 Acknowledgements

- **[FER-2013](https://www.kaggle.com/datasets/msambare/fer2013)** — Goodfellow et al., *Challenges in Representation Learning* (ICLR 2013)
- **[RAF-DB](http://www.whdeng.cn/RAF/model1.html)** and **[CK+](https://www.pitt.edu/~emotion/ck-spread.htm)** — alternative benchmarks
- **PyTorch** and **OpenCV** communities
- Everyone who has published honestly on FER's limits — the field is better for it

---

<div align="center">

**Built by [hasun-max](https://github.com/hasun-max)**

⭐ If this project helped you, consider giving it a star.

*Reading faces is easy. Understanding people takes care — use this responsibly.*

</div>
