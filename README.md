# 🧠 Multi-Modal Stress Detection using Wearables  
### Digital Biomarkers from HRV & EDA with Temporal Modeling

> An end-to-end **digital biomarker pipeline** for detecting physiological stress from wearable sensor data, fusing **Heart Rate Variability (HRV)** and **Electrodermal Activity (EDA)** features and modeling temporal stress dynamics using **LSTM networks**.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Domain](https://img.shields.io/badge/Domain-Digital%20Health-informational)
![Signals](https://img.shields.io/badge/Signals-HRV%20%7C%20EDA-purple)
![Model](https://img.shields.io/badge/Model-LSTM-orange)
![Status](https://img.shields.io/badge/Status-In%20Progress-yellow)

---

## 🚀 Motivation

Psychological stress manifests across **multiple physiological systems**, including:

- **Cardiac autonomic regulation** (HRV)
- **Sympathetic nervous system activation** (EDA)

Relying on a single modality often fails to capture the complexity of stress responses.  
This project addresses that gap by building a **multi-modal, temporally-aware stress detection system** using wearable data.

---

## 🧠 Core Idea

Instead of treating stress as a static snapshot, this pipeline:

- Extracts **stress-sensitive features** from HRV and EDA
- **Fuses** multiple physiological modalities
- Models **temporal stress evolution** using an LSTM
- Outputs either **categorical stress levels** or a **continuous stress score**

This reflects how stress develops dynamically in real-world settings.

---

## 🏗 High-Level Architecture

Wearable Sensors
(HRV + EDA)
↓
Signal Preprocessing
↓
Feature Engineering
(Time & Frequency Domain)
↓
Multi-Modal Feature Fusion
↓
Temporal Modeling (LSTM)
↓
Stress Level Prediction



---

## ✨ Key Features

- 🫀 **HRV feature extraction** (time + frequency domain)
- 💧 **EDA feature extraction** (tonic & phasic components)
- 🔗 **Multi-modal sensor fusion**
- ⏱ **Sliding-window temporal modeling**
- 🧠 **LSTM-based sequence learning**
- 📊 **Clinically relevant evaluation metrics**
- ⚙️ **Config-driven, reproducible experiments**

---

## 🛠 Tech Stack

| Component | Technology |
|--------|-----------|
| Language | Python |
| ML Framework | PyTorch |
| Signals | HRV, EDA |
| Fusion | Feature-level fusion |
| Temporal Model | LSTM |
| Evaluation | Accuracy, Macro-F1, AUROC |
| Domain | Digital Health & Wearables |

---

## 📂 Project Structure

Multi-Modal-Stress-Detection-Wearables/
│
├── configs/
│ └── base.yaml
│
├── data/
│ ├── raw/
│ └── processed/
│
├── features/
│ ├── hrv_features.py
│ └── eda_features.py
│
├── fusion/
│ └── feature_fusion.py
│
├── models/
│ └── lstm_model.py
│
├── training/
│ └── train_lstm.py
│
├── utils/
│ ├── preprocessing.py
│ └── metrics.py
│
├── README.md
└── requirements.txt


---

## 🔬 Digital Biomarkers Used

### HRV (Cardiac Autonomic Response)
- Mean RR
- SDNN
- RMSSD
- pNN50
- LF Power
- HF Power
- LF/HF Ratio

### EDA (Sympathetic Nervous Activity)
- Tonic level (SCL)
- Phasic activity (SCR)
- SCR count
- Statistical descriptors

These biomarkers are widely used in **stress and affective computing research**.

---

## ▶️ Usage

### 1️⃣ Configure experiment
Edit:
```bash
configs/base.yaml


python training/train_lstm.py