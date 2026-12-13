# FFT and AI Integrated ECG Signal Analysis for Arrhythmia Detection

An end-to-end, production-ready **Django Web Application** integrated with an **FFT + BiLSTM + SHAP Machine Learning Engine** and **MongoDB Database** for automated cardiac arrhythmia detection from ECG signals using the **MIT-BIH Arrhythmia Database**.

---

## 📌 1. Project Overview

Cardiac arrhythmias are abnormal heart rhythms that require rapid and accurate detection. This web application combines:
- **Django Backend & Service Layer**: Manages file uploads, security validation, MongoDB database transactions, and ML inference workflows.
- **Time-Domain Sequential Branch (BiLSTM)**: Bidirectional Long Short-Term Memory deep neural network processing raw preprocessed ECG waveforms.
- **Frequency-Domain Spectral Branch (FFT)**: Fast Fourier Transform extracting spectral magnitude features.
- **Feature Fusion**: Temporal and frequency representations are concatenated inside a Keras Functional model.
- **SHAP Explainable AI (XAI)**: Provides interpretable attribution overlays explaining which ECG timesteps and frequency bins drove the prediction.
- **MongoDB Storage**: Stores complete analysis documents, confidence scores, probability distributions, beat-by-beat breakdowns, and figure paths.

---

## 🏗️ 2. Full-Stack System Architecture

```
                    ┌─────────────────────────────────────────┐
                    │              USER (Browser)             │
                    └────────────────────┬────────────────────┘
                                         │
                                         ▼
                    ┌─────────────────────────────────────────┐
                    │        Django Web Interface (UI)        │
                    │   (Dashboard, Upload, Result, History)  │
                    └────────────────────┬────────────────────┘
                                         │
                                         ▼
                    ┌─────────────────────────────────────────┐
                    │     Django Backend & Service Layer      │
                    │     (ecg/views.py & ecg/services.py)    │
                    └──────────┬───────────────────┬──────────┘
                               │                   │
                               ▼                   ▼
    ┌──────────────────────────────────┐        ┌──────────────────────────────────┐
    │         MongoDB Database         │        │          ML Engine (ml/)         │
    │   Stores Analysis Documents      │        │ Preprocessing, FFT, BiLSTM, SHAP │
    └──────────────────────────────────┘        └──────────────────────────────────┘
```

---

## 🔒 3. Anti-Data-Leakage Guarantees

To maintain strict academic credibility and generalization:
1. **Patient-Independent Record-Wise Splitting**: Heartbeats from the same MIT-BIH record belong strictly to one split (`TRAIN_RECORDS`, `VALIDATION_RECORDS`, or `TEST_RECORDS`). No heartbeats from training patients ever appear in test/validation splits.
2. **Train-Only Scaler Fitting**: `StandardScaler` instances for time-domain sequences and FFT features are fitted **exclusively on the training split**. Validation and test data are transformed using saved scaler parameters.
3. **Train-Only Class Weighting**: Class imbalance weights are computed solely from training split frequencies.
4. **Offline ML Execution**: Model training is completely separate from Django runtime and will never execute on server startup or page requests.

---

## 📂 4. Project Directory Structure

```
ecg_arrhythmia_project/
├── manage.py                  # Django administrative utility
├── .env.example               # Environment variable templates
├── .gitignore                 # Git exclusion rules
├── requirements.txt           # Python dependency requirements
├── README.md                  # Detailed documentation
├── config/                    # Django project configuration
│   ├── __init__.py
│   ├── settings.py            # Main Django settings (MongoDB, Media, Static)
│   ├── urls.py                # Main URL router
│   ├── asgi.py
│   └── wsgi.py
├── ecg/                       # Core Django web application
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── forms.py               # Upload validation & file security
│   ├── models.py              # Django SQL metadata model
│   ├── services.py            # MongoDB transaction & ML service layer
│   ├── urls.py                # App routing (Home, Upload, Result, History)
│   ├── utils.py               # Waveform, FFT, & SHAP Matplotlib visualizer
│   └── views.py               # View controllers
├── ml/                        # Standalone Machine Learning Engine
│   ├── __init__.py
│   ├── config.py              # ML Hyperparameters, Paths & Record Splits
│   ├── dataset.py             # WFDB Dataset parser & patient-independent record splitter
│   ├── preprocessing.py       # Zero-phase SOS bandpass filter, notch, normalization
│   ├── segmentation.py        # R-peak heartbeat extraction (270 samples)
│   ├── fft_features.py        # Real FFT magnitude spectrum extraction (64 components)
│   ├── model.py               # Dual-input Keras Functional API BiLSTM + FFT Model
│   ├── train.py               # Model training script with callbacks & class weights
│   ├── evaluate.py            # Independent test set evaluation & overfitting check
│   ├── predict.py             # Inference predictor for single & multi-beat ECGs
│   └── explain.py             # Dual-input SHAP Explainable AI attribution engine
├── templates/                 # Glassmorphic responsive HTML5 templates
│   ├── base.html
│   ├── home.html
│   ├── upload.html
│   ├── result.html
│   ├── history.html
│   └── error.html
├── static/                    # Frontend styling & interactive JavaScript
│   ├── css/
│   │   └── style.css          # Glassmorphic modern dark theme
│   └── js/
│       └── script.js          # File drag-and-drop & dynamic chart interactions
├── media/                     # Dynamic uploaded ECG files & generated SHAP/Waveform plots
│   └── ecg_uploads/
├── data/mit_bih/              # MIT-BIH records location
├── models/                    # bilstm_fft_best.keras
├── artifacts/                 # Saved scalers and label maps
└── results/                   # Evaluation metrics, plots, and SHAP figures
```

---

## 🛠️ 5. Installation & Setup

### Step 1: Environment Setup
Create and activate a virtual environment:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / MacOS
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Edit `.env` if you need custom MongoDB URIs or dataset paths:
```ini
SECRET_KEY=your-custom-django-secret-key
DEBUG=True
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DATABASE=ecg_arrhythmia_db
DATASET_PATH=data/mit_bih
```

### Step 4: Place MIT-BIH Dataset
Place your locally downloaded MIT-BIH dataset files (`.dat`, `.hea`, `.atr`) into:
`data/mit_bih/`

---

## 🏷️ 6. AAMI 5-Class Arrhythmia Mapping

The system maps MIT-BIH WFDB annotation symbols into the standard **AAMI 5-Class** categories:

| AAMI Class | Category Name | Included MIT-BIH Symbols |
| :--- | :--- | :--- |
| **N** | Normal / Bundle Branch Block | `N`, `L`, `R`, `e`, `j` |
| **S** | Supraventricular Ectopic Beat | `A`, `a`, `J`, `S` |
| **V** | Ventricular Ectopic Beat | `V`, `E` |
| **F** | Fusion Beat | `F` |
| **Q** | Unknown / Paced Beat | `/`, `f`, `Q` |

---

## 🚀 7. Step-by-Step Execution Guide

### A. Offline ML Pipeline Execution (Run Before Web Server)

1. **Train Model**:
   ```bash
   python -m ml.train
   ```
   *Trains the dual-input BiLSTM + FFT model with train-only scaling and saves `models/bilstm_fft_best.keras`.*

2. **Evaluate on Independent Test Records**:
   ```bash
   python -m ml.evaluate
   ```
   *Generates classification report, confusion matrix, per-class F1 curves, and checks for overfitting.*

3. **Generate SHAP Explainable AI Figures**:
   ```bash
   python -m ml.explain
   ```
   *Generates SHAP attribution figures saved to `results/shap/`.*

---

### B. Running the Django Web Application

1. **Apply Django Database Migrations**:
   ```bash
   python manage.py migrate
   ```

2. **Start Django Development Server**:
   ```bash
   python manage.py runserver
   ```

3. **Access the Web Interface**:
   Open your browser and navigate to:
   `http://127.0.0.1:8000/`

---

## 🌐 8. Web Application Features

- **Dashboard (`/`)**: Displays summary metrics (total analyses, normal vs abnormal counts) and recent uploads.
- **ECG Upload (`/upload/`)**: Drag-and-drop file uploader supporting `.csv`, `.txt`, and `.dat` formats with size and extension security checks.
- **Analysis Report (`/result/<analysis_id>/`)**:
  - Predicted Arrhythmia Class Badge & Confidence Score Gauge
  - Multi-Class Probability Distribution Progress Bars
  - Filtered Signal Waveform Plot
  - Real FFT Magnitude Spectrum Bar Chart
  - SHAP Explainable AI Attribution Overlay Plot
  - Beat-by-Beat Segmentation Breakdown Table
- **History Log (`/history/`)**: Historical overview of past ECG analyses retrieved from MongoDB.

---

## ⚠️ 9. Academic & Medical Disclaimer

This software system is developed exclusively for **academic, educational, and scientific research purposes**.
- It is **NOT** a clinically certified diagnostic device.
- It must **NOT** be used as a substitute for professional medical diagnosis, treatment, or clinical judgment.
- Model performance metrics must be obtained empirically by training on the local MIT-BIH dataset.
