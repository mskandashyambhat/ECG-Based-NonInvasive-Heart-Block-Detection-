# ECG-Based Non-Invasive Heart Block Detection

Hospital-grade deep learning pipeline for comprehensive ECG analysis, classification, and structured reporting.

## Current Status
✓ Advanced preprocessing (notch, resample, heartbeat extraction, quality checks)
✓ WFDB data loaders (MIT-BIH, PTB, INCART, Chapman-Shaoxing, PTB-XL)
✓ Binary CNN model with batch normalization
✓ Multi-class CNN-LSTM model (6 classes: Normal, LBBB, RBBB, AV 1st/2nd/3rd)
✓ ECG feature extraction (HR, PR, QRS, QT, RR, rhythm regularity)
✓ Severity detection & classification
✓ Structured hospital-grade report generation
✓ End-to-end inference pipeline
○ GAN-based synthetic augmentation
○ Minimal Flask UI

## Project Structure
```
ecg_project/
├── preprocessing/
│   ├── ecg_preprocess.py              # Basic preprocessing
│   ├── ecg_preprocess_advanced.py     # Hospital-grade pipeline
│   └── run_preprocessing_demo.py
├── models/
│   ├── cnn_binary.py                  # Binary classifier + BatchNorm
│   └── cnn_lstm_multiclass.py         # 6-class classifier
├── training/
│   ├── train_binary.py                # With early stopping & scheduler
│   └── train_multiclass.py
├── utils/
│   ├── dataset.py                     # CSV data loader
│   ├── wfdb_loader.py                 # WFDB ECG databases
│   ├── ecg_features.py                # Feature extraction
│   ├── evaluation.py                  # Advanced metrics
│   ├── report_generator.py            # Hospital reports
│   └── inference.py                   # End-to-end inference
├── app/                               # Flask UI (TODO)
└── checkpoints/                       # Saved models
```

## Setup
```bash
pip install -r requirements.txt
```

## Data Loading

### Option 1: CSV Files
```
dataset/
├── normal/
├── heartblock/
├── lbbb/
├── rbbb/
├── av_block_1st/
├── av_block_2nd/
└── av_block_3rd/
```

Each CSV: ECG signal in first column.

### Option 2: WFDB Databases
```python
from utils.wfdb_loader import WFDBECGLoader

loader = WFDBECGLoader("/path/to/mitdb")
signal, fs, metadata = loader.load_record("100")  # MIT-BIH record 100
```

## Advanced Preprocessing

Stages:
1. Bandpass filter (0.5-40 Hz)
2. Notch filter (50 Hz powerline)
3. Resampling (→250 Hz)
4. Z-score normalization
5. R-peak detection (Pan-Tompkins)
6. Heartbeat extraction (±200/400ms)
7. Fixed-length standardization (512 samples)
8. Quality validation

```python
from preprocessing.ecg_preprocess_advanced import preprocess_ecg

result = preprocess_ecg(signal, sampling_rate=250)
# Returns: raw, filtered, normalized, r_peaks, heartbeats, is_quality
```

## Training

### Binary Classification
```bash
cd training
python train_binary.py --data_dir ../../dataset --epochs 50
```

Features:
- Early stopping (patience=5)
- LR scheduler (ReduceLROnPlateau)
- Batch normalization + Dropout(0.5)
- Focus on Recall (medical safety)

### Multi-Class Classification
```bash
cd training
python train_multiclass.py --data_dir ../../dataset --epochs 50
```

Classes (6):
- 0: Normal
- 1: LBBB
- 2: RBBB
- 3: AV Block 1st (Mild)
- 4: AV Block 2nd (Moderate)
- 5: AV Block 3rd (Severe)

## Feature Extraction

```python
from utils.ecg_features import ECGFeatureExtractor

extractor = ECGFeatureExtractor(sampling_rate=250)
features = extractor.extract_all_features(signal, r_peaks)
```

Extracted:
- Heart Rate (BPM)
- RR Intervals (mean, std, min, max)
- QRS Duration (ms)
- PR Interval (ms)
- QT Interval (ms)
- Rhythm Regularity (0-1)

## Hospital-Grade Reports

```python
from utils.inference import ECGInferencePipeline

pipeline = ECGInferencePipeline(
    binary_model_path="checkpoints/binary_best_model.pt",
    multiclass_model_path="checkpoints/multiclass_best_model.pt",
)

result = pipeline.run_inference(signal, sampling_rate=250)
report = result["report"]
```

### Normal Report
```json
{
  "ECG_Status": "Normal",
  "Diagnosis": "Normal Sinus Rhythm",
  "Heart_Rate_BPM": 72,
  "PR_Interval_Status": "Normal",
  "QRS_Status": "Normal",
  "Rhythm": "Regular",
  "Clinical_Remark": "No abnormalities detected."
}
```

### Abnormal Report
```json
{
  "ECG_Status": "Abnormal",
  "Diagnosis": "Right Bundle Branch Block",
  "Block_Type": "RBBB",
  "Location": "Right Bundle Branch",
  "Severity": "Moderate",
  "Confidence": 92.45,
  "Heart_Rate_BPM": 78,
  "QRS_Duration_ms": 125,
  "QRS_Status": "Prolonged",
  "Clinical_Remark": "Right-to-left conduction delay..."
}
```

## Evaluation Metrics
- Accuracy
- Precision (clinical specificity)
- Recall (clinical sensitivity) ← emphasized
- F1-Score
- ROC-AUC
- Confusion Matrix
- Per-class metrics

## Models

### BinaryCNN
- Conv1D(32) + BatchNorm + ReLU + MaxPool
- Conv1D(64) + BatchNorm + ReLU + MaxPool
- Conv1D(128) + BatchNorm + ReLU + MaxPool
- Global Average Pool → FC(64) + Dropout → FC(1) + Sigmoid

### CNNLSTM
- Conv1D(32) + BatchNorm → Conv1D(64) + BatchNorm
- 2-layer LSTM(64)
- FC(128) + ReLU + Dropout → FC(6) + Softmax

## Severity Detection

**AV Blocks:**
- 1st degree → Mild
- 2nd degree → Moderate
- 3rd degree → Severe

**Bundle Blocks (by QRS):**
- <110ms → Mild
- 110-140ms → Moderate
- >140ms → Severe

## Next Steps
1. Implement GAN augmentation
2. Deploy Flask UI
3. Add clinical explainability (GradCAM)
4. Optimize for edge devices
