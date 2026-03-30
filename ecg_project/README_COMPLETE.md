# 🏥 ECG-Based Non-Invasive Heart Block Detection

Complete hospital-grade deep learning system for multi-lead ECG analysis, classification, and structured report generation.

## 🎯 System Overview

This project implements a production-ready ECG analysis system that:
1. **Detects** if ECG is Normal or Abnormal (Binary classification)
2. **Classifies** abnormal ECGs into 5 block types (Multi-class: LBBB, RBBB, AV 1st/2nd/3rd degree)
3. **Extracts** clinically relevant features (HR, PR interval, QRS duration, QT interval, rhythm)
4. **Determines** severity level for each block type
5. **Generates** hospital-grade ECG reports

## ✨ Current Implementation Status

### Completed ✓
- [x] WFDB multi-lead ECG data loading (MIT-BIH, PTB, INCART, Chapman-Shaoxing, PTB-XL)
- [x] Advanced preprocessing pipeline (filtering, resampling, normalization, segmentation)
- [x] Binary CNN with **Residual Blocks** (improved gradient flow)
- [x] Multi-class CNN with **BiLSTM + Multi-Head Attention**
- [x] GAN for synthetic minority class augmentation
- [x] **Focal Loss** for handling class imbalance
- [x] Class weight balancing
- [x] Early stopping & learning rate scheduling
- [x] ECG feature extraction module
- [x] Structured report generation
- [x] End-to-end inference pipeline

### In Progress / TODO ○
- [ ] Flask web UI for real-time inference
- [ ] Model interpretability (GradCAM, attention visualization)
- [ ] REST API deployment
- [ ] Docker containerization

## 📁 Project Structure

```
ecg_project/
├── preprocessing/
│   ├── ecg_preprocess.py                    # Basic preprocessing
│   ├── ecg_preprocess_advanced.py           # Hospital-grade pipeline
│   └── run_preprocessing_demo.py            # Demo script
├── models/
│   ├── cnn_binary.py                        # Basic binary CNN
│   ├── cnn_binary_residual.py               # ⭐ Binary with ResBlocks
│   ├── cnn_lstm_multiclass.py               # Basic multi-class
│   ├── cnn_bilstm_attention.py              # ⭐ BiLSTM + Attention
│   └── gan_model.py                         # Generator + Discriminator
├── training/
│   ├── train_binary.py                      # Basic binary training
│   ├── train_binary_advanced.py             # ⭐ Residual + Focal Loss
│   ├── train_multiclass.py                  # Basic multi-class training
│   ├── train_multiclass_advanced.py         # ⭐ BiLSTM + Focal Loss
│   └── train_gan.py                         # GAN training
├── utils/
│   ├── dataset.py                           # CSV data loader
│   ├── wfdb_loader.py                       # WFDB database loader
│   ├── ecg_features.py                      # Feature extraction
│   ├── focal_loss.py                        # Focal loss implementation
│   ├── evaluation.py                        # Metrics & class weights
│   ├── report_generator.py                  # Hospital-grade reports
│   ├── inference.py                         # End-to-end inference
│   └── metrics.py                           # Performance metrics
├── app/                                     # Flask UI (TODO)
├── requirements.txt                         # Dependencies
└── checkpoints/                             # Saved model weights
```

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

**Dependencies:**
- torch (2.6.0)
- numpy, scipy, pandas, scikit-learn
- wfdb (for ECG databases)
- matplotlib, plotly (visualization)
- flask (web UI)

## 📊 Data Loading

### Option 1: Local CSV Files

Organize data in this structure:
```
dataset/
├── normal/
│   ├── signal_1.csv
│   ├── signal_2.csv
│   └── ...
├── heartblock/
│   ├── signal_1.csv
│   └── ...
├── lbbb/
├── rbbb/
├── av_block_1st/
├── av_block_2nd/
└── av_block_3rd/
```

Each CSV should contain ECG signal values (one column, float values).

```python
from utils import create_data_loaders

train_loader, val_loader = create_data_loaders(
    data_dir="../../dataset",
    batch_size=32,
    train_split=0.8,
)
```

### Option 2: WFDB Databases (Multi-lead)

```python
from utils import WFDBECGLoader

loader = WFDBECGLoader("/path/to/mitdb")

# Load MIT-BIH record 100
signal, fs, metadata = loader.load_record("100")

# signal shape: (num_samples, num_leads) for multi-lead
# fs: sampling frequency (usually 250 Hz)
```

**Supported databases:**
- MIT-BIH Arrhythmia (physionet.org)
- PTB Diagnostic ECG Database
- INCART ECG Database
- Chapman-Shaoxing ECG Dataset
- PTB-XL Dataset

## 🔧 Preprocessing Pipeline

### Stages Applied:

1. **Bandpass Filtering** (0.5–40 Hz)
   - Removes baseline wander and high-frequency noise
   
2. **Notch Filtering** (50 Hz powerline)
   - Removes AC interference
   
3. **Resampling**
   - Standardizes all signals to 250 Hz
   
4. **Normalization** (Z-score)
   - Mean-centered, unit variance
   
5. **R-Peak Detection**
   - Pan-Tompkins algorithm
   - Identifies heartbeat locations
   
6. **Heartbeat Extraction**
   - Segment: 200 ms before R-peak, 400 ms after
   - Captures complete heartbeat cycles
   
7. **Length Standardization**
   - Pads or truncates to 512 samples
   
8. **Quality Validation**
   - Detects flatline signals
   - Checks for abnormal amplitudes

```python
from preprocessing import preprocess_ecg_advanced, PreprocessConfig

config = PreprocessConfig(
    sampling_rate=250,
    target_rate=250,
    lowcut_hz=0.5,
    highcut_hz=40.0,
    notch_hz=50.0,
    beat_pre_ms=200,
    beat_post_ms=400,
    fixed_beat_length=512,
)

result = preprocess_ecg_advanced(signal, config)
# Returns:
# - filtered: Bandpass + notch filtered signal
# - normalized: Z-score normalized
# - r_peaks: R-peak locations (sample indices)
# - heartbeats: Extracted heartbeat segments
# - is_quality: True if signal passes quality checks
```

## 🚀 Model Training

### ⭐ Binary Classification (Residual Blocks + Focal Loss)

```bash
cd training
python train_binary_advanced.py \
  --data_dir ../../dataset \
  --epochs 100 \
  --batch_size 32 \
  --lr 1e-3 \
  --focal_loss \
  --num_leads 1
```

**Features:**
- ResidualBlock architecture (improves gradient flow)
- Focal loss (handles class imbalance)
- Early stopping (patience=10)
- LR scheduler (ReduceLROnPlateau)
- Automatic class weight calculation
- Saves best model to `checkpoints/binary_residual_best.pt`

**Architecture:**
```
Input (1, 512)
  → Conv1D + Residual blocks (×2)
  → MaxPool
  → Conv1D + Residual blocks (×2)
  → MaxPool
  → Conv1D + Residual blocks (×2)
  → MaxPool
  → Global Average Pool
  → FC(128) → FC(64) → FC(1)
  → Sigmoid
Output: Binary probability [0, 1]
```

### ⭐ Multi-Class Classification (BiLSTM + Attention + Focal Loss)

```bash
python train_multiclass_advanced.py \
  --data_dir ../../dataset \
  --epochs 100 \
  --batch_size 32 \
  --lr 1e-3 \
  --focal_loss \
  --num_leads 1
```

**Features:**
- CNN feature extraction (2 layers)
- Bidirectional LSTM (2 layers, 64 hidden)
- Multi-head attention (4 heads)
- Focal loss for minority classes
- Early stopping (patience=15)
- Weighted class balancing
- Saves to `checkpoints/multiclass_bilstm_best.pt`

**Classes Predicted:**
- 0: Normal
- 1: LBBB (Left Bundle Branch Block)
- 2: RBBB (Right Bundle Branch Block)
- 3: AV Block 1st degree
- 4: AV Block 2nd degree
- 5: AV Block 3rd degree

**Architecture:**
```
Input (1, 512)
  → Conv1D + BatchNorm + ReLU → MaxPool
  → Conv1D + BatchNorm + ReLU → MaxPool
  → BiLSTM (64 hidden, 2 layers)
  → Multi-Head Attention (4 heads)
  → FC(128) → FC(6)
  → Softmax
Output: 6-class probabilities
```

### 🎨 GAN Training (Synthetic Augmentation)

Generates synthetic ECG signals for **minority classes only** (LBBB, RBBB, AV blocks):

```bash
python train_gan.py \
  --data_dir ../../dataset \
  --epochs 100 \
  --batch_size 32 \
  --noise_dim 100 \
  --num_leads 12
```

**Outputs:**
- `checkpoints/gan_generator.pt`: Generates realistic ECG signals
- `checkpoints/gan_discriminator.pt`: Validates signal realism

**Usage (after training):**
```python
from models import ECGGenerator
import torch

generator = ECGGenerator(noise_dim=100, output_length=512, num_leads=12)
generator.load_state_dict(torch.load("checkpoints/gan_generator.pt"))
generator.eval()

# Generate 100 synthetic ECG signals
noise = torch.randn(100, 100)
synthetic_ecgs = generator(noise)  # shape: (100, 12, 512)
```

## 📈 Model Architectures

### BinaryCNNResidual
Improved binary classifier with residual connections:

```
┌─────────────────────────────────────┐
│ Input: (batch, 1, 512)              │
└────────────┬────────────────────────┘
             │
      Conv1D (kernel=5)
      ├─ BatchNorm → ReLU
      │
      └─ [ResBlock ×2] (skip connection)
             │
         MaxPool(2)
             │
      Conv1D (kernel=5)
      ├─ BatchNorm → ReLU
      │
      └─ [ResBlock ×2]
             │
         MaxPool(2)
             │
      Conv1D (kernel=5)
      ├─ BatchNorm → ReLU
      │
      └─ [ResBlock ×2]
             │
         MaxPool(2)
             │
    Global Avg Pool → (128,)
             │
      FC(128) → ReLU
      ├─ Dropout(0.5)
      │
      FC(64) → ReLU
      │
      FC(1) → Sigmoid
             │
    Output: Binary probability
```

### CNNBiLSTMAttention
Advanced multi-class classifier with attention mechanism:

```
┌──────────────────────────────────┐
│ Input: (batch, 1, 512)           │
└────────────┬─────────────────────┘
             │
      Conv1D + BatchNorm + ReLU
      │
      MaxPool(2)
      │
      Conv1D + BatchNorm + ReLU
      │
      MaxPool(2)
      │
      BiLSTM(64 hidden, 2 layers)
      ├─ Forward LSTM
      ├─ Backward LSTM
      ├─ Concatenate → (128,)
      │
      Multi-Head Attention (4 heads)
      ├─ Query, Key, Value projections
      ├─ Scaled dot-product attention
      ├─ Multi-head concat
      │
      FC(128) → ReLU
      ├─ Dropout(0.5)
      │
      FC(6) (num_classes)
      │
      Softmax
      │
    Output: 6-class probabilities
```

## 🔄 Inference Pipeline

Complete end-to-end workflow:

```
1. Raw Multi-lead ECG Signal
   ↓
2. Advanced Preprocessing
   ├─ Filtering, normalization, segmentation
   ├─ R-peak detection, heartbeat extraction
   └─ Quality validation
   ↓
3. Binary Classifier
   ├─ Is Normal? → Generate NORMAL report → END
   └─ Is Abnormal? → Continue
   ↓
4. Multi-class Classifier
   └─ Predict: LBBB / RBBB / AV_1st / AV_2nd / AV_3rd
   ↓
5. Feature Extraction
   ├─ Heart Rate (BPM)
   ├─ PR Interval (ms)
   ├─ QRS Duration (ms)
   ├─ QT Interval (ms)
   ├─ RR Interval statistics
   └─ Rhythm regularity
   ↓
6. Severity Determination
   └─ Based on block type & ECG features
   ↓
7. Report Generation
   └─ Structured JSON report
```

## 📋 Hospital-Grade Reports

### Normal ECG Report
```json
{
  "ECG_Status": "Normal",
  "Diagnosis": "Normal Sinus Rhythm",
  "Block_Type": "None",
  "Location": "None",
  "Severity": "None",
  "Heart_Rate_BPM": 72.5,
  "Rhythm": "Regular",
  "PR_Interval_ms": 156.0,
  "QRS_Duration_ms": 92.0,
  "QT_Interval_ms": 392.0,
  "Remarks": "No abnormalities detected."
}
```

### Abnormal ECG Report (LBBB Example)
```json
{
  "ECG_Status": "Abnormal",
  "Diagnosis": "Left Bundle Branch Block",
  "Block_Type": "LBBB",
  "Location": "Left Bundle Branch",
  "Severity": "Moderate",
  "Heart_Rate_BPM": 78.3,
  "Rhythm": "Regular",
  "PR_Interval_ms": "Normal",
  "PR_Interval_Category": "Normal (120-200ms)",
  "QRS_Duration_ms": 135.0,
  "QRS_Duration_Category": "Prolonged (>120ms)",
  "QT_Interval_ms": 412.0,
  "QT_Interval_Category": "Normal",
  "Clinical_Remarks": "Left-to-right conduction delay in left bundle branch. Requires clinical correlation."
}
```

## 🎯 Class Distribution & Severity

### Severity Levels

**AV Blocks:**
- 1st degree → **Mild** (prolonged PR, all beats conduct)
- 2nd degree → **Moderate** (periodic non-conduction)
- 3rd degree → **Severe** (complete AV dissociation)

**Bundle Blocks (based on QRS duration):**
- < 110ms → **Mild**
- 110-140ms → **Moderate**
- > 140ms → **Severe**

### Handling Class Imbalance

1. **Focal Loss**: Downweights easy samples, focuses on hard examples
2. **Class Weights**: Automatic weight calculation based on class frequency
3. **GAN Augmentation**: Synthetic minority class samples

## 📊 Training Configuration

### Loss Functions

```python
# Binary Classification
loss = FocalLoss(alpha=0.25, gamma=2.0)  # Focal loss
# OR
loss = BCELoss()  # Standard BCE

# Multi-class Classification
loss = FocalLossMulticlass(alpha=0.25, gamma=2.0)
# OR
loss = CrossEntropyLoss(weight=class_weights)
```

### Optimizers & Schedulers

```python
optimizer = Adam(lr=1e-3, betas=(0.9, 0.999))
scheduler = ReduceLROnPlateau(
    factor=0.5,
    patience=5,
    verbose=True
)
```

### Early Stopping

```python
# Binary: patience=10 epochs
# Multi: patience=15 epochs
# Stops if validation loss doesn't improve
```

## 🎯 Key Performance Metrics

Monitor during training:
- **Accuracy**: Overall correctness
- **Precision**: TP / (TP + FP) - false alarm rate
- **Recall**: TP / (TP + FN) - miss rate
- **F1-Score**: Harmonic mean of precision & recall
- **ROC-AUC**: Area under ROC curve

**Medical Priority**: HIGH RECALL (minimize missed diagnoses)

## 🔧 Advanced Features

### 1. Multi-Head Attention
- 4 parallel attention heads
- Each focuses on different temporal patterns
- Helps model learn diverse ECG morphologies

### 2. Residual Blocks
- Skip connections prevent gradient vanishing
- Improved training of deep networks
- Better feature propagation

### 3. Bidirectional LSTM
- Processes sequence both forward & backward
- Captures full context for each timestep
- Better temporal dependency learning

### 4. Focal Loss
- Addresses class imbalance
- Focuses on hard negative samples
- Better performance on rare classes

### 5. GAN Augmentation
- Generates realistic minority class samples
- Improves class balance
- Reduces overfitting on rare classes

## 📚 Dataset Resources

### Free Public Datasets:
1. **MIT-BIH Arrhythmia Database**
   - 48 records, 12-lead ECG
   - URL: physionet.org/physiobank/database/mitdb/

2. **PTB Diagnostic ECG Database**
   - 290 records, 15-lead ECG
   - URL: physionet.org/physiobank/database/ptbdb/

3. **Chapman-Shaoxing ECG Dataset**
   - 10,000 12-lead ECGs
   - URL: physionet.org

4. **PTB-XL Dataset**
   - 21,837 clinical 12-lead ECGs
   - URL: physionet.org/content/ptb-xl/

## 🚀 Quick Start Example

```python
import torch
from models import BinaryCNNResidual, CNNBiLSTMAttention
from preprocessing import preprocess_ecg_advanced
from utils import ECGReportGenerator
import numpy as np

# Load pretrained models
binary_model = BinaryCNNResidual(input_channels=1)
binary_model.load_state_dict(torch.load("checkpoints/binary_residual_best.pt"))
binary_model.eval()

multiclass_model = CNNBiLSTMAttention(input_channels=1, num_classes=6)
multiclass_model.load_state_dict(torch.load("checkpoints/multiclass_bilstm_best.pt"))
multiclass_model.eval()

# Preprocess ECG signal
raw_signal = np.load("ecg_signal.npy")  # shape: (5000,)
preprocess_result = preprocess_ecg_advanced(raw_signal, sampling_rate=250)
normalized_signal = preprocess_result['normalized']

# Normalize to input length
if len(normalized_signal) < 512:
    normalized_signal = np.pad(normalized_signal, (0, 512-len(normalized_signal)))
else:
    normalized_signal = normalized_signal[:512]

# Add batch & channel dimensions
signal_tensor = torch.from_numpy(normalized_signal.astype(np.float32)).unsqueeze(0).unsqueeze(0)

# Binary classification
with torch.no_grad():
    binary_prob = binary_model(signal_tensor).item()

if binary_prob < 0.5:
    # Normal
    report = ECGReportGenerator.generate_normal_report({
        'heart_rate_bpm': 72,
        'rhythm_regularity': 0.95,
        'rr_intervals_ms': {'mean': 833, 'std': 15}
    })
else:
    # Abnormal - get multi-class prediction
    multiclass_probs = multiclass_model(signal_tensor).detach().numpy()[0]
    pred_class = np.argmax(multiclass_probs)
    
    class_names = ['Normal', 'LBBB', 'RBBB', 'AV_1st', 'AV_2nd', 'AV_3rd']
    block_type = class_names[pred_class]
    
    report = ECGReportGenerator.generate_abnormal_report(
        block_type=block_type.lower(),
        features={'heart_rate_bpm': 78, 'qrs_duration_ms': 135}
    )

print(report)
```

## 📞 Support & References

For questions or issues:
1. Check existing GitHub issues
2. Review the detailed documentation in each module
3. Consult ECG analysis literature for clinical context

## 📄 License

This project is open-source under the MIT License.

## 🙏 Acknowledgments

- PhysioNet for ECG datasets
- PyTorch team for deep learning framework
- Clinical ECG analysis community for best practices
