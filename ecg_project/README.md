# ECG-Based Non-Invasive Heart Block Detection

Modular deep learning pipeline for ECG analysis.

## Current Status
✓ Step 1: ECG preprocessing
✓ Step 2: Binary classification (Heart Block vs Normal)
✓ Step 3: Multi-class classification (Normal, LBBB, RBBB, AV blocks)
○ Step 4: GAN-based augmentation
○ Step 5: Minimal Flask UI

## Project Structure
```
ecg_project/
├── preprocessing/       # ECG signal processing
├── models/              # Deep learning models
├── training/            # Training scripts
├── utils/               # Dataset loader, metrics
├── app/                 # Flask UI (TODO)
├── data/                # (Empty, add your datasets)
└── checkpoints/         # Saved models
```

## Setup
```bash
pip install -r requirements.txt
```

## Dataset Structure
Create a `dataset` folder with class folders:
```
dataset/
├── normal/
│   ├── sample1.csv
│   ├── sample2.csv
│   └── ...
├── heartblock/
│   ├── sample1.csv
│   └── ...
├── lbbb/
├── rbbb/
├── av_block_1st/
├── av_block_2nd/
└── av_block_3rd/
```

Each CSV should have ECG signal in the first column.

## Training

### Binary Classification
```bash
cd training
python train_binary.py --data_dir ../../dataset --epochs 50 --batch_size 32 --lr 1e-3
```

### Multi-Class Classification
```bash
cd training
python train_multiclass.py --data_dir ../../dataset --epochs 50 --batch_size 32 --lr 1e-3
```

## Models

### BinaryCNN
- Input: 1D ECG signal (500 samples)
- Output: Binary probability (0=Normal, 1=Heart Block)
- Layers: 3x Conv1D + 3x MaxPool1D + 2x FC

### CNNLSTM1st/2nd/3rd degree AV Block)
- Classes: 6 (Normal, LBBB, RBBB, AV 1st, AV 2nd, AV 3rd
- Input: 1D ECG signal (500 samples)
- Output: Multi-class probabilities (Normal, LBBB, RBBB, AV Block)
- Layers: 2x Conv1D + 2x MaxPool1D + 2-layer LSTM + 2x FC

## Preprocessing
Use `preprocess_ecg(signal)` from `preprocessing.__init__`.

Returns dict:
- `raw`: Original signal
- `filtered`: Bandpass filtered (0.5-40 Hz)
- `normalized`: Z-score normalized
- `segments`: Fixed 500-sample windows
- `qrs_peaks`: Detected QRS complex peaks
