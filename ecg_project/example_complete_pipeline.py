"""
Complete Example: ECG Analysis Pipeline
Demonstrates: Data loading → Preprocessing → Inference → Hospital Report
"""

import numpy as np
from pathlib import Path

# ============================================================================
# STEP 1: Data Loading (CSV or WFDB)
# ============================================================================

# Option 1: Load from CSV files
from utils import ECGDataset, create_data_loaders

train_loader, val_loader = create_data_loaders(
    data_dir="../../dataset",
    batch_size=32,
    train_split=0.8,
    label_mapping={
        "normal": 0,
        "heartblock": 1,
        "lbbb": 2,
        "rbbb": 3,
        "av_block_1st": 4,
        "av_block_2nd": 5,
        "av_block_3rd": 6,
    },
)

# Option 2: Load from WFDB database
from utils import WFDBECGLoader
loader = WFDBECGLoader("/path/to/mitdb")
signal, fs, metadata = loader.load_record("100")  # shape: (650000,)

# ============================================================================
# STEP 2: Advanced Preprocessing
# ============================================================================

from preprocessing import preprocess_ecg_advanced, AdvancedPreprocessConfig

config = AdvancedPreprocessConfig(
    sampling_rate=fs,  # Original sampling rate
    target_rate=250,   # Resample to 250 Hz
    lowcut_hz=0.5,
    highcut_hz=40.0,
    notch_hz=50.0,
    r_peak_min_distance_sec=0.4,
    beat_pre_ms=200,
    beat_post_ms=400,
    fixed_beat_length=512,
)

result = preprocess_ecg_advanced(signal, sampling_rate=fs, config=config)

print(f"Raw signal shape: {result['raw'].shape}")
print(f"R peaks found: {len(result['r_peaks'])}")
print(f"Heartbeats shape: {result['heartbeats'].shape}")
print(f"Signal quality: {result['is_quality']}")

# ============================================================================
# STEP 3: Feature Extraction
# ============================================================================

from utils import ECGFeatureExtractor

extractor = ECGFeatureExtractor(sampling_rate=250)
features = extractor.extract_all_features(result["normalized"], result["r_peaks"])

print(f"\nExtracted Features:")
print(f"  Heart Rate: {features['heart_rate_bpm']:.1f} BPM")
print(f"  QRS Duration: {features['qrs_duration_ms']:.1f} ms")
print(f"  PR Interval: {features['pr_interval_ms']:.1f} ms")
print(f"  QT Interval: {features['qt_interval_ms']:.1f} ms")
print(f"  Rhythm Regularity: {features['rhythm_regularity']:.2%}")

# ============================================================================
# STEP 4: End-to-End Inference with Report Generation
# ============================================================================

from utils import ECGInferencePipeline

pipeline = ECGInferencePipeline(
    binary_model_path="checkpoints/binary_best_model.pt",
    multiclass_model_path="checkpoints/multiclass_best_model.pt",
    device="cuda",  # or "cpu"
)

# Run inference
inference_result = pipeline.run_inference(
    signal=result["normalized"],
    sampling_rate=250,
)

if inference_result["status"] == "success":
    report = inference_result["report"]
    
    print(f"\n{'='*60}")
    print(f"ECG ANALYSIS REPORT")
    print(f"{'='*60}")
    print(f"ECG Status: {report['ECG_Status']}")
    print(f"Diagnosis: {report['Diagnosis']}")
    
    if report['ECG_Status'] == 'Abnormal':
        print(f"Block Type: {report['Block_Type']}")
        print(f"Location: {report['Location']}")
        print(f"Severity: {report['Severity']}")
        print(f"Confidence: {report['Confidence']}%")
    
    print(f"Heart Rate: {report['Heart_Rate_BPM']} BPM")
    print(f"QRS Duration: {report['QRS_Duration_ms']:.1f} ms ({report['QRS_Status']})")
    print(f"PR Interval: {report['PR_Interval_ms']:.1f} ms ({report['PR_Interval_Status']})")
    print(f"QT Interval: {report['QT_Interval_ms']:.1f} ms ({report['QT_Interval_Status']})")
    print(f"Rhythm: {report['Rhythm']}")
    print(f"Clinical Remark: {report['Clinical_Remark']}")
    print(f"{'='*60}\n")
    
    # Access additional outputs
    preprocessed = inference_result["preprocessed_signal"]  # Normalized signal
    r_peaks = inference_result["r_peaks"]  # R-peak indices

else:
    print(f"Error: {inference_result['message']}")

# ============================================================================
# STEP 5: Batch Inference on Multiple Signals
# ============================================================================

print("Running batch inference on validation set...")

import torch
from tqdm import tqdm

pipeline_batch = ECGInferencePipeline(
    binary_model_path="checkpoints/binary_best_model.pt",
    multiclass_model_path="checkpoints/multiclass_best_model.pt",
    device="cuda",
)

reports = []

for signals, labels in tqdm(val_loader):
    signals = signals.to("cuda")
    
    # Process as batch
    for i in range(signals.shape[0]):
        signal_single = signals[i].cpu().numpy().squeeze()
        result = pipeline_batch.run_inference(signal_single, sampling_rate=250)
        
        if result["status"] == "success":
            reports.append(result["report"])

print(f"Generated {len(reports)} reports")

# ============================================================================
# STEP 6: Analyze Results
# ============================================================================

print("\nReport Summary:")
normal_count = sum(1 for r in reports if r["ECG_Status"] == "Normal")
abnormal_count = len(reports) - normal_count

print(f"  Normal: {normal_count} ({100*normal_count/len(reports):.1f}%)")
print(f"  Abnormal: {abnormal_count} ({100*abnormal_count/len(reports):.1f}%)")

# Count by block type
block_types = {}
for report in reports:
    if report["ECG_Status"] == "Abnormal":
        block_type = report.get("Block_Type", "Unknown")
        block_types[block_type] = block_types.get(block_type, 0) + 1

if block_types:
    print(f"\n  Block Distribution:")
    for block_type, count in sorted(block_types.items()):
        print(f"    {block_type}: {count}")

# ============================================================================
# STEP 7: Save Report to JSON
# ============================================================================

import json

with open("ecg_report_sample.json", "w") as f:
    json.dump(reports[0], f, indent=2)

print(f"\nSample report saved to ecg_report_sample.json")
