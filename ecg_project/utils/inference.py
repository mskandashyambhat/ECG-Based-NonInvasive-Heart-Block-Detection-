import torch
import numpy as np
from typing import Dict, Tuple, Optional

from models.cnn_binary import BinaryCNN
from models.cnn_lstm_multiclass import CNNLSTM
from preprocessing.ecg_preprocess_advanced import preprocess_ecg, PreprocessConfig
from utils.ecg_features import ECGFeatureExtractor
from utils.report_generator import ECGReportGenerator


class ECGInferencePipeline:
    def __init__(
        self,
        binary_model_path: str,
        multiclass_model_path: str,
        device: str = "cpu",
    ):
        self.device = torch.device(device)
        self.binary_model = BinaryCNN(input_channels=1).to(self.device)
        self.multiclass_model = CNNLSTM(input_channels=1, num_classes=6).to(
            self.device
        )

        self.binary_model.load_state_dict(torch.load(binary_model_path, map_location=self.device))
        self.multiclass_model.load_state_dict(
            torch.load(multiclass_model_path, map_location=self.device)
        )

        self.binary_model.eval()
        self.multiclass_model.eval()

        self.feature_extractor = ECGFeatureExtractor(sampling_rate=250)
        self.class_mapping = {
            0: "normal",
            1: "lbbb",
            2: "rbbb",
            3: "av_block_1st",
            4: "av_block_2nd",
            5: "av_block_3rd",
        }

    def preprocess_signal(
        self, signal: np.ndarray, sampling_rate: int
    ) -> Tuple[np.ndarray, np.ndarray, bool]:
        config = PreprocessConfig(sampling_rate=sampling_rate)
        result = preprocess_ecg(signal, sampling_rate=sampling_rate, config=config)

        if not result["is_quality"]:
            print("Warning: Low signal quality detected.")

        normalized = result["normalized"]
        r_peaks = result["r_peaks"]

        if len(normalized) < 512:
            pad_size = 512 - len(normalized)
            normalized = np.pad(normalized, (0, pad_size), mode="constant")
        else:
            normalized = normalized[:512]

        return normalized.astype(np.float32), r_peaks, result["is_quality"]

    def run_binary_classification(self, signal: np.ndarray) -> Tuple[str, float]:
        signal_tensor = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0).to(
            self.device
        )

        with torch.no_grad():
            output = self.binary_model(signal_tensor)
            prob = output.item()

        if prob >= 0.5:
            return "abnormal", prob
        else:
            return "normal", 1.0 - prob

    def run_multiclass_classification(self, signal: np.ndarray) -> Tuple[str, float]:
        signal_tensor = torch.from_numpy(signal).unsqueeze(0).unsqueeze(0).to(
            self.device
        )

        with torch.no_grad():
            output = self.multiclass_model(signal_tensor)
            probs = output.cpu().numpy()[0]

        pred_class = np.argmax(probs)
        confidence = probs[pred_class]
        block_type = self.class_mapping[pred_class]

        return block_type, confidence

    def run_inference(
        self,
        signal: np.ndarray,
        sampling_rate: int = 250,
    ) -> Dict:
        try:
            normalized_signal, r_peaks, is_quality = self.preprocess_signal(
                signal, sampling_rate
            )

            binary_status, binary_conf = self.run_binary_classification(
                normalized_signal
            )

            if binary_status == "normal":
                features = self.feature_extractor.extract_all_features(
                    normalized_signal, r_peaks
                )
                report = ECGReportGenerator.generate_structured_report(
                    ecg_status="normal",
                    features=features,
                )
            else:
                block_type, multiclass_conf = self.run_multiclass_classification(
                    normalized_signal
                )
                features = self.feature_extractor.extract_all_features(
                    normalized_signal, r_peaks
                )
                report = ECGReportGenerator.generate_structured_report(
                    ecg_status="abnormal",
                    block_type=block_type,
                    confidence=multiclass_conf,
                    features=features,
                )

            report["Signal_Quality"] = is_quality
            report["Confidence_Binary"] = round(binary_conf, 4)

            return {
                "status": "success",
                "report": report,
                "preprocessed_signal": normalized_signal.tolist(),
                "r_peaks": r_peaks.tolist(),
            }

        except Exception as e:
            return {
                "status": "error",
                "message": str(e),
            }


def quick_inference(
    signal: np.ndarray,
    sampling_rate: int,
    binary_model_path: str,
    multiclass_model_path: str,
    device: str = "cpu",
) -> Dict:
    pipeline = ECGInferencePipeline(
        binary_model_path=binary_model_path,
        multiclass_model_path=multiclass_model_path,
        device=device,
    )
    return pipeline.run_inference(signal, sampling_rate)
