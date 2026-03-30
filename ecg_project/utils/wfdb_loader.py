import numpy as np
import wfdb
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import pandas as pd


class WFDBECGLoader:
    def __init__(self, database_path: str):
        self.db_path = Path(database_path)

    def load_record(
        self,
        record_name: str,
        lead: int = 0,
        sampfrom: int = 0,
        sampto: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, Dict]:
        try:
            record = wfdb.rdrecord(str(self.db_path / record_name), sampfrom=sampfrom, sampto=sampto)
            signal = record.p_signal[:, lead]
            fs = record.fs
            metadata = {
                "record_name": record.record_name,
                "n_samples": record.n_samples,
                "fs": fs,
                "units": record.units[lead] if record.units else "mV",
                "comments": record.comments if record.comments else [],
            }
            return signal, fs, metadata
        except Exception as e:
            print(f"Error loading record {record_name}: {e}")
            raise

    def load_annotations(self, record_name: str) -> Optional[wfdb.Annotation]:
        try:
            annotations = wfdb.rdann(str(self.db_path / record_name), "atr")
            return annotations
        except Exception:
            return None

    def list_records(self, pattern: str = "*.dat") -> List[str]:
        files = list(self.db_path.glob(pattern))
        return [f.stem for f in files]


class ECGDatasetWFDB:
    def __init__(
        self,
        database_path: str,
        label_dict: Dict[str, int],
        record_list: Optional[List[str]] = None,
        lead: int = 0,
        target_fs: int = 250,
    ):
        self.loader = WFDBECGLoader(database_path)
        self.label_dict = label_dict
        self.target_fs = target_fs
        self.lead = lead
        self.records = record_list or self.loader.list_records()

    def load_signal_with_label(
        self, record_name: str, label: int
    ) -> Optional[Dict]:
        try:
            signal, fs, metadata = self.loader.load_record(record_name, lead=self.lead)

            from preprocessing.ecg_preprocess_advanced import resample_signal

            if fs != self.target_fs:
                signal = resample_signal(signal, fs, self.target_fs)

            return {
                "record_name": record_name,
                "signal": signal.astype(np.float32),
                "fs": self.target_fs,
                "label": label,
                "original_fs": fs,
                "metadata": metadata,
            }
        except Exception as e:
            print(f"Failed to load {record_name}: {e}")
            return None

    def load_all_signals(self) -> List[Dict]:
        signals = []
        for record in self.records:
            label = self.label_dict.get(record, None)
            if label is not None:
                data = self.load_signal_with_label(record, label)
                if data:
                    signals.append(data)
        return signals


class MIT_BIH_Arrhythmia_Loader:
    """Specialized loader for MIT-BIH Arrhythmia Database"""

    @staticmethod
    def get_rhythm_label(symptoms_list: List[str]) -> Optional[str]:
        keywords = {
            "LBBB": "lbbb",
            "RBBB": "rbbb",
            "AV": "av_block",
            "Normal": "normal",
        }
        for symptom in symptoms_list:
            for key, label in keywords.items():
                if key.lower() in symptom.lower():
                    return label
        return "normal"

    @staticmethod
    def create_label_map() -> Dict[str, int]:
        return {
            "normal": 0,
            "lbbb": 1,
            "rbbb": 2,
            "av_block_1st": 3,
            "av_block_2nd": 4,
            "av_block_3rd": 5,
        }


class PTB_XL_Loader:
    """Specialized loader for PTB-XL Dataset"""

    @staticmethod
    def load_from_csv_manifest(
        manifest_path: str,
        record_dir: str,
        split: str = "train",
    ) -> List[Dict]:
        df = pd.read_csv(manifest_path)
        df = df[df["split"] == split]

        signals = []
        for _, row in df.iterrows():
            record_path = Path(record_dir) / row["filename_lr"]
            if record_path.exists():
                data = np.load(record_path)
                signals.append({
                    "signal": data.astype(np.float32),
                    "label": row["label"],
                    "split": split,
                })
        return signals
