from typing import Dict, Optional


class SeverityDetector:
    @staticmethod
    def detect_av_block_severity(block_type: str) -> str:
        if block_type == "av_block_1st":
            return "Mild"
        elif block_type == "av_block_2nd":
            return "Moderate"
        elif block_type == "av_block_3rd":
            return "Severe"
        return "Unknown"

    @staticmethod
    def detect_bundle_block_severity(qrs_duration_ms: float) -> str:
        if qrs_duration_ms < 110:
            return "Mild"
        elif qrs_duration_ms < 140:
            return "Moderate"
        else:
            return "Severe"

    @staticmethod
    def get_severity(
        block_type: str, features: Dict[str, any]
    ) -> str:
        if "av_block" in block_type:
            return SeverityDetector.detect_av_block_severity(block_type)
        elif block_type in ["lbbb", "rbbb"]:
            qrs_duration = features.get("qrs_duration_ms", 110)
            return SeverityDetector.detect_bundle_block_severity(qrs_duration)
        return "Normal"


class ECGReportGenerator:
    @staticmethod
    def get_block_location(block_type: str) -> str:
        location_map = {
            "lbbb": "Left Bundle Branch",
            "rbbb": "Right Bundle Branch",
            "av_block_1st": "AV Node",
            "av_block_2nd": "AV Node",
            "av_block_3rd": "Complete AV Block (AV Node)",
            "normal": "None",
        }
        return location_map.get(block_type, "Unknown")

    @staticmethod
    def get_clinical_remark(block_type: str) -> str:
        remarks = {
            "lbbb": "Left-to-right conduction delay in left bundle branch.",
            "rbbb": "Right-to-left conduction delay in right bundle branch.",
            "av_block_1st": "Prolonged PR interval indicating delayed AV conduction.",
            "av_block_2nd": "Intermittent AV conduction blocks detected.",
            "av_block_3rd": "Complete AV dissociation - no impulse conduction from atria to ventricles.",
            "normal": "No abnormalities detected. Normal sinus rhythm.",
        }
        return remarks.get(block_type, "Unable to assess.")

    @staticmethod
    def categorize_interval(value: float, interval_type: str) -> str:
        if interval_type == "pr":
            if value < 120:
                return "Short"
            elif value <= 200:
                return "Normal"
            else:
                return "Prolonged"
        elif interval_type == "qrs":
            if value < 90:
                return "Normal"
            elif value <= 120:
                return "Borderline"
            else:
                return "Prolonged"
        elif interval_type == "qt":
            if value < 380:
                return "Short"
            elif value <= 450:
                return "Normal"
            else:
                return "Prolonged"
        return "Unknown"

    @staticmethod
    def generate_normal_report(features: Dict[str, any]) -> Dict:
        hr = features.get("heart_rate_bpm", 0)
        rr_stats = features.get("rr_intervals_ms", {})
        rhythm_reg = features.get("rhythm_regularity", 1.0)

        rhythm = "Regular" if rhythm_reg > 0.8 else "Irregular"

        return {
            "ECG_Status": "Normal",
            "Diagnosis": "Normal Sinus Rhythm",
            "Block_Type": "None",
            "Location": "None",
            "Severity": "None",
            "Heart_Rate_BPM": round(hr, 1),
            "Mean_RR_Interval_ms": round(rr_stats.get("mean", 0), 1),
            "PR_Interval_ms": round(features.get("pr_interval_ms", 0), 1),
            "PR_Interval_Status": ECGReportGenerator.categorize_interval(
                features.get("pr_interval_ms", 0), "pr"
            ),
            "QRS_Duration_ms": round(features.get("qrs_duration_ms", 0), 1),
            "QRS_Status": ECGReportGenerator.categorize_interval(
                features.get("qrs_duration_ms", 0), "qrs"
            ),
            "QT_Interval_ms": round(features.get("qt_interval_ms", 0), 1),
            "QT_Interval_Status": ECGReportGenerator.categorize_interval(
                features.get("qt_interval_ms", 0), "qt"
            ),
            "Rhythm": rhythm,
            "Rhythm_Regularity": round(rhythm_reg * 100, 1),
            "Clinical_Remark": ECGReportGenerator.get_clinical_remark("normal"),
        }

    @staticmethod
    def generate_abnormal_report(
        block_type: str,
        confidence: float,
        features: Dict[str, any],
    ) -> Dict:
        hr = features.get("heart_rate_bpm", 0)
        rr_stats = features.get("rr_intervals_ms", {})
        rhythm_reg = features.get("rhythm_regularity", 1.0)

        rhythm = "Regular" if rhythm_reg > 0.8 else "Irregular"
        location = ECGReportGenerator.get_block_location(block_type)
        severity = SeverityDetector.get_severity(block_type, features)

        diagnosis = {
            "lbbb": "Left Bundle Branch Block",
            "rbbb": "Right Bundle Branch Block",
            "av_block_1st": "First Degree AV Block",
            "av_block_2nd": "Second Degree AV Block",
            "av_block_3rd": "Third Degree AV Block (Complete Heart Block)",
        }.get(block_type, "Unknown Block")

        return {
            "ECG_Status": "Abnormal",
            "Diagnosis": diagnosis,
            "Block_Type": block_type.upper(),
            "Location": location,
            "Severity": severity,
            "Confidence": round(confidence * 100, 2),
            "Heart_Rate_BPM": round(hr, 1),
            "Mean_RR_Interval_ms": round(rr_stats.get("mean", 0), 1),
            "PR_Interval_ms": round(features.get("pr_interval_ms", 0), 1),
            "PR_Interval_Status": ECGReportGenerator.categorize_interval(
                features.get("pr_interval_ms", 0), "pr"
            ),
            "QRS_Duration_ms": round(features.get("qrs_duration_ms", 0), 1),
            "QRS_Status": ECGReportGenerator.categorize_interval(
                features.get("qrs_duration_ms", 0), "qrs"
            ),
            "QT_Interval_ms": round(features.get("qt_interval_ms", 0), 1),
            "QT_Interval_Status": ECGReportGenerator.categorize_interval(
                features.get("qt_interval_ms", 0), "qt"
            ),
            "Rhythm": rhythm,
            "Rhythm_Regularity": round(rhythm_reg * 100, 1),
            "Clinical_Remark": ECGReportGenerator.get_clinical_remark(block_type),
        }

    @staticmethod
    def generate_structured_report(
        ecg_status: str,
        block_type: Optional[str] = None,
        confidence: Optional[float] = None,
        features: Optional[Dict] = None,
    ) -> Dict:
        features = features or {}

        if ecg_status == "normal":
            return ECGReportGenerator.generate_normal_report(features)
        else:
            return ECGReportGenerator.generate_abnormal_report(
                block_type, confidence, features
            )
