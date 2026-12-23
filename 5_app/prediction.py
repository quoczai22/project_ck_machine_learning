"""Inference utilities for the frozen Pima diabetes model.

The selected estimator is loaded from artifacts/pipeline.joblib. This module
only prepares one patient's features and runs inference; it never trains.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping, Any
import json
import joblib
import numpy as np
import pandas as pd

# 8 đặc trưng gốc, đúng thứ tự cột của bộ dữ liệu Pima
BASE_FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
# 5 cột sinh lý mà giá trị 0 thực chất là 'chưa đo' (không thể bằng 0 về mặt y học)
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
# Hai cột phải là số nguyên
INTEGER_FEATURES = ("Pregnancies", "Age")
# Tên tiếng Việt dùng trong giao diện và thông báo lỗi.
FEATURE_LABELS_VI = {
    "Pregnancies": "Số lần mang thai",
    "Glucose": "Đường huyết (Glucose)",
    "BloodPressure": "Huyết áp tâm trương",
    "SkinThickness": "Độ dày nếp gấp da",
    "Insulin": "Insulin",
    "BMI": "Chỉ số BMI",
    "DiabetesPedigreeFunction": "Hệ số tiền sử gia đình",
    "Age": "Tuổi",
}
# Đường dẫn mặc định tới mô hình đã đóng gói và file số liệu đánh giá
DEFAULT_ARTIFACT = Path(__file__).resolve().parent / "artifacts" / "pipeline.joblib"
DEFAULT_METADATA = Path(__file__).resolve().parent / "artifacts" / "metadata.json"


def load_artifact(path: str | Path = DEFAULT_ARTIFACT) -> dict[str, Any]:
    """Tải gói mô hình (dict có khóa 'model' là Pipeline); báo lỗi rõ nếu thiếu file hoặc sai định dạng."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy model artifact: {path}")
    artifact = joblib.load(path)
    if not isinstance(artifact, dict) or "model" not in artifact:
        raise ValueError("Artifact không đúng định dạng: thiếu khóa 'model'.")
    return artifact


def build_model_input(values: Mapping[str, float], feature_order: list[str]) -> pd.DataFrame:
    """Apply exactly the selected scenario 2 feature transformation."""
    missing = [name for name in BASE_FEATURES if name not in values]
    extra = [name for name in values if name not in BASE_FEATURES]
    if missing:
        raise ValueError(f"Thiếu feature: {', '.join(missing)}")
    if extra:
        raise ValueError(f"Feature không được hỗ trợ: {', '.join(extra)}")

    # Ép về số thực theo đúng thứ tự cột gốc
    row = {name: float(values[name]) for name in BASE_FEATURES}
    frame = pd.DataFrame([row], columns=BASE_FEATURES)

    # Match preprocessing step: zero is treated as missing for five physiological fields.
    frame[ZERO_AS_MISSING] = frame[ZERO_AS_MISSING].replace(0, np.nan)

    # Match scenario 2_Them_Ratio: add Glucose_BMI_Ratio; zero BMI -> NaN.
    denominator = frame["BMI"].replace(0, np.nan)
    frame["Glucose_BMI_Ratio"] = frame["Glucose"] / denominator
    frame = frame.replace([np.inf, -np.inf], np.nan)

    # Column order is taken from the saved artifact, not recreated by guess.
    if list(frame.columns) != list(feature_order):
        frame = frame.reindex(columns=feature_order)
    if frame.isna().all(axis=1).any():
        raise ValueError("Dữ liệu đầu vào không có giá trị hợp lệ để dự đoán.")
    return frame


def validate_patient(values: Mapping[str, float]) -> list[str]:
    """Return validation messages for clearly invalid or implausible inputs."""
    errors: list[str] = []
    # Khoảng giá trị chấp nhận (min, max); ngoài khoảng là nhập sai chứ không phải ca hiếm
    limits = {
        "Pregnancies": (0, 30),
        "Glucose": (0, 400),
        "BloodPressure": (0, 250),
        "SkinThickness": (0, 150),
        "Insulin": (0, 1500),
        "BMI": (0, 100),
        "DiabetesPedigreeFunction": (0, 5),
        "Age": (18, 120),
    }
    # Kiểm tra lần lượt: có đủ trường -> là số (không phải bool/chữ) -> hữu hạn -> trong khoảng -> nguyên nếu cần
    for feature, (low, high) in limits.items():
        if feature not in values:
            errors.append(f"Thiếu thông tin: {FEATURE_LABELS_VI[feature]}.")
            continue
        raw = values[feature]
        if isinstance(raw, bool):
            errors.append(f"{FEATURE_LABELS_VI[feature]} phải là số.")
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors.append(f"{FEATURE_LABELS_VI[feature]} phải là số.")
            continue
        if not np.isfinite(value):
            errors.append(f"{FEATURE_LABELS_VI[feature]} phải là số hợp lệ.")
        elif value < low or value > high:
            errors.append(f"{FEATURE_LABELS_VI[feature]} phải nằm trong khoảng {low}–{high}.")
        elif feature in INTEGER_FEATURES and not value.is_integer():
            errors.append(f"{FEATURE_LABELS_VI[feature]} phải là số nguyên.")
    return errors


def predict_patient(values: Mapping[str, float], artifact: dict[str, Any] | None = None) -> dict[str, Any]:
    """Kiểm tra đầu vào rồi dự đoán cho một người: trả về nhãn 0/1, xác suất, dữ liệu đưa vào mô hình
    và danh sách trường có giá trị 0 đã bị coi là thiếu. Đầu vào sai thì ném ValueError."""
    artifact = artifact or load_artifact()
    errors = validate_patient(values)
    if errors:
        raise ValueError(" ".join(errors))
    feature_order = artifact.get("features") or artifact["model"].feature_names_in_.tolist()
    model_input = build_model_input(values, feature_order)
    model = artifact["model"]
    # Nhãn lấy trực tiếp từ predict() của mô hình (không tự đặt ngưỡng trên xác suất)
    label = int(model.predict(model_input)[0])
    probability = float(model.predict_proba(model_input)[0, 1]) if hasattr(model, "predict_proba") else None
    return {
        "outcome": label,
        "probability": probability,
        "model_input": model_input,
        "missing_fields_imputed": [c for c in ZERO_AS_MISSING if float(values[c]) == 0],
    }
