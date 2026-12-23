"""Kiểm thử tự động cho ứng dụng: logic dự đoán (prediction.py) và giao diện Streamlit.

Chạy: python -m pytest -q  (trong thư mục 5_app)
"""
from pathlib import Path
import sys
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prediction import load_artifact, build_model_input, validate_patient, predict_patient, BASE_FEATURES, FEATURE_LABELS_VI

SAMPLE = {
    "Pregnancies": 2,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 20,
    "Insulin": 80,
    "BMI": 30,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 33,
}


def test_artifact_loads():
    """Mô hình lưu sẵn tải được và đúng kịch bản/mô hình đã chọn."""
    artifact = load_artifact()
    assert artifact["scenario"] == "2_Them_Ratio"
    assert artifact["model_name"] == "SVM (RBF)"


def test_exact_feature_order_and_ratio():
    """Cột đầu vào đúng thứ tự huấn luyện và Glucose_BMI_Ratio = Glucose/BMI."""
    artifact = load_artifact()
    frame = build_model_input(SAMPLE, artifact["features"])
    assert frame.columns.tolist() == artifact["features"]
    assert frame.loc[0, "Glucose_BMI_Ratio"] == pytest.approx(4.0)


def test_zero_as_missing_for_five_columns_only():
    """Số 0 chỉ bị coi là thiếu ở 5 cột sinh lý; các cột khác giữ nguyên."""
    artifact = load_artifact()
    patient = dict(SAMPLE, Pregnancies=0, Glucose=0, BloodPressure=0, SkinThickness=0, Insulin=0, BMI=0)
    frame = build_model_input(patient, artifact["features"])
    assert frame.loc[0, "Pregnancies"] == 0
    assert frame.loc[0, "Glucose"] != 0
    assert frame.loc[0, "Glucose_BMI_Ratio"] != float("inf")


def test_negative_or_out_of_range_rejected():
    """Giá trị âm hoặc ngoài khoảng hợp lý bị từ chối."""
    patient = dict(SAMPLE, Glucose=-1)
    assert validate_patient(patient)


def test_missing_feature_rejected():
    """Thiếu một chỉ số đầu vào thì báo lỗi rõ ràng."""
    patient = dict(SAMPLE)
    patient.pop("Age")
    assert validate_patient(patient)


def test_end_to_end_prediction():
    """Dự đoán trọn vẹn trả về nhãn 0/1 và xác suất trong [0,1]."""
    result = predict_patient(SAMPLE)
    assert result["outcome"] in (0, 1)
    assert 0 <= result["probability"] <= 1
    assert result["model_input"].shape == (1, 9)


# ---- Ca bien va dau vao khong hop le -------------------------------------------------

def test_non_numeric_value_returns_message_not_exception():
    """Nhập chữ thay vì số: trả thông báo lỗi chứ không làm app sập."""
    errors = validate_patient(dict(SAMPLE, BMI="abc"))
    assert errors and any("BMI" in e for e in errors)


@pytest.mark.parametrize("feature", ["Pregnancies", "Age"])
def test_non_integer_count_rejected(feature):
    """Số lần mang thai/tuổi phải là số nguyên."""
    errors = validate_patient(dict(SAMPLE, **{feature: 2.5 if feature == "Pregnancies" else 33.5}))
    assert any(FEATURE_LABELS_VI[feature] in e and "nguyên" in e for e in errors)


def test_age_boundary_18_accepted_17_rejected():
    """Biên tuổi: 18 hợp lệ, 17 bị từ chối."""
    assert validate_patient(dict(SAMPLE, Age=18)) == []
    assert validate_patient(dict(SAMPLE, Age=17))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "nan", "inf"])
def test_nan_and_inf_rejected(bad):
    """NaN và vô cực bị từ chối."""
    assert validate_patient(dict(SAMPLE, Glucose=bad))


def test_predict_raises_value_error_for_invalid_input():
    """Đầu vào sai làm predict_patient ném ValueError."""
    with pytest.raises(ValueError):
        predict_patient(dict(SAMPLE, Glucose="abc"))


def test_bmi_zero_with_glucose_still_predicts():
    """BMI = 0 (chưa đo) vẫn dự đoán được nhờ điền trung vị."""
    result = predict_patient(dict(SAMPLE, BMI=0))
    assert result["outcome"] in (0, 1)
    assert "BMI" in result["missing_fields_imputed"]
    assert result["model_input"].shape == (1, 9)


def test_pregnancies_zero_is_valid_and_not_imputed():
    """Số lần mang thai = 0 là giá trị thật, không bị điền khuyết."""
    result = predict_patient(dict(SAMPLE, Pregnancies=0))
    assert "Pregnancies" not in result["missing_fields_imputed"]


def test_missing_artifact_raises_clear_error(tmp_path):
    """Thiếu file mô hình thì báo lỗi dễ hiểu."""
    with pytest.raises(FileNotFoundError):
        load_artifact(tmp_path / "khong_ton_tai.joblib")


# ---- Doi chieu voi 154 dong Test (khop chi so bao cao cua nhom) ----------------------

RAW_CSV = HERE.parent / "data" / "raw" / "pima-indians-diabetes.csv"


@pytest.mark.skipif(not RAW_CSV.exists(), reason="Khong tim thay CSV goc tuong doi theo goc repo")
def test_reproduces_reported_test_metrics():
    """Chạy lại mô hình trên tập test cho đúng các chỉ số đã báo cáo (Recall 0,7593...)."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split

    data = pd.read_csv(RAW_CSV, header=None, names=BASE_FEATURES + ["Outcome"])
    _, test = train_test_split(data, test_size=0.20, random_state=42, stratify=data["Outcome"])
    assert len(test) == 154 and int(test["Outcome"].sum()) == 54

    artifact = load_artifact()
    labels, probs = [], []
    for _, row in test.iterrows():
        result = predict_patient({c: row[c] for c in BASE_FEATURES}, artifact)
        labels.append(result["outcome"])
        probs.append(result["probability"])
    y = test["Outcome"].to_numpy()
    assert round(accuracy_score(y, labels), 4) == 0.6688
    assert round(precision_score(y, labels), 4) == 0.5190
    assert round(recall_score(y, labels), 4) == 0.7593
    assert round(f1_score(y, labels), 4) == 0.6165
    assert round(roc_auc_score(y, np.array(probs)), 4) == 0.7831


# ---- Kiem thu giao dien bang streamlit.testing (khong can trinh duyet) -----------------

def _app():
    """Tạo AppTest của Streamlit để kiểm thử giao diện không cần mở trình duyệt."""
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(HERE / "app.py"), default_timeout=60).run()


def _button(at, label):
    """Tìm nút theo nhãn trên giao diện."""
    return next(b for b in at.button if b.label == label)


def test_app_default_form_shows_result_without_exception():
    """Giao diện: bấm 'Xem kết quả' với giá trị mặc định hiện kết quả, không lỗi."""
    at = _app()
    assert not at.exception
    _button(at, "Xem kết quả").click().run()
    assert not at.exception
    assert len(at.metric) == 1
    assert any("nguy cơ" in m.value for m in list(at.success) + list(at.error))


def test_app_example_buttons_load_values_and_predict():
    """Giao diện: hai nút ví dụ nạp đúng giá trị và dự đoán được."""
    at = _app()
    _button(at, "Ví dụ: nguy cơ cao").click().run()
    _button(at, "Xem kết quả").click().run()
    assert not at.exception
    assert len(at.error) == 1 and "Có dấu hiệu" in at.error[0].value
    assert at.metric[0].value == "79,6%"
    _button(at, "Ví dụ: nguy cơ thấp").click().run()
    _button(at, "Xem kết quả").click().run()
    assert not at.exception
    assert len(at.success) == 1 and "Chưa thấy" in at.success[0].value


def test_app_zero_glucose_still_predicts():
    """Giao diện: Glucose = 0 vẫn ra kết quả, không báo lỗi."""
    at = _app()
    at.number_input(key="Glucose").set_value(0.0)
    _button(at, "Xem kết quả").click().run()
    assert not at.exception
    assert len(at.metric) == 1
