"""Ứng dụng Streamlit sàng lọc nguy cơ tiểu đường (Pima Indians Diabetes).

Luồng chạy: người dùng nhập 8 chỉ số -> prediction.predict_patient() xử lý
(0 -> thiếu, điền trung vị, chuẩn hóa, thêm Glucose/BMI) -> SVM RBF dự đoán
-> hiển thị cảnh báo + điểm nguy cơ + giải thích độ tin cậy.

Mô hình nằm sẵn trong artifacts/pipeline.joblib (đã huấn luyện ở 4_modeling).
Cách chạy: streamlit run app.py   (cần các thư viện trong requirements.txt)
Kiểm thử tự động: python -m pytest -q
"""
from pathlib import Path
import json
import sys
import streamlit as st

# Thêm thư mục chứa app.py vào sys.path để import prediction dù chạy từ đâu
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from prediction import DEFAULT_METADATA, load_artifact, predict_patient

# Cấu hình trang (phải là lệnh Streamlit đầu tiên sau import)
st.set_page_config(page_title="Sàng lọc nguy cơ tiểu đường", page_icon="🩺", layout="centered")

# ---------- Dữ liệu mẫu để thử nhanh ----------
DEFAULTS = {
    "Pregnancies": 2, "Glucose": 120.0, "BloodPressure": 70.0, "SkinThickness": 20.0,
    "Insulin": 80.0, "BMI": 30.0, "DiabetesPedigreeFunction": 0.5, "Age": 33,
}
EXAMPLE_LOW = {
    "Pregnancies": 1, "Glucose": 85.0, "BloodPressure": 66.0, "SkinThickness": 29.0,
    "Insulin": 0.0, "BMI": 26.6, "DiabetesPedigreeFunction": 0.351, "Age": 31,
}
EXAMPLE_HIGH = {
    "Pregnancies": 6, "Glucose": 148.0, "BloodPressure": 72.0, "SkinThickness": 35.0,
    "Insulin": 0.0, "BMI": 33.6, "DiabetesPedigreeFunction": 0.627, "Age": 50,
}
# Khởi tạo giá trị ô nhập một lần; các nút ví dụ mẫu sẽ ghi đè qua session_state
for name, value in DEFAULTS.items():
    st.session_state.setdefault(name, value)


def load_example(values):
    """Callback của nút ví dụ mẫu: nạp bộ giá trị vào các ô nhập."""
    for name, value in values.items():
        st.session_state[name] = value


def pct(x: float) -> str:
    """Định dạng phần trăm kiểu Việt Nam: 31,7%."""
    return f"{x * 100:.1f}%".replace(".", ",")


@st.cache_resource(show_spinner="Đang tải mô hình...")
def get_artifact():
    """Tải pipeline đã huấn luyện một lần và dùng lại cho mọi lượt truy cập."""
    return load_artifact(HERE / "artifacts" / "pipeline.joblib")


@st.cache_data
def get_metadata():
    """Đọc số liệu đánh giá (Test) lưu kèm mô hình; lỗi thì trả về dict rỗng."""
    try:
        return json.loads(Path(DEFAULT_METADATA).read_text(encoding="utf-8"))
    except Exception:
        return {}


# ---------- Đầu trang ----------
st.title("🩺 Sàng lọc nguy cơ tiểu đường")
st.caption("Ứng dụng minh họa học máy cho môn Học máy, dùng bộ dữ liệu Pima Indians Diabetes")

try:
    artifact = get_artifact()
except Exception as exc:
    st.error(f"Không tải được mô hình: {exc}")
    st.info("Kiểm tra file artifacts/pipeline.joblib và phiên bản thư viện trong requirements.txt.")
    st.stop()

# Thanh bên: hướng dẫn nhanh và lưu ý phạm vi áp dụng
with st.sidebar:
    st.header("Hướng dẫn nhanh")
    st.markdown(
        "1. Nhập 8 chỉ số sức khỏe, hoặc bấm một **ví dụ mẫu**.\n"
        "2. Bấm **Xem kết quả**.\n"
        "3. Đọc phần kết quả và lời giải thích bên dưới.\n\n"
        "**Chưa đo một chỉ số?** Để giá trị **0** ở đường huyết, huyết áp, độ dày nếp gấp da, "
        "insulin hoặc BMI. Ứng dụng sẽ coi đó là chưa có số liệu và tự thay bằng giá trị phổ biến "
        "trong dữ liệu huấn luyện."
    )
    st.divider()
    st.caption("Dữ liệu huấn luyện gồm 768 phụ nữ từ 21 tuổi, nên kết quả không áp dụng cho nam giới hay trẻ em.")

# ---------- Nhập liệu ----------
st.subheader("1. Nhập chỉ số sức khỏe")
col_a, col_b = st.columns(2)
col_a.button("Ví dụ: nguy cơ thấp", on_click=load_example, args=(EXAMPLE_LOW,), use_container_width=True)
col_b.button("Ví dụ: nguy cơ cao", on_click=load_example, args=(EXAMPLE_HIGH,), use_container_width=True)

# Dùng form để chỉ tính toán khi bấm nút, không chạy lại sau mỗi lần gõ
with st.form("patient_form"):
    c1, c2 = st.columns(2)
    with c1:
        pregnancies = st.number_input("Số lần mang thai", min_value=0, max_value=30, step=1, key="Pregnancies",
                                      help="Nhập 0 nếu chưa từng mang thai.")
        glucose = st.number_input("Đường huyết – Glucose (mg/dL)", min_value=0.0, max_value=400.0, step=1.0, key="Glucose",
                                  help="Đường huyết sau 2 giờ làm nghiệm pháp dung nạp glucose. Để 0 nếu chưa đo.")
        blood_pressure = st.number_input("Huyết áp tâm trương (mmHg)", min_value=0.0, max_value=250.0, step=1.0,
                                         key="BloodPressure", help="Chỉ số huyết áp thấp (số dưới). Để 0 nếu chưa đo.")
        skin_thickness = st.number_input("Độ dày nếp gấp da (mm)", min_value=0.0, max_value=150.0, step=1.0,
                                         key="SkinThickness", help="Đo ở cơ tam đầu cánh tay. Để 0 nếu chưa đo.")
    with c2:
        insulin = st.number_input("Insulin huyết thanh (µU/mL)", min_value=0.0, max_value=1500.0, step=1.0, key="Insulin",
                                  help="Nồng độ insulin sau 2 giờ. Để 0 nếu chưa đo.")
        bmi = st.number_input("Chỉ số khối cơ thể – BMI (kg/m²)", min_value=0.0, max_value=100.0, step=0.1, key="BMI",
                              help="BMI = cân nặng (kg) chia bình phương chiều cao (m). Để 0 nếu chưa biết.")
        dpf = st.number_input("Hệ số tiền sử gia đình", min_value=0.0, max_value=5.0, step=0.01, format="%.3f",
                              key="DiabetesPedigreeFunction",
                              help="Số càng cao nghĩa là người thân càng có nhiều người mắc tiểu đường. Giá trị thường gặp từ 0,1 đến 1.")
        age = st.number_input("Tuổi", min_value=18, max_value=120, step=1, key="Age")
    submitted = st.form_submit_button("Xem kết quả", type="primary", use_container_width=True)

# ---------- Kết quả ----------
if submitted:
    # Gom 8 chỉ số thành dict đúng tên cột như lúc huấn luyện
    patient = {
        "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness, "Insulin": insulin, "BMI": bmi,
        "DiabetesPedigreeFunction": dpf, "Age": age,
    }
    try:
        result = predict_patient(patient, artifact)
    except Exception as exc:
        st.error(f"Chưa thể đưa ra kết quả: {exc}")
    else:
        st.subheader("2. Kết quả")
        probability = result["probability"]
        high = result["outcome"] == 1

        # Nhãn lấy từ predict() của SVM (đã ưu tiên Recall), không tự đặt ngưỡng trên xác suất
        if high:
            st.error("**Có dấu hiệu nguy cơ tiểu đường.** Bạn nên đi xét nghiệm đường huyết và gặp bác sĩ để được kiểm tra.")
        else:
            st.success("**Chưa thấy dấu hiệu nguy cơ rõ rệt.** Nếu có triệu chứng hoặc yếu tố nguy cơ, vẫn nên đi khám định kỳ.")

        if probability is not None:
            st.metric("Điểm nguy cơ mô hình ước lượng", pct(probability),
                      help="Mô hình tự ước lượng, càng cao thì càng giống nhóm người đã được ghi nhận mắc tiểu đường trong dữ liệu.")
            st.progress(min(max(probability, 0.0), 1.0))
            # Hai trường hợp nhãn và xác suất lệch nhau được giải thích để người dùng không hiểu nhầm
            if high and probability < 0.5:
                st.info(
                    "Vì sao điểm dưới 50% mà vẫn cảnh báo? Mô hình được thiết kế **ưu tiên không bỏ sót** người có nguy cơ, "
                    "nên đôi khi cảnh báo sớm dù điểm chưa cao. Đây là hoạt động bình thường, không phải lỗi."
                )
            elif (not high) and probability >= 0.5:
                st.info(
                    "Điểm nguy cơ ở mức khoảng 50% trở lên nhưng mô hình chưa đưa ra cảnh báo. "
                    "Hãy xem đây là trường hợp ở ranh giới và nên theo dõi thêm."
                )

        st.caption("Kết quả chỉ mang tính tham khảo và chỉ dựa trên 8 chỉ số đã nhập.")

# ---------- Giải thích độ tin cậy ----------
# Số liệu Test lấy từ metadata, không nhập tay vào giao diện
meta = get_metadata()
test_metrics = meta.get("final_test_metrics_from_project", {})
with st.expander("Mô hình đáng tin đến đâu?"):
    if test_metrics:
        recall = test_metrics["recall"]
        precision = test_metrics["precision"]
        accuracy = test_metrics["accuracy"]
        st.markdown(
            "Mô hình được kiểm tra trên **154 người** mà nó chưa từng thấy khi huấn luyện:\n\n"
            f"- **Phát hiện được:** trong 100 người thực sự có bệnh, mô hình báo đúng khoảng **{round(recall * 100)}** người.\n"
            f"- **Độ chính xác khi báo có nguy cơ:** trong 100 lần cảnh báo, khoảng **{round(precision * 100)}** lần là người thực sự có bệnh, "
            "phần còn lại là cảnh báo nhầm.\n"
            f"- **Đoán đúng chung:** khoảng **{round(accuracy * 100)}** trên 100 người.\n\n"
            "Mô hình chấp nhận cảnh báo nhầm để ít bỏ sót người có bệnh. Vì chỉ kiểm tra trên 154 người nên con số có thể "
            "dao động khi dùng cho người khác."
        )
    else:
        st.write("Không đọc được thông tin đánh giá mô hình.")

with st.expander("Thông tin kỹ thuật (dành cho giảng viên)"):
    st.write(f"**Mô hình:** {artifact.get('model_name', 'SVM (RBF)')}")
    st.write(f"**Kịch bản đặc trưng:** {artifact.get('scenario', '2_Them_Ratio')} (8 chỉ số gốc + tỷ số Glucose/BMI)")
    st.write("**Quy trình xử lý:** thay giá trị thiếu bằng trung vị → chuẩn hóa → SVM nhân RBF")
    if test_metrics:
        st.write(
            f"**Chỉ số trên tập Test:** Accuracy {test_metrics['accuracy']:.4f}, Precision {test_metrics['precision']:.4f}, "
            f"Recall {test_metrics['recall']:.4f}, F1 {test_metrics['f1']:.4f}, ROC-AUC {test_metrics['roc_auc']:.4f}"
        )
    st.caption("Nhãn cảnh báo lấy trực tiếp từ hàm dự đoán của SVM, không tự đặt ngưỡng 50% lên điểm nguy cơ.")
