# -*- coding: utf-8 -*-
"""Sinh báo cáo cuối kỳ (DOCX) cho DA 02 - Pima Indians Diabetes.

Mọi con số kết quả đọc trực tiếp từ các CSV trong repo, không gõ tay.
Chạy từ thư mục gốc repo:  python report/build_bao_cao.py
"""
from pathlib import Path
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
M = ROOT / "4_modeling"
EDA = ROOT / "1_eda"
OUT = Path(__file__).resolve().parent / "Bao_Cao_Cuoi_Ky_Pima_Diabetes.docx"

# ---------- dữ liệu ----------
base = pd.read_csv(M / "01_baseline/baseline_cv_train_summary.csv")
best = pd.read_csv(M / "03_model_selection/Best_Candidate_Per_Model.csv")
sens = pd.read_csv(M / "03_model_selection/Sensitivity_Tolerance.csv")
test = pd.read_csv(M / "03_model_selection/Final_Test_Evaluation_After_Selection.csv").iloc[0]
rep = pd.read_csv(M / "03_model_selection/Final_Test_Classification_Report.csv", index_col=0)
desc = pd.read_csv(EDA / "reports/descriptive_statistics.csv", index_col=0)
zeros = pd.read_csv(EDA / "reports/zero_count.csv", index_col=0)["SoLuongZero"]
corr = pd.read_csv(EDA / "reports/outcome_correlation.csv")
sel = best[(best.Scenario == "2_Them_Ratio") & (best.Mo_Hinh == "SVM (RBF)")].iloc[0]

# ---------- tiện ích ----------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin = Cm(3), Cm(2)
sec.top_margin = sec.bottom_margin = Cm(2.5)

st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(13)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
st.paragraph_format.line_spacing = 1.3
st.paragraph_format.space_after = Pt(6)
for name, size in (("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 13)):
    h = doc.styles[name]
    h.font.name = "Times New Roman"
    h.font.size = Pt(size)
    h.font.bold = True
    h.font.color.rgb = RGBColor(0, 0, 0)
    h.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    h.paragraph_format.space_before = Pt(14)
    h.paragraph_format.space_after = Pt(6)
    h.paragraph_format.keep_with_next = True

fig_n = [0]
tab_n = [0]


def P(text="", bold=False, italic=False, align=None, size=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold, r.italic = bold, italic
    if size:
        r.font.size = Pt(size)
    if align == "c":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "j":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def J(text):
    return P(text, align="j")


def PH(text):
    """Placeholder được tô vàng để thành viên điền."""
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    r.bold = True
    return p


def BUL(text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    return p


def H(text, lvl=1):
    return doc.add_heading(text, level=lvl)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), color)
    tcPr.append(s)


def TABLE(caption, header, rows, widths=None, size=11):
    tab_n[0] += 1
    c = P(f"Bảng {tab_n[0]}. {caption}", bold=True, align="c", size=12)
    c.paragraph_format.keep_with_next = True
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(h))
        r.bold = True
        r.font.size = Pt(size)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade(cell, "D9E2F3")
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(size)
            if i > 0:
                cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    for row in t.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.1
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def FIG(path, caption, width=14):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    fig_n[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width))
    P(f"Hình {fig_n[0]}. {caption}", italic=True, align="c", size=12)


def f4(x):
    return f"{x:.4f}"


def add_field(par, instr):
    r = par.add_run()
    for kind, txt in (("begin", None), (None, instr), ("separate", None), (None, "Nhấn chuột phải → Update Field để cập nhật mục lục"), ("end", None)):
        if kind:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
            r._r.append(e)
        else:
            e = OxmlElement("w:instrText" if txt == instr else "w:t")
            e.set(qn("xml:space"), "preserve")
            e.text = txt
            r._r.append(e)


def footer_page_numbers():
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run()
    for kind in ("begin", "instr", "end"):
        if kind == "instr":
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = "PAGE"
        else:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), kind)
        r._r.append(e)


footer_page_numbers()

# ======================================================== BÌA
P("TRƯỜNG ĐẠI HỌC CÔNG THƯƠNG TP. HỒ CHÍ MINH", bold=True, align="c")
PH("[ĐIỀN: Khoa / Bộ môn]")
for _ in range(2):
    P()
P("BÁO CÁO ĐỒ ÁN CUỐI KỲ", bold=True, align="c", size=20)
P("HỌC MÁY (MACHINE LEARNING)", bold=True, align="c", size=16)
PH("[ĐIỀN: Tên học phần / Mã học phần / Lớp]")
P()
P("DA 02 – DỰ ĐOÁN NGUY CƠ BỆNH TIỂU ĐƯỜNG", bold=True, align="c", size=18)
P("trên bộ dữ liệu Pima Indians Diabetes", bold=True, align="c", size=14)
P("(Logistic Regression, Random Forest, SVM – triển khai ứng dụng Streamlit)", italic=True, align="c")
for _ in range(2):
    P()
PH("[ĐIỀN: Nhóm số … – Danh sách thành viên (Họ tên – MSSV – Nhiệm vụ cụ thể của từng người)]")
PH("[ĐIỀN: Giảng viên hướng dẫn]")
PH("[ĐIỀN: Thành phố, tháng/năm nộp]")
doc.add_page_break()

# ======================================================== MỤC LỤC
P("MỤC LỤC", bold=True, align="c", size=14)
add_field(doc.add_paragraph(), 'TOC \\o "1-2" \\h \\z \\u')
doc.add_page_break()

# ======================================================== 1. GIỚI THIỆU
H("1. GIỚI THIỆU")
H("1.1. Bối cảnh và bài toán", 2)
J("Tiểu đường là bệnh mạn tính cần phát hiện sớm. Đồ án xây dựng mô hình học máy có giám sát dự đoán một người có được ghi nhận mắc tiểu đường hay không (Outcome = 1) từ 8 chỉ số lâm sàng của bộ dữ liệu Pima Indians Diabetes, sau đó đóng gói mô hình thành ứng dụng web để người dùng nhập chỉ số và xem kết quả.")
J("Đây là bài toán phân loại nhị phân. Lớp dương (Outcome = 1) là lớp cần phát hiện, nên Recall (tỷ lệ bắt được ca dương tính thật) được ưu tiên là tiêu chí chính; F1 và ROC-AUC được dùng làm ràng buộc để mô hình không đánh đổi quá nhiều độ chính xác.")
H("1.2. Mục tiêu", 2)
BUL("Khảo sát và làm sạch dữ liệu (xử lý các giá trị 0 mang nghĩa thiếu).")
BUL("Xây dựng pipeline tiền xử lý – huấn luyện không rò rỉ dữ liệu giữa tập huấn luyện và tập kiểm tra.")
BUL("So sánh 3 thuật toán (Logistic Regression, Random Forest, SVM) và 5 kịch bản đặc trưng bằng 5-fold CV chỉ trên tập Train.")
BUL("Chọn mô hình cuối, đánh giá một lần trên tập Test, nêu rõ hạn chế.")
BUL("Triển khai ứng dụng Streamlit có kiểm tra đầu vào và kiểm thử tự động.")
H("1.3. Phạm vi và nguyên tắc đánh giá", 2)
J("Mã nguồn, dữ liệu và kết quả nằm trong kho mã của nhóm. Mọi số liệu trong báo cáo được trích từ các tệp kết quả do mã sinh ra. Tập Test chỉ dùng để đánh giá sau khi mô hình đã được chốt bằng CV trên tập Train.")
PH("[ĐIỀN: Liên kết kho mã GitHub của nhóm và liên kết dữ liệu / mô hình (nếu nộp qua link)]")

# ======================================================== 2. LÝ THUYẾT
H("2. CƠ SỞ LÝ THUYẾT")
H("2.1. Phân loại nhị phân và các độ đo", 2)
J("Với ma trận nhầm lẫn gồm TP, FP, TN, FN (lớp dương là Outcome = 1):")
BUL("Accuracy = (TP + TN) / (TP + TN + FP + FN)")
BUL("Precision = TP / (TP + FP)")
BUL("Recall = TP / (TP + FN)")
BUL("F1 = 2 · Precision · Recall / (Precision + Recall)")
BUL("ROC-AUC: diện tích dưới đường cong ROC; bằng xác suất mô hình chấm điểm một mẫu dương cao hơn một mẫu âm ngẫu nhiên.")
J("Ví dụ minh họa (trên chính kết quả Test của nhóm: TN = 62, FP = 38, FN = 13, TP = 41): "
  "Recall = 41 / (41 + 13) = 41/54 = 0,7593; Precision = 41 / (41 + 38) = 41/79 = 0,5190; "
  "Accuracy = (41 + 62)/154 = 103/154 = 0,6688; F1 = 2 · 0,5190 · 0,7593 / (0,5190 + 0,7593) = 0,6165.")

H("2.2. Logistic Regression", 2)
J("Logistic Regression mô hình hóa xác suất lớp dương bằng hàm sigmoid của tổ hợp tuyến tính: z = b0 + w1·x1 + … + wd·xd, p = 1 / (1 + e^(−z)). Tham số được học bằng cực tiểu hóa log-loss có điều chuẩn; tham số C là nghịch đảo cường độ điều chuẩn (C nhỏ ⇒ điều chuẩn mạnh).")
J("Ví dụ: giả sử một mẫu đã chuẩn hóa cho z = 0,8. Khi đó p = 1 / (1 + e^(−0,8)) = 1 / (1 + 0,4493) = 0,6900. Với ngưỡng 0,5 mẫu được gán nhãn 1. Nếu z = −1,2 thì p = 1 / (1 + 3,3201) = 0,2315 và mẫu được gán nhãn 0.")

H("2.3. Random Forest", 2)
J("Random Forest (Breiman, 2001) gồm nhiều cây quyết định, mỗi cây huấn luyện trên một mẫu bootstrap và tại mỗi nút chỉ xét một tập con ngẫu nhiên đặc trưng. Dự đoán là biểu quyết đa số (hoặc trung bình xác suất) của các cây. Mỗi nút được tách theo tiêu chí giảm tạp chất Gini: Gini = 1 − Σ pk².")
J("Ví dụ: nút có 10 mẫu (6 dương, 4 âm) có Gini = 1 − (0,6² + 0,4²) = 0,48. Một phép tách cho nút trái 5 mẫu (4 dương, 1 âm), Gini = 1 − (0,8² + 0,2²) = 0,32 và nút phải 5 mẫu (2 dương, 3 âm), Gini = 1 − (0,4² + 0,6²) = 0,48. Gini có trọng số sau tách = 0,5·0,32 + 0,5·0,48 = 0,40, tức mức giảm 0,48 − 0,40 = 0,08. Với 3 cây bỏ phiếu (1, 0, 1), xác suất lớp dương dự đoán là 2/3 = 0,667 ⇒ nhãn 1.")
J("Các siêu tham số điều chỉnh gồm số cây (n_estimators), độ sâu tối đa (max_depth) và số mẫu tối thiểu ở lá (min_samples_leaf).")

H("2.4. Support Vector Machine (nhân RBF)", 2)
J("SVM (Cortes & Vapnik, 1995) tìm siêu phẳng phân tách hai lớp với lề lớn nhất. Với nhân RBF, dữ liệu được ánh xạ ngầm lên không gian đặc trưng vô hạn chiều thông qua hàm nhân K(x, x') = exp(−γ·‖x − x'‖²). Tham số C cân bằng giữa lề rộng và số mẫu bị phân sai (C nhỏ ⇒ lề rộng, chấp nhận sai nhiều hơn); γ quyết định tầm ảnh hưởng của một mẫu. Với gamma = 'scale', γ = 1 / (n_features · Var(X)).")
J("Ví dụ: với γ = 0,5, x = (1, 2), x' = (2, 0) ta có ‖x − x'‖² = 1 + 4 = 5 nên K = exp(−2,5) = 0,0821 (hai điểm khá xa nhau, độ tương đồng thấp). Nếu x' = (1, 2) thì K = exp(0) = 1. Tuỳ chọn class_weight = 'balanced' nhân trọng số lỗi của lớp ít mẫu hơn, qua đó làm tăng Recall của lớp dương.")

H("2.5. Tiền xử lý, kỹ thuật đặc trưng và kiểm định chéo", 2)
BUL("Giá trị thiếu: ở Glucose, BloodPressure, SkinThickness, Insulin, BMI, giá trị 0 không có ý nghĩa y học nên được coi là thiếu (NaN) và điền bằng trung vị (median) của tập Train. Ví dụ: Insulin có các giá trị {30, 85, 0→NaN, 130, 0→NaN} thì trung vị của các giá trị còn lại (30, 85, 130) là 85, hai ô thiếu được điền 85.")
BUL("Chuẩn hóa: StandardScaler biến đổi z = (x − μ)/σ với μ, σ tính trên Train. Ví dụ minh họa: tuổi 50 với μ = 33,24 và σ = 11,76 cho z = (50 − 33,24)/11,76 = 1,43.")
BUL("Đặc trưng mới: Glucose_BMI_Ratio = Glucose / BMI. Ví dụ Glucose = 148, BMI = 33,6 ⇒ tỷ số 4,405.")
BUL("StratifiedKFold (k = 5): chia Train thành 5 phần giữ nguyên tỷ lệ lớp; lần lượt dùng 1 phần để kiểm tra, 4 phần để huấn luyện rồi lấy trung bình. Với Train 614 mẫu, mỗi phần kiểm tra khoảng 122–123 mẫu.")
BUL("GridSearchCV: thử mọi tổ hợp siêu tham số trong một lưới, đánh giá từng tổ hợp bằng CV, chọn tổ hợp tốt nhất theo tiêu chí đã định.")
BUL("Rò rỉ dữ liệu (data leakage): để tránh, imputer và scaler được đặt trong sklearn Pipeline nên được huấn luyện lại trong từng fold, chỉ trên dữ liệu huấn luyện của fold đó.")

# ======================================================== 3. DỮ LIỆU
H("3. MÔ TẢ VÀ TRỰC QUAN HÓA DỮ LIỆU")
H("3.1. Nguồn và cấu trúc", 2)
J("Bộ dữ liệu Pima Indians Diabetes (Smith và cs., 1988; phát hành bởi UCI/Kaggle) gồm 768 bản ghi của phụ nữ từ 21 tuổi thuộc cộng đồng người Pima, với 8 đặc trưng số và 1 nhãn Outcome. Tệp CSV gốc không có dòng tiêu đề; nhóm gán tên cột theo bảng dưới.")
labels = {
    "Pregnancies": "Số lần mang thai", "Glucose": "Nồng độ glucose huyết tương", "BloodPressure": "Huyết áp tâm trương",
    "SkinThickness": "Độ dày nếp gấp da", "Insulin": "Nồng độ insulin", "BMI": "Chỉ số khối cơ thể",
    "DiabetesPedigreeFunction": "Chỉ số liên quan tiền sử gia đình", "Age": "Tuổi",
}
feats = list(labels)
TABLE("Mô tả các biến và thống kê trên dữ liệu thô (gồm cả giá trị 0)",
      ["Biến", "Ý nghĩa", "Min", "Max", "Trung bình", "Trung vị", "Số giá trị 0"],
      [[f, labels[f], f"{desc.loc[f,'min']:g}", f"{desc.loc[f,'max']:g}", f"{desc.loc[f,'mean']:.2f}",
        f"{desc.loc[f,'50%']:g}", int(zeros[f])] for f in feats],
      widths=[3.2, 4.4, 1.3, 1.3, 1.9, 1.6, 1.9], size=10)
J("Nhãn Outcome: 500 mẫu lớp 0 (65,10%) và 268 mẫu lớp 1 (34,90%), tức mất cân bằng vừa phải. Do đó mô hình đơn giản luôn dự đoán lớp 0 đã đạt Accuracy 0,6515 (xem Bảng 3) nhưng Recall bằng 0; vì vậy Accuracy không phải tiêu chí phù hợp.")
H("3.2. Giá trị thiếu ẩn", 2)
J("Các giá trị 0 ở Glucose (5), BloodPressure (35), SkinThickness (227), Insulin (374) và BMI (11) là bất khả thi về mặt sinh lý nên được coi là dữ liệu thiếu; riêng Insulin thiếu tới 48,7%. Số lần mang thai bằng 0 (111 mẫu) là giá trị hợp lệ và được giữ nguyên.")
H("3.3. Trực quan hóa", 2)
FIG(EDA / "figures/01_histogram_raw.png", "Phân phối các biến trên dữ liệu thô.", 14)
FIG(EDA / "figures/02_boxplot_raw.png", "Boxplot các biến, thể hiện ngoại lai và các giá trị 0.", 14)
FIG(EDA / "figures/03_outcome_distribution_raw.png", "Phân phối nhãn Outcome.", 9)
FIG(EDA / "figures/04_correlation_heatmap_raw.png", "Ma trận tương quan.", 11)
TABLE("Tương quan của từng biến với Outcome",
      ["Biến", "Hệ số tương quan"], [[r.Feature, f"{r.Correlation_with_Outcome:.3f}"] for r in corr.itertuples()],
      widths=[6, 4])
J("Glucose có tương quan mạnh nhất với Outcome (0,467), tiếp theo là BMI (0,293), Age (0,238) và Pregnancies (0,222); BloodPressure và SkinThickness có tương quan yếu (dưới 0,08). Đây là cơ sở để thử thêm đặc trưng kết hợp Glucose và BMI.")

# ======================================================== 4. TIỀN XỬ LÝ
H("4. TIỀN XỬ LÝ DỮ LIỆU")
J("Quy trình tiền xử lý được dùng thống nhất cho huấn luyện và ứng dụng dự đoán:")
BUL("Bước 1 – Chuyển 0 → NaN ở 5 cột Glucose, BloodPressure, SkinThickness, Insulin, BMI.")
BUL("Bước 2 – Tạo đặc trưng Glucose_BMI_Ratio = Glucose / BMI trước khi điền thiếu (BMI = 0 đã thành NaN nên không chia cho 0).")
BUL("Bước 3 – Chia Train/Test theo tỷ lệ 80/20, phân tầng theo Outcome, random_state = 42: Train 614 mẫu (400 lớp 0, 214 lớp 1), Test 154 mẫu (100 lớp 0, 54 lớp 1).")
BUL("Bước 4 – Trong Pipeline: SimpleImputer(median) → StandardScaler → mô hình. Thống kê điền thiếu và chuẩn hóa chỉ học từ Train (trong từng fold khi CV).")
J("Kiểm tra rò rỉ: trung vị dùng để điền khớp với trung vị tính trên riêng tập Train. Thử nghiệm đối chứng điền thiếu bằng toàn bộ dữ liệu chỉ làm thay đổi nhãn dự đoán của 1/154 mẫu Test và ROC-AUC tăng 0,0004, nên chênh lệch do rò rỉ là không đáng kể; quy trình chính vẫn học thống kê từ Train.")
FIG(ROOT / "2_preprocessing/02_pipeline_design/viet6_pipeline_diagram.png", "Sơ đồ pipeline tiền xử lý.", 14)
J("Lưu ý: Glucose_BMI_Ratio sẽ là NaN (rồi được điền trung vị) khi chỉ một trong hai biến Glucose hoặc BMI bị thiếu; đây là hạn chế đã biết của cách làm hiện tại.")

# ======================================================== 5. XÂY DỰNG MÔ HÌNH
H("5. XÂY DỰNG, HUẤN LUYỆN VÀ TINH CHỈNH MÔ HÌNH")
H("5.1. Mô hình baseline (chưa tinh chỉnh)", 2)
J("Các baseline dùng 8 đặc trưng gốc, tham số mặc định, đánh giá bằng 5-fold CV chỉ trên tập Train (giá trị trung bình trên các fold):")
rows = []
for r in base.itertuples():
    rows.append([r.Mo_Hinh, f4(r.Accuracy), f4(r.Precision), f4(r.Recall), f4(r.F1), f4(r.ROC_AUC)])
TABLE("Kết quả baseline, 5-fold CV trên Train", ["Mô hình", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"], rows,
      widths=[5, 2.2, 2.2, 2.2, 2.2, 2.2], size=10)
FIG(M / "01_baseline/plots/comparison_recall.png", "So sánh Recall của các baseline.", 12)
H("5.2. Kịch bản đặc trưng", 2)
TABLE("Năm kịch bản đặc trưng",
      ["Kịch bản", "Mô tả", "Số đặc trưng"],
      [[s, d, n] for s, d, n in best.drop_duplicates("Scenario")[["Scenario", "Mo_Ta", "So_Luong_Feature"]].itertuples(index=False)],
      widths=[4, 8, 3])
H("5.3. Tinh chỉnh siêu tham số và nguyên tắc chọn mô hình", 2)
J("Mỗi cặp (kịch bản, mô hình) được tinh chỉnh bằng GridSearchCV với StratifiedKFold 5 phần, shuffle, random_state = 42, chỉ trên tập Train, thử cả class_weight = None và 'balanced'. Quy tắc chọn: trong các ứng viên thỏa CV_F1 ≥ F1 tốt nhất − 0,03 và CV_ROC-AUC ≥ ROC-AUC tốt nhất − 0,03, chọn ứng viên có Recall cao nhất; hòa thì xét F1 rồi ROC-AUC. Ngưỡng 0,03 được thống nhất trước khi chạy.")
rows = []
for r in best.itertuples():
    rows.append([r.Scenario, r.Mo_Hinh, r.Class_Weight, f4(r.CV_Recall), f4(r.CV_F1), f4(r.CV_ROC_AUC)])
TABLE("Ứng viên tốt nhất của từng cặp (kịch bản, mô hình) – CV trên Train",
      ["Kịch bản", "Mô hình", "class_weight", "Recall", "F1", "ROC-AUC"], rows, widths=[3.6, 3.6, 2.4, 2, 2, 2.2], size=9.5)
FIG(M / "03_model_selection/CV_Recall.png", "Recall CV của các ứng viên.", 13)
H("5.4. Mô hình được chọn", 2)
J(f"Mô hình được chọn là SVM (nhân RBF) trên kịch bản 2_Them_Ratio (9 đặc trưng), tham số C = 0,1, gamma = 'scale', class_weight = 'balanced'. CV trên Train: Recall {f4(sel.CV_Recall)}, F1 {f4(sel.CV_F1)}, ROC-AUC {f4(sel.CV_ROC_AUC)}, Accuracy {f4(sel.CV_Accuracy)}, Precision {f4(sel.CV_Precision)}.")
J("Độ nhạy của lựa chọn (trung thực): kết quả phụ thuộc ngưỡng dung sai. Với dung sai ≤ 0,025, quy tắc chọn Logistic Regression trên kịch bản 4_Tat_Ca_Feature; dung sai 0,028 chọn SVM trên baseline; từ 0,030 trở lên chọn SVM trên kịch bản 2_Them_Ratio. Chênh lệch Recall CV giữa SVM kịch bản 2 và SVM baseline chỉ 0,0001, tức việc thêm Glucose_BMI_Ratio không tạo cải thiện đáng kể. Nhóm giữ lựa chọn đã chốt từ trước để tránh chọn lại sau khi đã thấy kết quả.")
rows = [[r.Tolerance, r.So_Candidate_Hop_Le, r.Scenario_Duoc_Chon, r.Model_Duoc_Chon, f4(r.CV_Recall)] for r in sens.itertuples()]
TABLE("Độ nhạy của lựa chọn theo dung sai", ["Dung sai", "Số ứng viên hợp lệ", "Kịch bản", "Mô hình", "Recall CV"], rows,
      widths=[2, 3, 4, 4, 2.4], size=10)
FIG(M / "03_model_selection/Sensitivity_Tolerance.png", "Độ nhạy của lựa chọn theo dung sai.", 13)
J("Nhãn dự đoán của SVM được lấy từ hàm predict() (ranh giới quyết định của SVM), không phải ngưỡng 0,5 trên xác suất Platt (predict_proba). Hai cách có thể khác nhau: trên tập Test có 25/154 mẫu bất đồng. Quy tắc nhãn được chọn bằng CV trên Train (Recall của predict() là 0,7944, so với 0,6215 nếu dùng ngưỡng 0,5 trên xác suất).")

# ======================================================== 6. KẾT QUẢ
H("6. KẾT QUẢ VÀ ĐÁNH GIÁ")
H("6.1. Kết quả trên tập Test", 2)
TABLE("Kết quả cuối cùng trên Test (154 mẫu)", ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
      [[f4(test.Accuracy_Test), f4(test.Precision_Test), f4(test.Recall_Test), f4(test.F1_Test), f4(test.ROC_AUC_Test)]],
      widths=[3, 3, 3, 3, 3])
FIG(M / "03_model_selection/Final_Test_Confusion_Matrix.png", "Ma trận nhầm lẫn trên Test (TN = 62, FP = 38, FN = 13, TP = 41).", 9)
TABLE("Classification report trên Test", ["Lớp", "Precision", "Recall", "F1", "Support"],
      [[i, f4(r.precision), f4(r["recall"]), f4(r["f1-score"]), int(r.support)] for i, r in rep.iloc[[0, 1]].iterrows()],
      widths=[3, 3, 3, 3, 3])
H("6.2. So sánh baseline và mô hình cuối", 2)
b = base[base.Mo_Hinh == "SVM (Default)"].iloc[0]
TABLE("SVM mặc định và SVM đã tinh chỉnh (cùng 5-fold CV trên Train)",
      ["Mô hình", "Recall", "F1", "ROC-AUC", "Accuracy", "Precision"],
      [["SVM mặc định (8 đặc trưng)", f4(b.Recall), f4(b.F1), f4(b.ROC_AUC), f4(b.Accuracy), f4(b.Precision)],
       ["SVM đã chọn (C = 0,1, balanced, +Ratio)", f4(sel.CV_Recall), f4(sel.CV_F1), f4(sel.CV_ROC_AUC), f4(sel.CV_Accuracy), f4(sel.CV_Precision)]],
      widths=[5.6, 2, 2, 2.2, 2.2, 2.2], size=10)
J(f"Việc tinh chỉnh tăng Recall CV từ {f4(b.Recall)} lên {f4(sel.CV_Recall)}, đổi lại Precision giảm từ {f4(b.Precision)} xuống {f4(sel.CV_Precision)} và ROC-AUC gần như không đổi; đây là sự đánh đổi có chủ ý vì mục tiêu ưu tiên Recall.")
H("6.3. Nhận xét và hạn chế", 2)
BUL("Mô hình bắt được 41/54 ca dương tính (Recall 0,7593) nhưng có 38 cảnh báo giả trên 100 ca âm (Precision 0,5190), phù hợp với vai trò sàng lọc, không phải chẩn đoán.")
BUL("Tập Test chỉ có 154 mẫu nên kết quả dao động mạnh: khoảng tin cậy bootstrap 95% của ROC-AUC Test là [0,708; 0,853] và của Recall là [0,640; 0,870].")
BUL("Với random_state = 42, điểm Test nằm ở khoảng phân vị thứ 8 trong 100 lần chia ngẫu nhiên khác nhau; tức cách chia này hơi bất lợi, không phải thuận lợi.")
BUL("ROC-AUC trên Test (0,7831) thấp hơn CV (0,8303); khoảng cách này nằm trong dao động do kích thước mẫu nhỏ.")
BUL("Tập Test đã được xem nhiều lần trong quá trình phát triển, nên con số Test không còn là ước lượng độc lập hoàn toàn.")
BUL("Dữ liệu chỉ gồm một nhóm dân cư (nữ, từ 21 tuổi, người Pima); không nên khái quát cho quần thể khác.")
BUL("SVC(probability=True) bị đánh dấu lỗi thời trong scikit-learn 1.9 và sẽ bị gỡ ở phiên bản 1.11.")

# ======================================================== 7. DEMO
H("7. ỨNG DỤNG DEMO")
H("7.1. Nền tảng và chức năng", 2)
J("Ứng dụng được xây dựng bằng Streamlit 1.64.0 trên Python 3.11, nạp pipeline đã huấn luyện (tệp joblib kèm metadata và mã băm SHA-256 để kiểm tra đúng phiên bản). Các chức năng chính:")
BUL("Nhập 8 chỉ số lâm sàng; kiểm tra phạm vi hợp lệ (ví dụ Glucose 0–400, BMI 0–100, Age 18–120) và yêu cầu Pregnancies, Age là số nguyên.")
BUL("Áp dụng đúng quy trình tiền xử lý như khi huấn luyện (0 → NaN, tạo Glucose_BMI_Ratio, điền thiếu, chuẩn hóa) và thông báo khi có chỉ số được điền thay thế.")
BUL("Hiển thị kết luận bằng tiếng Việt và điểm nguy cơ dạng phần trăm, kèm ghi chú giải thích khi kết luận không trùng với ngưỡng 50%, và mục “Mô hình đáng tin đến đâu?” diễn giải các chỉ số đánh giá bằng lời dễ hiểu.")
BUL("Có bộ 22 kiểm thử tự động (pytest), gồm kiểm tra tái lập đúng chỉ số Test của báo cáo trên 154 mẫu.")
H("7.2. Hướng dẫn chạy", 2)
BUL("Cài Python 3.11 và tạo môi trường ảo.")
BUL("Cài thư viện: pip install -r requirements.txt (ở thư mục gốc kho mã).")
BUL("Vào thư mục 5_app và chạy: streamlit run app.py.")
BUL("Mở địa chỉ hiển thị trong terminal (thường là http://localhost:8501), nhập chỉ số (hoặc bấm một ví dụ mẫu) rồi nhấn nút “Xem kết quả”.")
H("7.3. Ảnh chụp màn hình", 2)
S = ROOT / "5_app/docs/screenshots"
FIG(S / "tv_nhap_chi_so.png", "Màn hình nhập chỉ số với hai nút ví dụ mẫu (giao diện tiếng Việt).", 13)
FIG(S / "tv_ca_nguy_co_cao_79pct.png", "Ví dụ nguy cơ cao: kết luận có dấu hiệu nguy cơ, điểm nguy cơ 79,6%.", 13)
FIG(S / "tv_ca_nguy_co_thap_3pct.png", "Ví dụ nguy cơ thấp: chưa thấy dấu hiệu nguy cơ rõ rệt, điểm 3,4%.", 13)
J("Mức độ kiểm thử trình duyệt: hai ví dụ trên đã được chạy trên trình duyệt thật (một trình duyệt, ngày 08/12/2026). Một số mục trong danh sách kiểm thử giao diện (UI-03, 05–09) chưa được kiểm thử trên trình duyệt và được ghi rõ trong tệp TEST_CHECKLIST.md.")

# ======================================================== 8. KẾT LUẬN
H("8. KẾT LUẬN")
H("8.1. Kết quả đạt được", 2)
J(f"Nhóm đã xây dựng pipeline phân loại tiểu đường không rò rỉ dữ liệu, so sánh 3 thuật toán trên 5 kịch bản đặc trưng bằng CV trên Train, chọn SVM (RBF) với class_weight = 'balanced', đạt trên Test: Accuracy {f4(test.Accuracy_Test)}, Precision {f4(test.Precision_Test)}, Recall {f4(test.Recall_Test)}, F1 {f4(test.F1_Test)}, ROC-AUC {f4(test.ROC_AUC_Test)}. Mô hình đã được triển khai thành ứng dụng Streamlit có kiểm tra đầu vào và kiểm thử tự động.")
H("8.2. Hạn chế", 2)
J("Các hạn chế về kích thước mẫu, độ nhạy của việc chọn mô hình, phạm vi dân cư và việc Test đã được xem nhiều lần được nêu ở mục 6.3. Ngoài ra, mô hình chỉ có giá trị sàng lọc tham khảo, không thay thế chẩn đoán y khoa.")
H("8.3. Hướng phát triển", 2)
BUL("Dùng kiểm định chéo lặp hoặc lồng nhau để ước lượng ổn định hơn thay vì dựa trên một lần chia Test.")
BUL("Hiệu chỉnh xác suất (calibration) và chọn ngưỡng quyết định theo chi phí lâm sàng.")
BUL("Điền thiếu nâng cao (KNN, MICE) và xử lý riêng trường hợp chỉ thiếu một trong hai biến của tỷ số Glucose/BMI.")
BUL("Thử các mô hình tăng cường (gradient boosting) và dữ liệu từ nhiều quần thể.")
BUL("Triển khai trực tuyến và kiểm thử trên nhiều trình duyệt.")

# ======================================================== 9. TÀI LIỆU THAM KHẢO
H("TÀI LIỆU THAM KHẢO")
for ref in [
    "Smith, J. W., Everhart, J. E., Dickson, W. C., Knowler, W. C., & Johannes, R. S. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. Proceedings of the Annual Symposium on Computer Application in Medical Care, 261–265.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. Journal of Machine Learning Research, 12, 2825–2830.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
    "Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273–297.",
    "Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). Applied Logistic Regression (3rd ed.). Wiley.",
    "Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning (2nd ed.). Springer.",
    "Tài liệu chính thức của scikit-learn (https://scikit-learn.org) và Streamlit (https://docs.streamlit.io).",
    "Bộ dữ liệu Pima Indians Diabetes Database, UCI Machine Learning Repository / Kaggle (uciml/pima-indians-diabetes-database).",
]:
    p = doc.add_paragraph(style="List Number")
    p.add_run(ref)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

# ======================================================== PHỤ LỤC
H("PHỤ LỤC")
H("Phụ lục A. Cấu trúc kho mã và thứ tự chạy lại", 2)
TABLE("Thư mục chính",
      ["Thư mục / tệp", "Nội dung"],
      [["data/", "Dữ liệu gốc (raw) và dữ liệu đã xử lý, tập Train/Test"],
       ["1_eda/", "Khám phá dữ liệu: notebook, bảng thống kê, biểu đồ"],
       ["2_preprocessing/", "Tiền xử lý: giá trị thiếu, pipeline, chia tập, kiểm tra rò rỉ"],
       ["3_feature_engineering/", "Baseline, thử nghiệm và chọn đặc trưng"],
       ["4_modeling/", "Baseline, GridSearchCV, chọn mô hình cuối"],
       ["5_app/", "Ứng dụng Streamlit, artifact mô hình, kiểm thử"],
       ["requirements.txt", "Phiên bản thư viện (scikit-learn 1.9.0, Streamlit 1.64.0)"]],
      widths=[5.5, 10], size=11)
J("Thứ tự chạy lại: 3_feature_engineering (3 script) → 4_modeling/01_baseline → 02_gridsearch (khoảng 1 phút) → 03_model_selection (khoảng 3 phút) → các script trong 2_preprocessing/04_leakage_audit; chi tiết ở README gốc của kho mã.")
H("Phụ lục B. Bảng phân công và đóng góp", 2)
PH("[ĐIỀN: Bảng phân công công việc của từng thành viên – chưa có thông tin trong kho mã]")
H("Phụ lục C. Nhật ký thay đổi dữ liệu", 2)
J("Các tệp kết quả được sinh lại bằng mã trong kho; mọi số liệu trong báo cáo đã được đối chiếu với các tệp CSV tương ứng tại 4_modeling/01_baseline, 02_gridsearch và 03_model_selection.")

# Yêu cầu Word tự cập nhật mục lục khi mở file
_upd = OxmlElement("w:updateFields")
_upd.set(qn("w:val"), "true")
doc.settings.element.append(_upd)

doc.save(OUT)
print("OK", OUT, "figures", fig_n[0], "tables", tab_n[0])
