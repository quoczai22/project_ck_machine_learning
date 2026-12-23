# DA 02 – Dự đoán nguy cơ tiểu đường (Pima Indians Diabetes)

Đồ án cuối kỳ môn Học máy, Nhóm 9. Bài toán phân loại nhị phân: dự đoán `Outcome` (1 = được ghi nhận mắc tiểu đường) từ 8 chỉ số lâm sàng của bộ dữ liệu Pima (768 mẫu: 500 lớp 0, 268 lớp 1). Repo gồm quy trình xử lý dữ liệu, so sánh 3 thuật toán (Logistic Regression, Random Forest, SVM), chọn mô hình cuối và ứng dụng web Streamlit để demo.

Đây là sản phẩm học tập, **không phải công cụ chẩn đoán y khoa**. Repo chỉ chứa mã nguồn, dữ liệu và ứng dụng; báo cáo Word và slide được nộp riêng.

## Demo trực tuyến

Ứng dụng đã được triển khai trên Streamlit Community Cloud, mở bằng trình duyệt, không cần cài đặt: https://projectckmachinelearning-ww9sz2jyuzwtdrzf5jwlsy.streamlit.app/

## Chạy nhanh ứng dụng demo

Yêu cầu Python 3.11 trở lên.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd 5_app
python -m streamlit run app.py
```

Mở địa chỉ Streamlit in ra (thường là `http://localhost:8501`), nhập 8 chỉ số hoặc bấm một ví dụ mẫu rồi bấm "Xem kết quả". Ứng dụng nạp sẵn `artifacts/pipeline.joblib`, không huấn luyện lại nên không cần thư mục `data/`.

`scikit-learn` được ghim đúng phiên bản (1.9.0) đã tạo mô hình lưu sẵn; không nạp mô hình bằng phiên bản khác.

## Kết quả

Mô hình chốt: **SVM nhân RBF** (`C=0.1`, `gamma='scale'`, `class_weight='balanced'`) trên 9 đặc trưng (8 chỉ số gốc + `Glucose_BMI_Ratio`). Mô hình được chọn bằng `StratifiedKFold(5)` + `GridSearchCV` chỉ trên tập Train, ưu tiên Recall với ràng buộc F1 và ROC-AUC không thấp hơn mức tốt nhất quá 0,03.

| Chỉ số | CV Train (5-fold) | Test (154 mẫu) |
|---|---|---|
| Accuracy | 0,7296 | 0,6688 |
| Precision | 0,5835 | 0,5190 |
| Recall | 0,7947 | 0,7593 |
| F1 | 0,6713 | 0,6165 |
| ROC-AUC | 0,8303 | 0,7831 |

Ma trận nhầm lẫn trên Test: TN 62, FP 38, FN 13, TP 41. Tập Test nhỏ nên kết quả dao động mạnh: khoảng tin cậy bootstrap 95% của ROC-AUC Test là 0,708 đến 0,853 và của Recall là 0,640 đến 0,870 (chỉ 54 ca dương tính trong Test). Chạy lại với seed khác có thể lệch ở chữ số thập phân thứ ba.

## Nhóm thực hiện

Môn Học máy (mã học phần 010110103604), Khoa Công nghệ thông tin, Trường Đại học Công Thương TP. Hồ Chí Minh. Giảng viên hướng dẫn: Nguyễn Thị Huyền Trang.

| Thành viên | Phần phụ trách |
|---|---|
| Trịnh Hữu Kiến Quốc (nhóm trưởng) | Chốt quy ước metric; đánh giá mô hình cuối trên Test; phân tích lỗi FN/FP; điều phối rà soát chéo; kiểm tra phần mềm; tổng hợp báo cáo |
| Đào Sỹ Luận | Khám phá và trực quan hóa dữ liệu (`1_eda`) |
| Nguyễn Tấn Kỳ | Tiền xử lý: 0 → NaN, pipeline, chia Train/Test, kiểm tra rò rỉ (`2_preprocessing`) |
| Đoàn Tô Gia Bảo | Xây dựng và chọn đặc trưng (`3_feature_engineering`) |
| Nguyễn Tấn Hiệu | Baseline, GridSearchCV, chọn mô hình, lý thuyết LR/RF/SVM (`4_modeling`) |
| Phạm Khắc Tùng | Lưu mô hình và ứng dụng Streamlit (`5_app`) |

## Cấu trúc thư mục

Các thư mục đánh số theo thứ tự của quy trình. Kết quả chạy (bảng, biểu đồ, mô hình trung gian) không nằm trong repo; mỗi script tự sinh lại vào thư mục của nó.

```
.
├── data/
│   ├── raw/                     Dữ liệu gốc
│   └── processed/               Dữ liệu 0 → NaN và tập Train/Test (split/)
├── 1_eda/notebooks/             Khám phá dữ liệu
├── 2_preprocessing/             Tiền xử lý
│   ├── 01_missing_values/       xử lý giá trị 0 → NaN
│   ├── 02_pipeline_design/      thiết kế pipeline
│   ├── 03_train_test_split/     chia Train/Test 80/20, phân tầng
│   └── 04_leakage_audit/        kiểm tra rò rỉ dữ liệu (2 script)
├── 3_feature_engineering/
│   ├── 01_baseline_features/    đặc trưng nền (baseline)
│   ├── 02_feature_experiments/  thử các kịch bản đặc trưng
│   └── 03_feature_selection/    chọn đặc trưng
├── 4_modeling/
│   ├── 01_baseline/             3 thuật toán × 5 kịch bản đặc trưng, CV trên Train
│   ├── 02_gridsearch/           GridSearchCV, so sánh class_weight
│   └── 03_model_selection/      chọn mô hình cuối, đánh giá Test
├── 5_app/                       ứng dụng Streamlit, mô hình đã lưu, test
├── requirements.txt
└── README.md
```

Các script `.py` trong `2_preprocessing/` (`missing_values.py`, `pipeline_design.py`, `split_train_test.py`, `leakage_audit_combined.py`) được viết ban đầu trên Google Colab; nay chạy được cả cục bộ (tự đọc dữ liệu trong `data/`, không cần tải tệp lên). Chạy từ thư mục bất kỳ: `python 2_preprocessing/01_missing_values/missing_values.py`; kết quả (CSV, PNG) ghi vào thư mục đang đứng.

## Dữ liệu

Các script đọc dữ liệu theo đúng đường dẫn sau (tính từ thư mục gốc của repo):

| Tệp | Dùng cho |
|---|---|
| `data/raw/pima-indians-diabetes.csv` | `gridsearch.py`, test đối chiếu 154 dòng Test trong `5_app` |
| `data/processed/pima_zero_as_nan.csv` | `baseline.py`, `model_selection.py`, hai script audit |
| `data/processed/split/X_train.csv`, `y_train.csv` (và `X_test.csv`, `y_test.csv`) | 3 script trong `3_feature_engineering` |

Các tệp trong `data/processed/` được sinh bởi các script trong `2_preprocessing/` từ tệp gốc (ví dụ `missing_values.py` tạo bản đổi 0 thành NaN).

## Chạy lại quy trình

Chạy từ thư mục gốc của repo, nên chạy theo thứ tự dưới đây. `gridsearch.py` dùng kết quả của `baseline.py` để chọn kịch bản đặc trưng (nếu chưa có thì tự dùng kịch bản baseline); `model_selection.py` chạy độc lập và tự đánh giá lại các kịch bản.

```bash
python 3_feature_engineering/01_baseline_features/baseline_features.py
python 3_feature_engineering/02_feature_experiments/feature_experiments.py
python 3_feature_engineering/03_feature_selection/feature_selection.py
python 4_modeling/01_baseline/baseline.py
python 4_modeling/02_gridsearch/gridsearch.py             # khoảng 1 phút
python 4_modeling/03_model_selection/model_selection.py   # vài phút đến hơn chục phút tùy máy
python 2_preprocessing/04_leakage_audit/train_test_pipeline_audit.py   # tùy chọn: truyền đường dẫn CSV khác
python 2_preprocessing/04_leakage_audit/cv_fold_train_audit.py
```

`model_selection.py` sinh lại các bảng, biểu đồ và `Selected_Model.joblib`; chạy lại cho ra đúng mô hình và chỉ số ở bảng kết quả. Hai script audit dùng pipeline Random Forest 8 đặc trưng để minh họa kiểm tra rò rỉ, không phải pipeline SVM cuối; Random Forest trong `02_pipeline_design` cũng chỉ để minh họa tiền xử lý. Không dùng các chỉ số của phần minh họa này để chọn hay kết luận hiệu năng mô hình cuối.

## Kiểm thử ứng dụng

```bash
cd 5_app
python -m pytest -q     # 22 test; test đối chiếu 154 dòng Test cần data/raw, thiếu thì tự bỏ qua
```

Bộ test kiểm tra đầu vào (thiếu, ngoài miền, không phải số), quy tắc 0 → thiếu, dự đoán, đối chiếu kết quả với tập Test, và chạy giao diện Streamlit bằng bộ kiểm thử của Streamlit (form mặc định, nút ví dụ mẫu, Glucose = 0). Chưa có kiểm thử trên trình duyệt thật.

## Quy ước xử lý dữ liệu (huấn luyện và dự đoán dùng chung)

1. Giá trị 0 ở `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` được coi là thiếu và đổi thành NaN. `Pregnancies = 0` là hợp lệ.
2. `Glucose_BMI_Ratio = Glucose / BMI` được tính **trước** bước điền thiếu.
3. `SimpleImputer(median)` và `StandardScaler` nằm trong `Pipeline` nên được fit riêng trên Train của từng fold, tránh rò rỉ dữ liệu.
4. Nhãn dự đoán lấy từ `predict()` của SVM, không áp ngưỡng 0,5 lên xác suất. Vì vậy xác suất có thể nằm khác phía ngưỡng 50% so với nhãn (25/154 mẫu Test).

## Hạn chế đã biết

**Đánh giá**
- Tập Test (154 mẫu) đã được xem nhiều lần trong quá trình phát triển, nên chỉ số Test không phải một lần đánh giá hoàn toàn độc lập.
- Phép chia Train/Test với `random_state=42` thuộc nhóm bất lợi: qua 100 phép chia 80/20 phân tầng, ROC-AUC Test trung bình khoảng 0,823 và seed 42 nằm ở khoảng phân vị 4–16% thấp nhất. Mức giảm từ CV (0,830) xuống Test (0,783) phần nào do Test seed 42 khó, không hẳn do quá khớp.
- Việc chọn mô hình nhạy với ngưỡng dung sai: với dung sai nhỏ hơn 0,03 thì ứng viên được chọn thay đổi (`model_selection.py` sinh bảng `Sensitivity_Tolerance.csv`).
- `02_gridsearch` và `03_model_selection` dùng lưới Random Forest khác nhau nên số của Random Forest ở hai nơi lệch nhau; SVM và Logistic Regression khớp.

**Lỗi của mô hình**
- Trong 13 ca bỏ sót (FN), phần lớn thiếu `SkinThickness` hoặc `Insulin` (đã điền median) nên không có tín hiệu để nhận ra; Recall là 19/21 khi không có trường nào bị điền khuyết và 22/33 khi có ít nhất một trường bị điền khuyết. Số ca nhỏ nên chỉ mang tính mô tả, không kết luận nhân quả.
- Khi đầu vào chỉ thiếu một trong hai cột `Glucose` hoặc `BMI`, `Glucose_BMI_Ratio` bị điền median thay vì tính từ cột còn lại.

**Dữ liệu và môi trường**
- Dữ liệu chỉ gồm một nhóm dân cư (nữ từ 21 tuổi, người Pima), không nên khái quát cho nhóm khác.
- Từ scikit-learn 1.9, tham số `probability` của `SVC` phát cảnh báo ngừng hỗ trợ (sẽ bị gỡ ở 1.11).
