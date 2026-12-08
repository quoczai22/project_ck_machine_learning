# Đồ án Học máy – DA 02: Dự đoán bệnh tiểu đường (Pima Indians Diabetes)

Bài toán phân lớp nhị phân: dự đoán `Outcome` (1 = dương tính) từ 8 chỉ số lâm sàng của bộ dữ liệu Pima (768 mẫu, 500 lớp 0 và 268 lớp 1). Sản phẩm học tập, **không phải công cụ chẩn đoán y khoa**.

## Kết quả

Mô hình chốt: **SVM RBF** (`C=0.1`, `gamma='scale'`, `class_weight='balanced'`), kịch bản đặc trưng `2_Them_Ratio` (8 đặc trưng gốc + `Glucose_BMI_Ratio`). Chọn bằng `StratifiedKFold(5)` + `GridSearchCV` chỉ trên Train, ưu tiên Recall với ràng buộc F1 và ROC-AUC trong 0,03 so với mức tốt nhất.

| Chỉ số | CV Train (5-fold) | Test (154 mẫu) |
|---|---|---|
| Accuracy | 0,7296 | 0,6688 |
| Precision | 0,5835 | 0,5190 |
| Recall | 0,7947 | 0,7593 |
| F1 | 0,6713 | 0,6165 |
| ROC-AUC | 0,8303 | 0,7831 |

Ma trận nhầm lẫn trên Test: TN 62, FP 38, FN 13, TP 41. Khoảng cách giữa CV và Test nằm trong khoảng tin cậy bootstrap 95% của Test (AUC: 0,708 đến 0,853) vì tập Test chỉ có 154 mẫu.

## Cài đặt

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Yêu cầu Python 3.11 trở lên. `scikit-learn` được ghim đúng phiên bản đã tạo artifact; không nạp artifact bằng phiên bản khác.

## Cấu trúc thư mục

Repo gồm mã nguồn, dữ liệu (`data/`) và báo cáo (`report/`). Kết quả chạy (bảng, biểu đồ, mô hình trung gian) không nộp kèm; script tự sinh lại khi chạy.

```
.
├── data/
│   ├── raw/                Dữ liệu gốc
│   └── processed/          Dữ liệu 0 → NaN và tập Train/Test (split/)
├── 1_eda/notebooks/        Notebook khám phá dữ liệu
├── 2_preprocessing/        Tiền xử lý
│   ├── 01_missing_values/  code.txt (ô Colab): xử lý giá trị 0 → NaN
│   ├── 02_pipeline_design/ code.txt (ô Colab): thiết kế pipeline
│   ├── 03_train_test_split/ code.txt (ô Colab): chia Train/Test 80/20 phân tầng
│   └── 04_leakage_audit/   code.txt (ô Colab) và 2 script kiểm tra rò rỉ dữ liệu
├── 3_feature_engineering/
│   ├── 01_baseline_features/baseline_features.py
│   ├── 02_feature_experiments/feature_experiments.py
│   └── 03_feature_selection/feature_selection.py
├── 4_modeling/
│   ├── 01_baseline/baseline.py            3 thuật toán × 5 kịch bản đặc trưng, CV trên Train
│   ├── 02_gridsearch/gridsearch.py        GridSearchCV và so sánh class_weight
│   └── 03_model_selection/model_selection.py   Chọn mô hình cuối, đánh giá Test
├── 5_app/                  Ứng dụng Streamlit, mô hình đã lưu (artifacts/), test
├── report/                 Báo cáo cuối kỳ (Word) và script sinh báo cáo
├── requirements.txt
└── README.md
```

Ghi chú: các tệp `code.txt` là các ô chạy trên Google Colab, không phải script chạy được trực tiếp.

### Đối chiếu với danh sách việc của học phần

| Việc | Thư mục |
|---|---|
| 5 | `2_preprocessing/01_missing_values` |
| 6 | `2_preprocessing/02_pipeline_design` |
| 7 | `2_preprocessing/03_train_test_split` |
| 8 | `2_preprocessing/04_leakage_audit` |
| 9 | `3_feature_engineering/01_baseline_features` |
| 10 | `3_feature_engineering/02_feature_experiments` |
| 11 | `3_feature_engineering/03_feature_selection` |
| 13 | `4_modeling/01_baseline` |
| 14 | `4_modeling/02_gridsearch` |
| 15 | `4_modeling/03_model_selection` |
| 21–24 | `5_app` |

## Dữ liệu

Dữ liệu nằm trong `data/` và các script đọc đúng đường dẫn này (tính từ thư mục gốc của repo):

| Tệp | Dùng cho |
|---|---|
| `data/raw/pima-indians-diabetes.csv` | `gridsearch.py`, test đối chiếu 154 dòng Test trong `5_app` |
| `data/processed/pima_zero_as_nan.csv` | `baseline.py`, `model_selection.py`, hai script audit |
| `data/processed/split/X_train.csv`, `y_train.csv` (và `X_test.csv`, `y_test.csv`) | 3 script trong `3_feature_engineering` |

`data/raw/pima-indians-diabetes_with_header.csv` là bản có dòng tiêu đề của dữ liệu gốc. Các tệp trong `data/processed/` do các ô Colab trong `2_preprocessing/*/code.txt` sinh ra từ tệp gốc, không có script cục bộ tái tạo.

## Chạy lại (từ thư mục gốc của repo)

```bash
python 3_feature_engineering/01_baseline_features/baseline_features.py
python 3_feature_engineering/02_feature_experiments/feature_experiments.py
python 3_feature_engineering/03_feature_selection/feature_selection.py
python 4_modeling/01_baseline/baseline.py
python 4_modeling/02_gridsearch/gridsearch.py            # khoảng 1 phút
python 4_modeling/03_model_selection/model_selection.py  # vài phút đến hơn chục phút tùy máy
python 2_preprocessing/04_leakage_audit/train_test_pipeline_audit.py   # tùy chọn: truyền đường dẫn CSV khác
python 2_preprocessing/04_leakage_audit/cv_fold_train_audit.py
```

Mỗi script ghi kết quả vào chính thư mục của nó (các tệp này được `.gitignore` bỏ qua). `model_selection.py` sinh lại toàn bộ bảng, biểu đồ và `Selected_Model.joblib`; chạy lại cho ra đúng mô hình và chỉ số ở bảng kết quả trên. Hai script audit dùng pipeline Random Forest 8 đặc trưng để minh họa kiểm tra rò rỉ, không phải pipeline SVM cuối.

## Báo cáo

`report/Bao_Cao_Cuoi_Ky_Pima_Diabetes.docx` là báo cáo cuối kỳ. `report/build_bao_cao.py` là script đã dùng để sinh bản nháp đầu tiên; script đọc các bảng và hình kết quả (EDA, sơ đồ pipeline, ảnh giao diện) vốn không nằm trong repo, nên không chạy lại được từ repo này. Hãy chỉnh sửa trực tiếp file Word.

## Chạy ứng dụng minh họa

```bash
cd 5_app
python -m pytest -q          # 22 test (test đối chiếu 154 dòng Test cần có dữ liệu gốc, nếu không sẽ tự bỏ qua)
python -m streamlit run app.py
```

Ứng dụng nạp `artifacts/pipeline.joblib`, không huấn luyện lại. Chi tiết ở `5_app/README.md`.

## Quy ước xử lý dữ liệu (huấn luyện và dự đoán dùng chung)

1. Giá trị 0 ở `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` được coi là thiếu và đổi thành NaN. `Pregnancies = 0` là hợp lệ.
2. `Glucose_BMI_Ratio = Glucose / BMI` được tính **trước** bước impute, nên một trong hai cột thiếu thì ratio là NaN rồi được điền bằng median của Train.
3. `SimpleImputer(median)` và `StandardScaler` nằm trong `Pipeline` nên được fit lại riêng trên Train của từng fold.
4. Nhãn dự đoán lấy từ `predict()` của SVM; xác suất chỉ là thông tin kèm theo, nên có thể nằm khác phía ngưỡng 50% so với nhãn (25/154 mẫu Test).

## Hạn chế đã biết

- Tập Test (154 mẫu) đã được xem nhiều lần trong quá trình phát triển, nên chỉ số Test không phải một lần đánh giá độc lập hoàn toàn.
- Kết quả chọn mô hình nhạy với ngưỡng dung sai: với dung sai nhỏ hơn 0,03 thì candidate được chọn đổi (script `model_selection.py` sinh bảng `Sensitivity_Tolerance.csv`).
- `4_modeling/02_gridsearch` và `4_modeling/03_model_selection` dùng lưới Random Forest khác nhau nên số của Random Forest ở hai nơi lệch nhau. SVM và Logistic Regression khớp.
- Với đầu vào chỉ thiếu một trong hai cột `Glucose` hoặc `BMI`, `Glucose_BMI_Ratio` bị điền median thay vì tính từ cột còn lại.
- Từ scikit-learn 1.9, tham số `probability` của `SVC` phát cảnh báo ngừng hỗ trợ (sẽ bị gỡ ở 1.11).

## Ghi chú cho báo cáo Việc 6

Random Forest trong phần demo pipeline Việc 6/8 chỉ dùng để minh họa tiền xử lý và khả năng dự đoán. Đây không phải mô hình cuối của đồ án. Việc 6 và Việc 8 đánh giá demo bằng 5-fold CV trên Train. Việc 8 dùng Test để kiểm tra tách tập và tham số tiền xử lý, không tính chỉ số hiệu năng trên Test. Không dùng chỉ số demo để chọn hoặc kết luận hiệu năng mô hình cuối.
