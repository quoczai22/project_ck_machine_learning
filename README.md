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

Các thư mục đánh số theo đúng thứ tự của quy trình học máy.

```
.
├── data/
│   ├── raw/            Dữ liệu gốc (không tiêu đề) và bản có tiêu đề
│   └── processed/      pima_zero_as_nan.csv (0 → NaN) và split/ (X/y Train, Test)
├── 1_eda/              Khám phá dữ liệu
│   ├── notebooks/      EDA.ipynb và các notebook đọc/kiểm tra dữ liệu
│   ├── reports/        Bảng thống kê, tương quan, số giá trị 0, SHA-256 của dữ liệu
│   └── figures/        Biểu đồ phân phối, boxplot, nhãn, tương quan
├── 2_preprocessing/    Tiền xử lý
│   ├── 01_missing_values/   Quyết định xử lý giá trị 0 → NaN
│   ├── 02_pipeline_design/  Sơ đồ pipeline, kiểm tra tác động của giá trị 0
│   ├── 03_train_test_split/ Chia 80/20 phân tầng, biên bản kiểm tra
│   └── 04_leakage_audit/    Script và log kiểm tra rò rỉ dữ liệu
├── 3_feature_engineering/
│   ├── 01_baseline_features/    Baseline trên đặc trưng gốc
│   ├── 02_feature_experiments/  Thử nghiệm các nhóm đặc trưng mới
│   └── 03_feature_selection/    Chọn đặc trưng (chỉ dùng Train)
├── 4_modeling/
│   ├── 01_baseline/        3 thuật toán × 5 kịch bản đặc trưng, CV trên Train
│   ├── 02_gridsearch/      GridSearchCV và so sánh class_weight
│   └── 03_model_selection/ Chọn mô hình cuối, đánh giá Test, lưu Selected_Model.joblib
├── 5_app/              Ứng dụng Streamlit, artifact mô hình, test, tài liệu demo
├── docs/               Biên bản review, tài liệu lý thuyết
├── requirements.txt
└── README.md
```

Ghi chú: các tệp `code.txt` trong `2_preprocessing/` là các ô chạy trên Google Colab, không phải script chạy được.

### Đối chiếu với danh sách việc của học phần

| Việc | Thư mục mới |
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

## Chạy lại (từ thư mục gốc của repo)

```bash
python 3_feature_engineering/01_baseline_features/baseline_features.py
python 3_feature_engineering/02_feature_experiments/feature_experiments.py
python 3_feature_engineering/03_feature_selection/feature_selection.py
python 4_modeling/01_baseline/baseline.py
python 4_modeling/02_gridsearch/gridsearch.py            # khoảng 1 phút
python 4_modeling/03_model_selection/model_selection.py  # khoảng 3 phút
python 2_preprocessing/04_leakage_audit/train_test_pipeline_audit.py   # tùy chọn: truyền đường dẫn CSV khác
python 2_preprocessing/04_leakage_audit/cv_fold_train_audit.py
```

Mỗi script ghi kết quả vào chính thư mục của nó. `model_selection.py` sinh lại toàn bộ bảng, biểu đồ và `Selected_Model.joblib`; chạy lại cho ra đúng mô hình và chỉ số ở bảng trên. Hai script audit dùng pipeline Random Forest 8 đặc trưng để minh họa kiểm tra rò rỉ, không phải pipeline SVM cuối.

## Chạy ứng dụng minh họa

```bash
cd 5_app
python -m pytest -q          # 22 test, gồm đối chiếu 154 dòng Test với chỉ số ở trên
python -m streamlit run app.py
```

Ứng dụng nạp `artifacts/pipeline.joblib`, không huấn luyện lại. Chi tiết, kết quả kiểm thử và checklist ở `5_app/README.md`, `5_app/TEST_RESULT.txt`, `5_app/docs/TEST_CHECKLIST.md`.

## Quy ước xử lý dữ liệu (huấn luyện và dự đoán dùng chung)

1. Giá trị 0 ở `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` được coi là thiếu và đổi thành NaN. `Pregnancies = 0` là hợp lệ.
2. `Glucose_BMI_Ratio = Glucose / BMI` được tính **trước** bước impute, nên một trong hai cột thiếu thì ratio là NaN rồi được điền bằng median của Train.
3. `SimpleImputer(median)` và `StandardScaler` nằm trong `Pipeline` nên được fit lại riêng trên Train của từng fold.
4. Nhãn dự đoán lấy từ `predict()` của SVM; xác suất chỉ là thông tin kèm theo, nên có thể nằm khác phía ngưỡng 50% so với nhãn (25/154 mẫu Test).

## Hạn chế đã biết

- Tập Test (154 mẫu) đã được xem nhiều lần trong quá trình phát triển, nên chỉ số Test không phải một lần đánh giá độc lập hoàn toàn.
- Kết quả chọn mô hình nhạy với ngưỡng dung sai: với dung sai nhỏ hơn 0,03 thì candidate được chọn đổi (xem `4_modeling/03_model_selection/Sensitivity_Tolerance.csv`).
- `4_modeling/02_gridsearch` và `4_modeling/03_model_selection` dùng lưới Random Forest khác nhau nên số của Random Forest ở hai nơi lệch nhau. SVM và Logistic Regression khớp.
- Với đầu vào chỉ thiếu một trong hai cột `Glucose` hoặc `BMI`, `Glucose_BMI_Ratio` bị điền median thay vì tính từ cột còn lại.
- Từ scikit-learn 1.9, tham số `probability` của `SVC` phát cảnh báo ngừng hỗ trợ (sẽ bị gỡ ở 1.11).

## Ghi chú cho báo cáo Việc 6

Random Forest trong phần demo pipeline Việc 6/8 chỉ dùng để minh họa tiền xử lý và khả năng dự đoán. Đây không phải mô hình cuối của đồ án. Việc 6 và Việc 8 đánh giá demo bằng 5-fold CV trên Train. Việc 8 dùng Test để kiểm tra tách tập và tham số tiền xử lý, không tính chỉ số hiệu năng trên Test. Không dùng chỉ số demo để chọn hoặc kết luận hiệu năng mô hình cuối.
