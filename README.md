# DA 02 – Dự đoán nguy cơ tiểu đường (Pima Indians Diabetes)

Đồ án cuối kỳ môn Học máy. Bài toán phân loại nhị phân: dự đoán `Outcome` (1 = được ghi nhận mắc tiểu đường) từ 8 chỉ số lâm sàng của bộ dữ liệu Pima (768 mẫu: 500 lớp 0, 268 lớp 1). Gồm quy trình xử lý dữ liệu, so sánh 3 thuật toán (Logistic Regression, Random Forest, SVM), chọn mô hình cuối và ứng dụng web Streamlit để demo.

Đây là sản phẩm học tập, **không phải công cụ chẩn đoán y khoa**.

## Thông tin nhóm

Môn Học máy (mã học phần 010110103604), Khoa Công nghệ thông tin, Trường Đại học Công Thương TP. Hồ Chí Minh. Giảng viên hướng dẫn: Nguyễn Thị Huyền Trang. **Nhóm 9**:

| Thành viên | MSSV |
|---|---|
| Trịnh Hữu Kiến Quốc (nhóm trưởng) | 2001240399 |
| Đoàn Tô Gia Bảo | 2001240026 |
| Nguyễn Tấn Kỳ | 2001240240 |
| Nguyễn Tấn Hiệu | 2001240137 |
| Phạm Khắc Tùng | 2001240542 |
| Đào Sỹ Luân | 2001240265 |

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

## Cài đặt

Yêu cầu Python 3.11 trở lên.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

`scikit-learn` được ghim đúng phiên bản (1.9.0) đã tạo mô hình lưu sẵn; không nạp mô hình bằng phiên bản khác.

## Cấu trúc thư mục

Các thư mục đánh số theo thứ tự của quy trình. Kết quả chạy (bảng, biểu đồ, mô hình trung gian) không nằm trong repo; mỗi script tự sinh lại vào thư mục của nó.

```
.
├── data/
│   ├── raw/                     Dữ liệu gốc
│   └── processed/               Dữ liệu 0 → NaN và tập Train/Test (split/)
├── 1_eda/notebooks/             Khám phá dữ liệu
├── 2_preprocessing/             Tiền xử lý
│   ├── 01_missing_values/       Việc 5: xử lý giá trị 0 → NaN
│   ├── 02_pipeline_design/      Việc 6: thiết kế pipeline
│   ├── 03_train_test_split/     Việc 7: chia Train/Test 80/20, phân tầng
│   └── 04_leakage_audit/        Việc 8: kiểm tra rò rỉ dữ liệu (2 script)
├── 3_feature_engineering/
│   ├── 01_baseline_features/    Việc 9
│   ├── 02_feature_experiments/  Việc 10
│   └── 03_feature_selection/    Việc 11
├── 4_modeling/
│   ├── 01_baseline/             Việc 13: 3 thuật toán × 5 kịch bản đặc trưng, CV trên Train
│   ├── 02_gridsearch/           Việc 14: GridSearchCV, so sánh class_weight
│   └── 03_model_selection/      Việc 15: chọn mô hình cuối, đánh giá Test
├── 5_app/                       Việc 21–24: ứng dụng Streamlit, mô hình đã lưu, test
├── report/                      Báo cáo cuối kỳ (Word)
├── requirements.txt
└── README.md
```

Các tệp `code.txt` trong `2_preprocessing/` là các ô chạy trên Google Colab, không phải script chạy trực tiếp.

## Dữ liệu

Các script đọc dữ liệu theo đúng đường dẫn sau (tính từ thư mục gốc của repo):

| Tệp | Dùng cho |
|---|---|
| `data/raw/pima-indians-diabetes.csv` | `gridsearch.py`, test đối chiếu 154 dòng Test trong `5_app` |
| `data/processed/pima_zero_as_nan.csv` | `baseline.py`, `model_selection.py`, hai script audit |
| `data/processed/split/X_train.csv`, `y_train.csv` (và `X_test.csv`, `y_test.csv`) | 3 script trong `3_feature_engineering` |

Các tệp trong `data/processed/` được sinh bởi các ô Colab trong `2_preprocessing/*/code.txt` từ tệp gốc; không có script cục bộ tái tạo chúng.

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

`model_selection.py` sinh lại các bảng, biểu đồ và `Selected_Model.joblib`; chạy lại cho ra đúng mô hình và chỉ số ở bảng kết quả. Hai script audit dùng pipeline Random Forest 8 đặc trưng để minh họa kiểm tra rò rỉ, không phải pipeline SVM cuối.

## Chạy ứng dụng demo

```bash
cd 5_app
pip install -r requirements.txt     # tùy chọn: chỉ cài thư viện cần cho ứng dụng
python -m pytest -q                 # 22 test; test đối chiếu 154 dòng Test cần data/raw, thiếu thì tự bỏ qua
python -m streamlit run app.py
```

Mở địa chỉ Streamlit in ra (thường là `http://localhost:8501`). Ứng dụng nạp `artifacts/pipeline.joblib`, không huấn luyện lại, nên chạy được mà không cần `data/`. Nhập 8 chỉ số hoặc bấm một ví dụ mẫu, rồi bấm "Xem kết quả".

## Quy ước xử lý dữ liệu (huấn luyện và dự đoán dùng chung)

1. Giá trị 0 ở `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` được coi là thiếu và đổi thành NaN. `Pregnancies = 0` là hợp lệ.
2. `Glucose_BMI_Ratio = Glucose / BMI` được tính **trước** bước điền thiếu.
3. `SimpleImputer(median)` và `StandardScaler` nằm trong `Pipeline` nên được fit riêng trên Train của từng fold, tránh rò rỉ dữ liệu.
4. Nhãn dự đoán lấy từ `predict()` của SVM, không áp ngưỡng 0,5 lên xác suất. Vì vậy xác suất có thể nằm khác phía ngưỡng 50% so với nhãn (25/154 mẫu Test).

## Hạn chế đã biết

- Tập Test (154 mẫu) đã được xem nhiều lần trong quá trình phát triển, nên chỉ số Test không phải một lần đánh giá hoàn toàn độc lập.
- Việc chọn mô hình nhạy với ngưỡng dung sai: với dung sai nhỏ hơn 0,03 thì ứng viên được chọn thay đổi (`model_selection.py` sinh bảng `Sensitivity_Tolerance.csv`).
- `02_gridsearch` và `03_model_selection` dùng lưới Random Forest khác nhau nên số của Random Forest ở hai nơi lệch nhau; SVM và Logistic Regression khớp.
- Khi đầu vào chỉ thiếu một trong hai cột `Glucose` hoặc `BMI`, `Glucose_BMI_Ratio` bị điền median thay vì tính từ cột còn lại.
- Từ scikit-learn 1.9, tham số `probability` của `SVC` phát cảnh báo ngừng hỗ trợ (sẽ bị gỡ ở 1.11).
- Phép chia Train/Test với `random_state=42` thuộc nhóm bất lợi: qua 100 phép chia 80/20 phân tầng, ROC-AUC Test trung bình khoảng 0,823 và seed 42 nằm ở khoảng phân vị 4–16% thấp nhất. Mức giảm từ CV (0,830) xuống Test (0,783) phần nào do Test seed 42 khó, không hẳn do quá khớp.
- Trong 13 ca bỏ sót (FN), phần lớn thiếu `SkinThickness` hoặc `Insulin` (đã điền median) nên không có tín hiệu để nhận ra; Recall là 19/21 khi không có trường nào bị điền khuyết và 22/33 khi có ít nhất một trường bị điền khuyết. Số ca nhỏ nên chỉ mang tính mô tả, không kết luận nhân quả.
- Dữ liệu chỉ gồm một nhóm dân cư (nữ từ 21 tuổi, người Pima), không nên khái quát cho nhóm khác.

## Ghi chú về Việc 6 và Việc 8

Random Forest trong phần demo pipeline của Việc 6 và Việc 8 chỉ dùng để minh họa tiền xử lý, không phải mô hình cuối. Hai việc này đánh giá bằng 5-fold CV trên Train; Việc 8 dùng Test chỉ để kiểm tra việc tách tập, không tính chỉ số hiệu năng trên Test. Không dùng các chỉ số này để chọn hay kết luận hiệu năng mô hình cuối.
