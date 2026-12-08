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

| Thư mục / file | Nội dung |
|---|---|
| `Pima-Indians-Diabetes/` | Dữ liệu gốc (`data/raw`), notebook EDA, bảng thống kê và biểu đồ khám phá |
| `Tien_Xu_Li/Viec_5` đến `Viec_8` | Tiền xử lý: 0 thành NaN, chia Train/Test 80/20, kiểm tra phân tầng và rò rỉ. `code.txt` là các ô chạy trên Google Colab, không phải script |
| `Feature_Engineering/Viec9` đến `Viec11` | Baseline, thử nghiệm đặc trưng, chọn đặc trưng (chỉ Train) |
| `Model/Viec13` | Baseline 3 thuật toán × 5 kịch bản đặc trưng, CV trên Train |
| `Model/Viec14` | GridSearchCV và so sánh `class_weight` |
| `Model/Viec15` | Chọn candidate cuối, đánh giá Test, lưu `Viec15_Selected_Model.joblib` |
| `Deployment_Viec21_24/` | Artifact, ứng dụng Streamlit, test, tài liệu demo |
| `train_test_pipeline_audit.py`, `cv_fold_train_audit.py` | Script audit tách tập và CV (pipeline minh họa Random Forest 8 đặc trưng, không phải pipeline SVM cuối) |
| `docs/` | Biên bản review tổng hợp |

## Chạy lại (từ thư mục gốc của repo)

```bash
python Feature_Engineering/Viec9/viec9_baseline.py
python Feature_Engineering/Viec10/viec10_experiments.py
python Feature_Engineering/Viec11/viec11_feature_selection.py
python Model/Viec13/viec13_baseline.py
python Model/Viec14/viec14_gridsearch.py           # khoảng 1 phút
python Model/Viec15/viec15_model_selection.py      # khoảng 3 phút
python train_test_pipeline_audit.py                # tùy chọn: truyền đường dẫn CSV khác làm đối số
python cv_fold_train_audit.py
```

Script ghi kết quả vào chính thư mục của nó. `viec15_model_selection.py` sinh lại toàn bộ bảng, biểu đồ và `Viec15_Selected_Model.joblib`; chạy lại cho ra đúng mô hình và chỉ số ở bảng trên.

## Chạy ứng dụng minh họa

```bash
cd Deployment_Viec21_24
python -m pytest -q          # 21 test, gồm đối chiếu 154 dòng Test với chỉ số ở trên
python -m streamlit run app.py
```

Ứng dụng nạp `artifacts/pipeline.joblib`, không huấn luyện lại. Chi tiết, kết quả kiểm thử và checklist ở `Deployment_Viec21_24/README.md`, `TEST_RESULT.txt`, `docs/TEST_CHECKLIST.md`.

## Quy ước xử lý dữ liệu (huấn luyện và dự đoán dùng chung)

1. Giá trị 0 ở `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI` được coi là thiếu và đổi thành NaN. `Pregnancies = 0` là hợp lệ.
2. `Glucose_BMI_Ratio = Glucose / BMI` được tính **trước** bước impute, nên một trong hai cột thiếu thì ratio là NaN rồi được điền bằng median của Train.
3. `SimpleImputer(median)` và `StandardScaler` nằm trong `Pipeline` nên được fit lại riêng trên Train của từng fold.
4. Nhãn dự đoán lấy từ `predict()` của SVM; xác suất chỉ là thông tin kèm theo, nên có thể nằm khác phía ngưỡng 50% so với nhãn (25/154 mẫu Test).

## Hạn chế đã biết

- Tập Test (154 mẫu) đã được xem nhiều lần trong quá trình phát triển, nên chỉ số Test không phải một lần đánh giá độc lập hoàn toàn.
- Kết quả chọn mô hình nhạy với ngưỡng dung sai: với dung sai nhỏ hơn 0,03 thì candidate được chọn đổi (xem `Model/Viec15/Viec15_Sensitivity_Tolerance.csv`).
- `Model/Viec14` và `Model/Viec15` dùng lưới Random Forest khác nhau nên số của Random Forest ở hai nơi lệch nhau. SVM và Logistic Regression khớp.
- Với đầu vào chỉ thiếu một trong hai cột `Glucose` hoặc `BMI`, `Glucose_BMI_Ratio` bị điền median thay vì tính từ cột còn lại.
- Từ scikit-learn 1.9, tham số `probability` của `SVC` phát cảnh báo ngừng hỗ trợ (sẽ bị gỡ ở 1.11).

## Ghi chú cho báo cáo Việc 6

Random Forest trong phần demo pipeline Việc 6/8 chỉ dùng để minh họa tiền xử lý và khả năng dự đoán. Đây không phải mô hình cuối của đồ án. Việc 6 và Việc 8 đánh giá demo bằng 5-fold CV trên Train. Việc 8 dùng Test để kiểm tra tách tập và tham số tiền xử lý, không tính chỉ số hiệu năng trên Test. Không dùng chỉ số demo để chọn hoặc kết luận hiệu năng mô hình cuối.
