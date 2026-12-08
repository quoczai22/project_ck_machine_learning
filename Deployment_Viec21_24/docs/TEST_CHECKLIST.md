# Checklist kiểm thử ứng dụng – Việc 23

## A. Kiểm thử tự động

Chạy `pytest -q`. Các test bao gồm:

- [ ] Nạp được `pipeline.joblib` và đúng scenario / model đã chốt.
- [ ] Tạo đúng 9 cột và đúng thứ tự feature trong artifact.
- [ ] Tính `Glucose_BMI_Ratio` đúng.
- [ ] Chuyển 0 thành NaN ở đúng 5 cột sinh lý; giữ `Pregnancies=0`.
- [ ] Từ chối giá trị ngoài khoảng kiểm tra hoặc thiếu feature.
- [ ] Chạy dự đoán end-to-end và trả Outcome 0/1 cùng xác suất trong [0,1].

## B. Kiểm thử thủ công trên trình duyệt

| ID | Thao tác | Kết quả mong đợi | Đạt |
|---|---|---|---|
| UI-01 | Mở ứng dụng | Tiêu đề, cảnh báo học tập, form 8 trường hiển thị | ☑ |
| UI-02 | Nhấn Dự đoán với giá trị mặc định | Hiện Outcome 0 hoặc 1 và xác suất | ☑ |
| UI-03 | Nhập Pregnancies = 0 | Chấp nhận giá trị 0 | ☐ |
| UI-04 | Nhập Glucose = 0 | Hiện thông báo giá trị được xem là thiếu/impute | ☐ |
| UI-05 | Nhập BMI = 0 | Không phát sinh chia cho 0; pipeline xử lý NaN | ☐ |
| UI-06 | Nhập giá trị vượt giới hạn UI | Widget không cho vượt giới hạn | ☐ |
| UI-07 | Tải lại trang và dự đoán lần nữa | Model tải lại ổn định, không huấn luyện | ☐ |
| UI-08 | Tạm đổi tên artifact rồi tải app | Hiện thông báo thiếu model, không crash im lặng | ☐ |
| UI-09 | Mở phần Thông tin mô hình | Hiện đúng SVM RBF và scenario 2 | ☐ |
| UI-10 | Kiểm tra cảnh báo y khoa | Hiện disclaimer, không khẳng định chẩn đoán | ☑ |

**Biên bản chạy trình duyệt:** Người kiểm thử: trợ lý Claude, chạy qua trình duyệt nhúng của Orca  Ngày: 08/12/2026  Hệ điều hành/trình duyệt: Windows 11, trình duyệt nhúng của Orca (Streamlit 1.64.0, scikit-learn 1.9.0)

Đã đánh dấu: UI-01, UI-02, UI-10. Các mục UI-03 đến UI-09 chưa chạy trên trình duyệt (một số đã có test tự động tương ứng, xem `TEST_RESULT.txt`); người phụ trách cần chạy nốt trước buổi demo.
Ca bổ sung đã chạy trên trình duyệt: Insulin = 0 và SkinThickness = 0 (có thông báo impute); dòng Test số 532 (nhãn 1, xác suất 31,7%, có ghi chú); tất cả ô ở cận trên (Outcome 1, 50,0%). Console không có lỗi.

Ghi chú lỗi và ảnh chụp màn hình: không phát hiện lỗi. Ảnh chụp lưu ở docs/screenshots/ (ca 1, ca 3, ca 4).

> Không đánh dấu các mục UI là đạt nếu chưa thực sự chạy trên máy/trình duyệt. Các test tự động chỉ xác nhận logic Python, không thay thế kiểm thử giao diện.
