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
| UI-02 | Nhấn Xem kết quả (hoặc một ví dụ mẫu) | Hiện kết luận tiếng Việt và điểm nguy cơ | ☑ |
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
Ca đã chạy trên trình duyệt với giao diện tiếng Việt: ví dụ nguy cơ cao (kết luận có dấu hiệu nguy cơ, điểm 79,6%) và ví dụ nguy cơ thấp (chưa thấy dấu hiệu rõ rệt, điểm 3,4%), cả hai có thông báo Insulin = 0 được xem là chưa đo.

Ghi chú lỗi và ảnh chụp màn hình: không phát hiện lỗi. Ảnh chụp lưu ở docs/screenshots/ (ca 1, ca 3, ca 4).

> Không đánh dấu các mục UI là đạt nếu chưa thực sự chạy trên máy/trình duyệt. Các test tự động chỉ xác nhận logic Python, không thay thế kiểm thử giao diện.
