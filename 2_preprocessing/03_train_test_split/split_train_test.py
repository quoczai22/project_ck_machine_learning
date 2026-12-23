"""Việc 7: chia Train/Test 80/20 có phân tầng (random_state = 42) và kiểm tra tỷ lệ lớp, tính độc lập giữa hai tập.

Nguồn gốc: mã được viết và chạy dưới dạng các ô trên Google Colab, sau đó gom thành tệp .py này.
Chạy cục bộ: python split_train_test.py (đầu vào mặc định: data/processed/pima_zero_as_nan.csv; kết quả ghi vào thư mục đang chạy).
"""
# ==============================================================================
# VIỆC 7: TRAIN/TEST SPLIT (STRATIFY)
# TEST KÍCH THƯỚC + KIỂM TRA ĐỘC LẬP
# TARGET COLUMN: OUTCOME
# ==============================================================================

import pandas as pd
import numpy as np

try:
    from IPython.display import display  # có sẵn trong Colab/Jupyter
except ImportError:
    display = print  # chạy bằng python thường: in bảng ra màn hình

import io
import hashlib
import time
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

try:
    from google.colab import files  # chạy trên Google Colab: hộp thoại tải tệp lên
except ImportError:
    # Chạy cục bộ: thay hộp thoại bằng đọc thẳng tệp trong repo (có thể đổi bằng biến môi trường PIMA_INPUT).
    import os
    from pathlib import Path

    class files:  # giả lập tối thiểu hai hàm upload() và download() của Colab
        @staticmethod
        def upload():
            path = Path(os.environ.get("PIMA_INPUT", Path(__file__).resolve().parents[2] / "data/processed/pima_zero_as_nan.csv"))
            return {path.name: path.read_bytes()}

        @staticmethod
        def download(name):
            print(f"(chạy cục bộ) kết quả đã ghi vào thư mục đang chạy: {name}")
from sklearn.model_selection import train_test_split


print("=" * 70)
print("TRAIN/TEST SPLIT + TEST KÍCH THƯỚC + KIỂM TRA ĐỘC LẬP")
print("=" * 70)


# ==============================================================================
# BƯỚC 1: ĐỌC DỮ LIỆU ĐÃ XỬ LÝ NaN (TỪ VIỆC 5)
# ==============================================================================

print("\n>>> BƯỚC 1: Tải lên file pima_indians_zero_as_missing_NaN.csv")

uploaded = files.upload()

if not uploaded:
    raise RuntimeError("Chưa chọn file CSV!")

filename = next(iter(uploaded.keys()))

run_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
start_time = time.perf_counter()
input_file_bytes = uploaded[filename]
dataset_sha256 = hashlib.sha256(input_file_bytes).hexdigest()
df = pd.read_csv(io.BytesIO(input_file_bytes))

print(f">>> Đã đọc: {df.shape[0]} dòng, {df.shape[1]} cột")


# ==============================================================================
# CHUẨN HÓA TÊN CỘT MỤC TIÊU THÀNH OUTCOME
# ==============================================================================

if "Class" in df.columns and "Outcome" not in df.columns:

    df = df.rename(columns={"Class": "Outcome"})

    print(">>> Đã đổi tên cột Class thành Outcome.")

elif "Class" in df.columns and "Outcome" in df.columns:

    raise ValueError(
        "Dataset đang có cả Class và Outcome. "
        "Vui lòng kiểm tra lại dữ liệu."
    )

elif "Outcome" not in df.columns:

    raise ValueError(
        "Không tìm thấy cột mục tiêu Class hoặc Outcome."
    )

print(">>> Target column sử dụng: Outcome")


# Lưu dataset đã chuẩn hóa tên cột
normalized_file = "pima_indians_zero_as_missing_NaN_Outcome.csv"

df.to_csv(
    normalized_file,
    index=False
)

print(f">>> Đã lưu dataset chuẩn hóa: {normalized_file}")


# ==============================================================================
# KIỂM TRA DỮ LIỆU ĐÃ XỬ LÝ 0 -> NaN
# ==============================================================================

zero_cols_check = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

missing_columns = [
    col for col in zero_cols_check
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Thiếu các cột sinh lý: {missing_columns}"
    )

nan_counts = df[zero_cols_check].isna().sum()

print("\n[KIỂM TRA DỮ LIỆU ĐẦU VÀO]")
print("-" * 60)

print("Số lượng NaN ở 5 cột sinh lý:")
print(nan_counts.to_string())

print(f"Tổng số NaN: {nan_counts.sum()}")

remaining_zeros = (
    df[zero_cols_check] == 0
).sum().sum()

print(f"Số lượng giá trị 0 còn lại: {remaining_zeros}")

assert remaining_zeros == 0, (
    "LỖI: File chưa được xử lý 0 -> NaN! "
    "Vui lòng dùng file từ Việc 5."
)

print("PASS: Dữ liệu đã được xử lý 0 -> NaN.")


# ==============================================================================
# BƯỚC 2: TÁCH X - y VÀ CHIA TRAIN/TEST VỚI STRATIFY
# ==============================================================================

print("\n" + "=" * 70)
print("BƯỚC 2: TÁCH X, y VÀ CHIA TRAIN/TEST (80/20, STRATIFY)")
print("=" * 70)

X = df.drop(columns=["Outcome"])
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\n>>> Đã chia xong:")
print(f"    Train: {len(X_train)} mẫu")
print(f"    Test : {len(X_test)} mẫu")


# ==============================================================================
# BƯỚC 3: TÍNH CÁC THÔNG SỐ PHỤC VỤ KIỂM TRA
# ==============================================================================

total = len(X)

train_ratio = len(X_train) / total
test_ratio = len(X_test) / total

orig_class0 = (y == 0).sum() / len(y)
train_class0 = (y_train == 0).sum() / len(y_train)
test_class0 = (y_test == 0).sum() / len(y_test)


# ==============================================================================
# BƯỚC 4: KIỂM TRA TÍNH ĐỘC LẬP VÀ KÍCH THƯỚC
# ==============================================================================

print("\n" + "=" * 70)
print("BẮT ĐẦU KIỂM TRA 12 BÀI TEST")
print("=" * 70)


# ---- TEST 9: Index không trùng ----

train_idx = set(X_train.index)
test_idx = set(X_test.index)

overlap_idx = train_idx.intersection(test_idx)


# ---- TEST 10: Dòng Features không trùng ----
# Dùng hash để xử lý ổn định cả các dòng có NaN.

train_hashes = pd.util.hash_pandas_object(
    X_train,
    index=False
)

test_hashes = pd.util.hash_pandas_object(
    X_test,
    index=False
)

overlap_rows = set(train_hashes).intersection(
    set(test_hashes)
)


# ---- TEST 11: Kiểm tra NaN trong nhãn ----

y_train_nan = y_train.isna().sum()
y_test_nan = y_test.isna().sum()


# ---- TEST 12: Nhãn chỉ có 0 và 1 ----

train_labels_valid = set(y_train.unique()).issubset({0, 1})
test_labels_valid = set(y_test.unique()).issubset({0, 1})


# ==============================================================================
# GHI NHẬN KẾT QUẢ 12 BÀI TEST
# ==============================================================================

test_results = [

    (
        "T1",
        "Tổng Train + Test = Tổng dữ liệu gốc",
        len(X_train) + len(X_test) == total,
        f"{len(X_train)} + {len(X_test)} = {total}"
    ),

    (
        "T2",
        "y_train khớp X_train",
        len(y_train) == len(X_train),
        f"y_train = {len(y_train)}, X_train = {len(X_train)}"
    ),

    (
        "T3",
        "y_test khớp X_test",
        len(y_test) == len(X_test),
        f"y_test = {len(y_test)}, X_test = {len(X_test)}"
    ),

    (
        "T4",
        "Tỷ lệ Train xấp xỉ 80%",
        abs(train_ratio - 0.8) < 0.01,
        f"Train = {train_ratio:.2%}"
    ),

    (
        "T5",
        "Tỷ lệ Test xấp xỉ 20%",
        abs(test_ratio - 0.2) < 0.01,
        f"Test = {test_ratio:.2%}"
    ),

    (
        "T6",
        "Stratify giữ tỷ lệ lớp 0/1",
        (
            abs(train_class0 - orig_class0) < 0.02
            and abs(test_class0 - orig_class0) < 0.02
        ),
        (
            f"Gốc = {orig_class0:.2%}, "
            f"Train = {train_class0:.2%}, "
            f"Test = {test_class0:.2%}"
        )
    ),

    (
        "T7",
        "Số cột Features giống nhau",
        X_train.shape[1] == X_test.shape[1],
        f"Train = {X_train.shape[1]}, Test = {X_test.shape[1]}"
    ),

    (
        "T8",
        "Tên cột Features giống nhau",
        list(X_train.columns) == list(X_test.columns),
        (
            "Tên cột khớp hoàn toàn"
            if list(X_train.columns) == list(X_test.columns)
            else "Tên cột không khớp"
        )
    ),

    (
        "T9",
        "Index không trùng giữa Train và Test",
        len(overlap_idx) == 0,
        f"Số index trùng = {len(overlap_idx)}"
    ),

    (
        "T10",
        "Không có dòng Features trùng giữa Train và Test",
        len(overlap_rows) == 0,
        f"Số mẫu có giá trị Features trùng = {len(overlap_rows)}"
    ),

    (
        "T11",
        "Không có NaN trong nhãn",
        y_train_nan == 0 and y_test_nan == 0,
        f"NaN Train = {y_train_nan}, NaN Test = {y_test_nan}"
    ),

    (
        "T12",
        "Nhãn chỉ chứa giá trị 0 và 1",
        train_labels_valid and test_labels_valid,
        (
            f"Train = {sorted(y_train.unique())}, "
            f"Test = {sorted(y_test.unique())}"
        )
    )
]


# ==============================================================================
# IN KẾT QUẢ 12 BÀI TEST
# ==============================================================================

print("\n" + "=" * 70)
print("KẾT QUẢ 12 BÀI TEST")
print("=" * 70)

for test_id, test_name, passed, detail in test_results:

    status = "PASS" if passed else "FAIL"

    print(f"\n[{test_id}] {test_name}")
    print(f"Trạng thái: {status}")
    print(f"Chi tiết: {detail}")


n_pass = sum(
    1 for item in test_results if item[2]
)

n_fail = len(test_results) - n_pass

all_pass = n_fail == 0

print("\n" + "=" * 70)
print(f"TỔNG KẾT: {n_pass}/12 PASS - {n_fail}/12 FAIL")
print("=" * 70)


# ==============================================================================
# BƯỚC 5: BẢNG BIÊN BẢN PHÂN TẦNG
# ==============================================================================

print("\n>>> BƯỚC 5: BẢNG BIÊN BẢN PHÂN TẦNG")
print("-" * 60)

summary_df = pd.DataFrame({
    "Toàn bộ": y.value_counts().reindex([0, 1], fill_value=0),
    "Train": y_train.value_counts().reindex([0, 1], fill_value=0),
    "Test": y_test.value_counts().reindex([0, 1], fill_value=0)
})

summary_df["Tỷ lệ Train (%)"] = (
    summary_df["Train"] / len(y_train)
) * 100

summary_df["Tỷ lệ Test (%)"] = (
    summary_df["Test"] / len(y_test)
) * 100

summary_df.index.name = "Outcome"

display(summary_df)


# ==============================================================================
# BƯỚC 6: BIỂU ĐỒ MINH HỌA
# ==============================================================================

print("\n>>> BƯỚC 6: VẼ BIỂU ĐỒ MINH HỌA")
print("-" * 60)

sns.set_theme(style="whitegrid")

fig = plt.figure(figsize=(18, 12))

gs = fig.add_gridspec(
    2,
    3,
    hspace=0.4,
    wspace=0.3
)

x_labels = [
    "Khỏe mạnh (0)",
    "Bị tiểu đường (1)"
]

width = 0.35
indices = np.arange(len(x_labels))

train_counts = y_train.value_counts().reindex(
    [0, 1], fill_value=0
)

test_counts = y_test.value_counts().reindex(
    [0, 1], fill_value=0
)


# ---- BIỂU ĐỒ 1: Số lượng tuyệt đối ----

ax1 = fig.add_subplot(gs[0, 0])

ax1.bar(
    indices - width / 2,
    train_counts.values,
    width,
    label=f"Train ({len(X_train)} mẫu)",
    color="#3498db",
    edgecolor="black"
)

ax1.bar(
    indices + width / 2,
    test_counts.values,
    width,
    label=f"Test ({len(X_test)} mẫu)",
    color="#e74c3c",
    edgecolor="black"
)

ax1.set_title(
    "1. So sánh số lượng mẫu tuyệt đối",
    fontsize=12,
    fontweight="bold",
    pad=15
)

ax1.set_xticks(indices)
ax1.set_xticklabels(x_labels)
ax1.set_ylabel("Số lượng mẫu")
ax1.legend()


# ---- BIỂU ĐỒ 2: Tỷ lệ phần trăm ----

ax2 = fig.add_subplot(gs[0, 1])

train_prop = y_train.value_counts(
    normalize=True
).reindex([0, 1], fill_value=0) * 100

test_prop = y_test.value_counts(
    normalize=True
).reindex([0, 1], fill_value=0) * 100

ax2.bar(
    indices - width / 2,
    train_prop.values,
    width,
    label="Train (%)",
    color="#2ecc71",
    edgecolor="black"
)

ax2.bar(
    indices + width / 2,
    test_prop.values,
    width,
    label="Test (%)",
    color="#f39c12",
    edgecolor="black"
)

ax2.set_title(
    "2. Tỷ lệ phân bố (Kiểm chứng Stratify)",
    fontsize=12,
    fontweight="bold",
    pad=15
)

ax2.set_xticks(indices)
ax2.set_xticklabels(x_labels)
ax2.set_ylabel("Tỷ lệ (%)")
ax2.set_ylim(0, 100)
ax2.legend()


# ---- BIỂU ĐỒ 3: Tổng quan kích thước ----

ax3 = fig.add_subplot(gs[0, 2])

sizes = [
    len(X_train),
    len(X_test)
]

labels_bar = [
    f"Train\n{len(X_train)} mẫu\n({train_ratio:.1%})",
    f"Test\n{len(X_test)} mẫu\n({test_ratio:.1%})"
]

colors_bar = [
    "#3498db",
    "#e74c3c"
]

bars = ax3.bar(
    labels_bar,
    sizes,
    color=colors_bar,
    edgecolor="black",
    width=0.5
)

ax3.set_title(
    "3. Tổng quan kích thước Train/Test",
    fontsize=12,
    fontweight="bold",
    pad=15
)

ax3.set_ylabel("Số lượng mẫu")

for bar, val in zip(bars, sizes):

    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 8,
        str(val),
        ha="center",
        fontsize=13,
        fontweight="bold"
    )


# ---- BIỂU ĐỒ 4: Phân bố Glucose ----

ax4 = fig.add_subplot(gs[1, 0])

sns.kdeplot(
    data=X_train,
    x="Glucose",
    ax=ax4,
    label="Train",
    color="#3498db",
    fill=True,
    alpha=0.4
)

sns.kdeplot(
    data=X_test,
    x="Glucose",
    ax=ax4,
    label="Test",
    color="#e74c3c",
    fill=True,
    alpha=0.4
)

ax4.set_title(
    "4. Phân bố Glucose (Train vs Test)",
    fontsize=12,
    fontweight="bold",
    pad=15
)

ax4.set_xlabel("Glucose")
ax4.set_ylabel("Mật độ")
ax4.legend()


# ---- BIỂU ĐỒ 5: Phân bố BMI ----

ax5 = fig.add_subplot(gs[1, 1])

sns.kdeplot(
    data=X_train,
    x="BMI",
    ax=ax5,
    label="Train",
    color="#3498db",
    fill=True,
    alpha=0.4
)

sns.kdeplot(
    data=X_test,
    x="BMI",
    ax=ax5,
    label="Test",
    color="#e74c3c",
    fill=True,
    alpha=0.4
)

ax5.set_title(
    "5. Phân bố BMI (Train vs Test)",
    fontsize=12,
    fontweight="bold",
    pad=15
)

ax5.set_xlabel("BMI")
ax5.set_ylabel("Mật độ")
ax5.legend()


# ---- BIỂU ĐỒ 6: Trạng thái thực tế của 12 bài test ----

ax6 = fig.add_subplot(gs[1, 2])

test_names_short = [
    item[0] for item in test_results
]

test_status = [
    1 if item[2] else 0
    for item in test_results
]

colors_status = [
    "#2ecc71" if item[2] else "#e74c3c"
    for item in test_results
]

bars6 = ax6.barh(
    test_names_short,
    test_status,
    color=colors_status,
    edgecolor="black",
    height=0.6
)

ax6.set_xlim(0, 1.4)
ax6.set_xticks([0, 1])

ax6.set_xticklabels(
    ["FAIL", "PASS"],
    fontsize=10,
    fontweight="bold"
)

ax6.set_title(
    f"6. Kết quả {n_pass}/12 bài PASS",
    fontsize=12,
    fontweight="bold",
    pad=15
)

for bar, passed in zip(bars6, [item[2] for item in test_results]):

    ax6.text(
        bar.get_width() + 0.03,
        bar.get_y() + bar.get_height() / 2,
        "PASS" if passed else "FAIL",
        va="center",
        fontsize=8,
        fontweight="bold",
        color="#27ae60" if passed else "#c0392b"
    )

ax6.grid(axis="x", alpha=0.3)


fig.suptitle(
    f"KIỂM TRA TRAIN/TEST SPLIT - {n_pass}/12 TEST PASS",
    fontsize=15,
    fontweight="bold",
    color="#27ae60" if all_pass else "#c0392b",
    y=0.98
)

fig.subplots_adjust(
    top=0.93,
    bottom=0.06,
    left=0.06,
    right=0.97
)

plt.savefig(
    "viet7_kich_thuoc.png",
    dpi=200,
    bbox_inches="tight",
    facecolor="white"
)

print("\n>>> Đã lưu: viet7_kich_thuoc.png")

plt.show()


# ==============================================================================
# BƯỚC 7: XUẤT CÁC TẬP TRAIN/TEST RA FILE CSV
# ==============================================================================

print("\n>>> BƯỚC 7: XUẤT CÁC TẬP TRAIN/TEST RA FILE CSV")
print("-" * 60)

X_train.to_csv(
    "X_train.csv",
    index=False
)

X_test.to_csv(
    "X_test.csv",
    index=False
)

y_train.to_csv(
    "y_train.csv",
    index=False
)

y_test.to_csv(
    "y_test.csv",
    index=False
)

summary_df.to_csv(
    "viet7_bien_ban_phan_tang.csv",
    encoding="utf-8-sig"
)

print("Đã lưu: X_train.csv")
print("Đã lưu: X_test.csv")
print("Đã lưu: y_train.csv (Outcome)")
print("Đã lưu: y_test.csv (Outcome)")
print("Đã lưu: viet7_bien_ban_phan_tang.csv")


# ==============================================================================
# BƯỚC 8: BẢNG TÓM TẮT VÀ AUDIT LOG 12 BÀI TEST
# ==============================================================================

print("\n" + "=" * 70)
print("BẢNG TÓM TẮT KẾT QUẢ VIỆC 7")
print("=" * 70)

result_table = pd.DataFrame({

    "Mã test": [
        item[0] for item in test_results
    ],

    "Bài kiểm tra": [
        item[1] for item in test_results
    ],

    "Trạng thái": [
        "PASS" if item[2] else "FAIL"
        for item in test_results
    ],

    "Chi tiết": [
        item[3] for item in test_results
    ]
})

display(result_table)


run_finished_at = datetime.now().astimezone().isoformat(timespec="seconds")
result_table["Target_Column"] = "Outcome"
result_table["Input_File"] = filename
result_table["Run_Started_At"] = run_started_at
result_table["Run_Finished_At"] = run_finished_at
result_table["Execution_Duration_Seconds"] = round(time.perf_counter() - start_time, 4)
result_table["Dataset_SHA256"] = dataset_sha256

# Xuất Audit Log Việc 7
audit_file = "viet7_audit_log_12_tests.csv"

result_table.to_csv(
    audit_file,
    index=False,
    encoding="utf-8-sig"
)

print(f"\nĐã lưu: {audit_file}")

with open(audit_file, "rb") as log_file:
    audit_sha256 = hashlib.sha256(log_file.read()).hexdigest()
with open(audit_file + ".sha256", "w", encoding="utf-8") as checksum_file:
    checksum_file.write(f"{audit_sha256}  {audit_file}\n")
print(f"Input: {filename} | SHA-256: {dataset_sha256}")
print(f"Đã lưu: {audit_file}.sha256")
files.download(audit_file)
files.download(audit_file + ".sha256")

print("\n" + "=" * 70)

if all_pass:
    print("TẤT CẢ 12 BÀI TEST ĐỀU PASS!")
else:
    print(f"CÓ {n_fail} BÀI TEST FAIL. CẦN KIỂM TRA LẠI!")

print("=" * 70)

print("\nTarget column: Outcome")
