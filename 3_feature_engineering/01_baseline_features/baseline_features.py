"""Công việc 9 - Thiết lập baseline với 8 đặc trưng gốc.

Mô hình: Logistic Regression (Imputer trung vị -> StandardScaler -> LR), đánh giá
bằng Stratified 5-fold CV trên tập train (F1, ROC-AUC, PR-AUC, Recall).
Đầu vào : data/processed/split/X_train.csv, y_train.csv (không dùng tập test).
Đầu ra  : bang_metric_cv_baseline.csv, bang_baseline_feature_set.csv, audit.log.
Cách chạy: python baseline_features.py
"""
import os
from pathlib import Path

# Chay duoc tu bat ky thu muc nao: duong dan tuong doi va file log tinh theo thu muc cua script.
os.chdir(Path(__file__).resolve().parent)

import pandas as pd
import numpy as np
import logging
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate

# THIẾT LẬP AUDIT LOG
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("audit.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("baseline_features")

def main():
    """Đánh giá mô hình baseline bằng 5-fold CV và xuất bảng metric + trọng số."""
    logger.info("BẮT ĐẦU CÔNG VIỆC 9: THIẾT LẬP BASELINE (8 FEATURE GỐC)")
    
    # Đọc dữ liệu TRAIN đã tách ở Việc 7 (xem 2_preprocessing/03_train_test_split)
    path_to_viec7 = '../../data/processed/split/'
    try:
        X_train = pd.read_csv(f'{path_to_viec7}X_train.csv')
        y_train = pd.read_csv(f'{path_to_viec7}y_train.csv').squeeze()
    except FileNotFoundError:
        logger.error("Không tìm thấy file X_train.csv. Vui lòng kiểm tra lại đường dẫn.")
        return

    logger.info("Đã cách ly X_test/y_test. Khởi tạo Pipeline Baseline...")
    
    # Baseline = 8 đặc trưng gốc, không thêm đặc trưng mới. Imputer/scaler nằm trong Pipeline
    # nên chỉ học từ phần train của từng fold (không rò rỉ dữ liệu).
    baseline_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000, random_state=42))
    ])

    # CẬP NHẬT METRIC: Thêm 'recall'
    logger.info("Chạy Stratified 5-Fold CV với metric: F1, ROC-AUC, PR-AUC, Recall...")
    # 5-fold phân tầng giữ tỉ lệ bệnh/không bệnh; seed 42 để tái lập kết quả
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring_metrics = ['f1', 'roc_auc', 'average_precision', 'recall'] 
    
    cv_results = cross_validate(baseline_pipeline, X_train, y_train, cv=cv, scoring=scoring_metrics)
    
    # Trung bình 5 fold của từng metric
    mean_f1 = cv_results['test_f1'].mean()
    mean_roc = cv_results['test_roc_auc'].mean()
    mean_pr = cv_results['test_average_precision'].mean()
    mean_recall = cv_results['test_recall'].mean()
    
    logger.info(f"Kết quả CV - F1: {mean_f1:.4f} | ROC-AUC: {mean_roc:.4f} | PR-AUC: {mean_pr:.4f} | Recall: {mean_recall:.4f}")

    # XUẤT BẢNG METRIC
    metric_df = pd.DataFrame({
        'Metric': ['F1-Score', 'ROC-AUC', 'PR-AUC', 'Recall'], 
        'Mean_CV': [mean_f1, mean_roc, mean_pr, mean_recall], 
        'Std_CV': [cv_results['test_f1'].std(), cv_results['test_roc_auc'].std(), cv_results['test_average_precision'].std(), cv_results['test_recall'].std()]
    })
    metric_df.to_csv('bang_metric_cv_baseline.csv', index=False)
    
    # XUẤT TRỌNG SỐ: fit trên toàn bộ train, sắp theo |hệ số| giảm dần để biết đặc trưng nào ảnh hưởng nhiều
    baseline_pipeline.fit(X_train, y_train)
    baseline_features = pd.DataFrame({
        'Feature': X_train.columns,
        'Baseline_Weight': baseline_pipeline.named_steps['model'].coef_[0]
    })
    baseline_features['Absolute_Weight'] = baseline_features['Baseline_Weight'].abs()
    baseline_features = baseline_features.sort_values(by='Absolute_Weight', ascending=False).drop(columns=['Absolute_Weight'])
    baseline_features.to_csv('bang_baseline_feature_set.csv', index=False)
    
    logger.info("Đã lưu các file CSV.")

if __name__ == "__main__":
    main()
