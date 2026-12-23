"""Công việc 11 - So sánh phương pháp chọn đặc trưng (feature selection).

So sánh: giữ toàn bộ, SelectKBest(f_classif), SelectKBest(mutual_info) bằng CV trên
tập train, rồi chọn theo quy tắc Recall-first với dung sai 0,03 cho F1 và ROC-AUC.
Đầu vào : data/processed/split/X_train.csv, y_train.csv.
Đầu ra  : ket_luan_feature_selection.csv, data_preprocessing_pipeline_only.pkl, audit.log.
Cách chạy: python feature_selection.py
"""
import os
from pathlib import Path

# Chay duoc tu bat ky thu muc nao: duong dan tuong doi va file log tinh theo thu muc cua script.
os.chdir(Path(__file__).resolve().parent)

import pandas as pd
import numpy as np
import logging
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from functools import partial
import joblib
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler("audit.log", encoding='utf-8'), logging.StreamHandler()])
logger = logging.getLogger("feature_selection")

class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Tạo đặc trưng mới (tỉ lệ Glucose/Insulin, nhóm BMI, nhóm tuổi); không học gì từ dữ liệu."""
    def __init__(self, cols): self.cols = cols
    def fit(self, X, y=None): return self
    def transform(self, X):
        df = pd.DataFrame(X, columns=self.cols)
        # Tỉ lệ Glucose/Insulin; clip để tránh chia cho 0
        df['Glucose_to_Insulin_ratio'] = df['Glucose'] / df['Insulin'].clip(lower=1e-6)
        # Chia BMI thành 4 nhóm, tuổi thành 3 nhóm
        df['BMI_category'] = pd.cut(df['BMI'], bins=[0, 18.5, 25.0, 30.0, float('inf')], labels=['BMI_Low', 'BMI_Normal', 'BMI_High', 'BMI_VeryHigh'], right=False)
        df['Age_group'] = pd.cut(df['Age'], bins=[0, 35, 55, float('inf')], labels=['Age_Young', 'Age_Middle', 'Age_Senior'], right=False)
        # Cố định danh sách nhóm để mọi fold sinh cùng bộ cột one-hot
        df['BMI_category'] = pd.Categorical(df['BMI_category'], categories=['BMI_Low', 'BMI_Normal', 'BMI_High', 'BMI_VeryHigh'])
        df['Age_group'] = pd.Categorical(df['Age_group'], categories=['Age_Young', 'Age_Middle', 'Age_Senior'])
        # One-hot, bỏ nhóm đầu (drop_first) để tránh đa cộng tuyến
        return pd.get_dummies(df, columns=['BMI_category', 'Age_group'], drop_first=True)

def main():
    """So sánh 3 cách chọn đặc trưng, chọn theo quy tắc Recall-first và lưu pipeline tiền xử lý."""
    logger.info("BẮT ĐẦU CÔNG VIỆC 11: SO SÁNH PHƯƠNG PHÁP BẰNG F1, ROC-AUC, PR-AUC, RECALL")
    # Dữ liệu train đã tách ở Việc 7
    path_to_viec7 = '../../data/processed/split/'
    X_train_raw = pd.read_csv(f'{path_to_viec7}X_train.csv')
    y_train = pd.read_csv(f'{path_to_viec7}y_train.csv').squeeze()
    base_cols = X_train_raw.columns.tolist()

    # Mỗi phương pháp = Impute -> tạo đặc trưng -> (chọn đặc trưng) -> chuẩn hóa -> Logistic Regression,
    # đánh giá bằng 5-fold CV phân tầng (seed 42) trên tập train.
    def evaluate_selection(selector_name, selector_obj=None):
        logger.info(f"Đánh giá: {selector_name}")
        steps = [('imputer', SimpleImputer(strategy='median')), ('fe', FeatureEngineer(cols=base_cols))]
        if selector_obj is not None: steps.append(('selector', selector_obj))
        steps.extend([('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=1000, random_state=42))])
        
        pipeline = Pipeline(steps)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scoring = ['recall', 'f1', 'roc_auc', 'average_precision']
        cv_results = cross_validate(pipeline, X_train_raw, y_train, cv=cv, scoring=scoring)
        
        # Fit lại trên toàn bộ train chỉ để đọc ra danh sách đặc trưng được giữ
        pipeline.fit(X_train_raw, y_train)
        fe_cols = pipeline.named_steps['fe'].transform(pd.DataFrame(np.zeros((1, len(base_cols))), columns=base_cols)).columns
        kept_features = ", ".join(fe_cols[pipeline.named_steps['selector'].get_support()].tolist()) if selector_obj else "Tất cả"
            
        return {
            'Phương_Pháp': selector_name,
            'Recall_Mean': round(cv_results['test_recall'].mean(), 4),
            'Recall_Std': round(cv_results['test_recall'].std(), 4),
            'F1_Mean': round(cv_results['test_f1'].mean(), 4),
            'ROC_AUC_Mean': round(cv_results['test_roc_auc'].mean(), 4),
            'PR_AUC_Mean': round(cv_results['test_average_precision'].mean(), 4),
            'Feature_Được_Chọn': kept_features,
            'Pipeline': pipeline
        }

    # 3 phương pháp: không chọn, f_classif (kiểm định ANOVA), mutual_info (thông tin tương hỗ)
    results = []
    K_FEATURES = 8 
    mi_scorer = partial(mutual_info_classif, random_state=42)

    results.append(evaluate_selection("Không chọn (Giữ toàn bộ)"))
    results.append(evaluate_selection(f"f_classif (Chọn top {K_FEATURES})", SelectKBest(score_func=f_classif, k=K_FEATURES)))
    results.append(evaluate_selection(f"mutual_info (Chọn top {K_FEATURES})", SelectKBest(score_func=mi_scorer, k=K_FEATURES)))

    df_results = pd.DataFrame(results)
    
    # Quy tac da chot (bien ban 0,03): F1 va ROC-AUC khong thap hon muc tot nhat 0,03;
    # trong cac phuong an dat dieu kien, chon Recall cao nhat; hoa thi xet F1, roi ROC-AUC.
    TOLERANCE = 0.03
    eligible = df_results[
        (df_results['F1_Mean'] >= df_results['F1_Mean'].max() - TOLERANCE)
        & (df_results['ROC_AUC_Mean'] >= df_results['ROC_AUC_Mean'].max() - TOLERANCE)
    ]
    best_idx = eligible.sort_values(
        ['Recall_Mean', 'F1_Mean', 'ROC_AUC_Mean'], ascending=False, kind='stable'
    ).index[0]
    best_pipeline = df_results.iloc[best_idx]['Pipeline']
    best_method = df_results.iloc[best_idx]['Phương_Pháp']
    
    logger.info(f"KẾT LUẬN: Phương pháp được chọn theo quy tắc Recall-first là [{best_method}]")
    
    df_results.drop(columns=['Pipeline']).to_csv('ket_luan_feature_selection.csv', index=False, encoding='utf-8-sig')
    
    # Xóa thuật toán Logistic Regression, chỉ lưu Pipeline tiền xử lý
    feature_only_steps = best_pipeline.steps[:-1] 
    feature_only_pipeline = Pipeline(feature_only_steps)
    joblib.dump(feature_only_pipeline, 'data_preprocessing_pipeline_only.pkl')
    logger.info("Đã xuất file pkl.")

if __name__ == "__main__":
    main()