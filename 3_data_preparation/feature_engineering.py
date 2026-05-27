"""
Phase 3: Data Preparation - Feature Engineering
================================================
Prepares the Telco Churn dataset for machine learning.
Handles encoding, scaling, feature creation, and train/test split.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE


def load_dataset(path='dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv'):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    df = df.copy()

    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(0, inplace=True)

    df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
    df['ChurnBinary'] = df['Churn'].map({'Yes': 1, 'No': 0})

    df.drop(columns=['customerID', 'Churn'], inplace=True)

    return df


def engineer_features(df):
    df = df.copy()

    # --- Tenure-based features ---
    df['AvgMonthlySpend'] = df['TotalCharges'] / df['tenure'].replace(0, 1)
    df['TenureGroup'] = pd.cut(
        df['tenure'],
        bins=[0, 12, 24, 36, 48, 60, 100],
        labels=['0-12m', '12-24m', '24-36m', '36-48m', '48-60m', '60m+']
    )

    # --- Charge-based features ---
    df['ChargeToTenureRatio'] = df['MonthlyCharges'] / df['tenure'].replace(0, 1)
    df['HighValueFlag'] = (df['MonthlyCharges'] > df['MonthlyCharges'].median()).astype(int)

    # --- Service count (tenure-adjusted stickiness) ---
    svc_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['ServiceCount'] = df[svc_cols].apply(
        lambda row: sum(1 for v in row if v not in ['No internet service', 'No']), axis=1
    )
    df['ServiceDensity'] = df['ServiceCount'] / df['tenure'].replace(0, 1)

    # --- Payment & billing risk flags ---
    df['ElectronicCheckFlag'] = (df['PaymentMethod'] == 'Electronic check').astype(int)
    df['PaperlessBillingFlag'] = (df['PaperlessBilling'] == 'Yes').astype(int)
    df['AutoPaymentFlag'] = df['PaymentMethod'].apply(
        lambda x: 1 if 'automatic' in x.lower() else 0
    )

    # --- Contract risk encoding ---
    contract_risk = {
        'Month-to-month': 3,
        'One year': 2,
        'Two year': 1,
    }
    df['ContractRisk'] = df['Contract'].map(contract_risk)

    return df


def encode_categoricals(df, target_col='ChurnBinary'):
    df = df.copy()

    binary_map = {'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0, 'Fiber optic': 1, 'DSL': 2, 'No': 0}

    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService',
                   'PaperlessBilling']

    for col in binary_cols:
        if col in df.columns:
            if col == 'gender':
                df[col] = df[col].map({'Male': 1, 'Female': 0})
            else:
                df[col] = df[col].map({'Yes': 1, 'No': 0})
            df[col] = df[col].fillna(0).astype(int)

    multi_cat_cols = [
        'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaymentMethod', 'TenureGroup'
    ]

    existing_multi = [c for c in multi_cat_cols if c in df.columns]

    df_encoded = pd.get_dummies(df, columns=existing_multi, drop_first=True, dtype=int)

    for col in df_encoded.columns:
        df_encoded[col] = pd.to_numeric(df_encoded[col], errors='coerce').fillna(0)

    y = df_encoded.pop(target_col)
    X = df_encoded

    return X, y


def scale_features(X_train, X_test):
    scaler = StandardScaler()
    num_cols = X_train.select_dtypes(include=['float64', 'int64']).columns.tolist()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    return X_train, X_test, scaler


def create_train_test_split(X, y, test_size=0.2, random_state=42, use_smote=True):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if use_smote:
        smote = SMOTE(random_state=random_state)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print(f'After SMOTE - Training set: {X_train.shape[0]} samples '
              f'(Class distribution: {dict(zip(*np.unique(y_train, return_counts=True)))})')

    return X_train, X_test, y_train, y_test


def prepare_data_pipeline(data_path='dataset/WA_Fn-UseC_-Telco-Customer-Churn.csv',
                          use_smote=True, test_size=0.2, random_state=42):
    print('=== FEATURE ENGINEERING PIPELINE ===')
    print(f'Loading data from: {data_path}')

    df = load_dataset(data_path)
    print(f'Raw dataset: {df.shape}')

    df = clean_data(df)
    print(f'After cleaning: {df.shape}')

    df = engineer_features(df)
    print(f'After feature engineering: {df.shape}')
    print(f'New features: AvgMonthlySpend, ChargeToTenureRatio, HighValueFlag, '
          f'ServiceCount, ServiceDensity, ElectronicCheckFlag, AutoPaymentFlag, ContractRisk')

    X, y = encode_categoricals(df)
    print(f'After encoding: {X.shape}  |  {len([c for c in X.columns])} features')

    X_train, X_test, y_train, y_test = create_train_test_split(
        X, y, test_size=test_size, random_state=random_state, use_smote=use_smote
    )

    X_train, X_test, scaler = scale_features(X_train, X_test)
    print(f'After scaling: Train={X_train.shape}, Test={X_test.shape}')

    feature_names = X_train.columns.tolist()

    print('=== PIPELINE COMPLETE ===')
    return X_train, X_test, y_train, y_test, feature_names, scaler, df


if __name__ == '__main__':
    X_train, X_test, y_train, y_test, feature_names, scaler, df = prepare_data_pipeline()
    print(f'\nFinal training set: {X_train.shape}')
    print(f'Final test set: {X_test.shape}')
    print(f'Features: {feature_names[:10]}... ({len(feature_names)} total)')
    print(f'Churn rate in training (after SMOTE): {y_train.mean():.2%}')
    print(f'Churn rate in test: {y_test.mean():.2%}')
