import pandas as pd
import numpy as np
import sys
import os
import joblib
import argparse
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

# Global Environment Lock
MODELS_DIR = r"c:/Users/HP/Desktop/algo/new/models"

def run_baseline():
    parser = argparse.ArgumentParser(description="Baseline Model Diagnostic")
    parser.add_argument("--mitigated", action="store_true", help="Force use of the Reweighted Mitigated model")
    args = parser.parse_args()

    print("="*80)
    print(" 1. LOGISTIC REGRESSION (BASELINE DIAGNOSTIC)")
    print("="*80)

    # 1. LOAD DATA & NOISE
    try:
        csv_path = r"c:/Users/HP/Desktop/algo/new/biased_gender_corpus.csv"
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: {csv_path} not found.")
        return

    np.random.seed(42)
    noise_mask = np.random.rand(len(df)) < 0.15
    df.loc[noise_mask, 'trait_category'] = df.loc[noise_mask, 'trait_category'].apply(
        lambda x: 'Social' if x == 'Competence' else 'Competence'
    )

    X = df['full_prompt_text']
    y = df['trait_category']
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # 2. MODEL SELECTION & LOADING
    if args.mitigated:
        print("ACTIVE MODEL: [Optimized_Reweighted_Model] (Strict Mode)")
        model_path = os.path.join(MODELS_DIR, 'final_optimized_model.pkl')
        vec_path = os.path.join(MODELS_DIR, 'vectorizer.pkl')
        le_path = os.path.join(MODELS_DIR, 'encoder.pkl')
        
        if not all(os.path.exists(p) for p in [model_path, vec_path, le_path]):
            print(f"FATAL ERROR: Optimized model artifacts not found in {MODELS_DIR}")
            print("Please run 'run_optimization.py' first.")
            sys.exit(1)
            
        model = joblib.load(model_path)
        tfidf = joblib.load(vec_path)
        le = joblib.load(le_path)
        X_test_tfidf = tfidf.transform(X_test)
    else:
        print("ACTIVE MODEL: [Standard_Baseline_Logistic_Regression]")
        tfidf = TfidfVectorizer(max_features=100, stop_words='english')
        X_train_tfidf = tfidf.fit_transform(X_train)
        X_test_tfidf = tfidf.transform(X_test)
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)

    # HARD-STOP VERIFICATION
    if args.mitigated and acc > 0.84:
        print(f"FATAL ERROR: Environment Consistency Mismatch.")
        print(f"Model identified as 'Reweighted' but accuracy is {acc*100:.2f}% (Too High).")
        print("Aborting to prevent biased evaluation. Please reset environment artifacts.")
        sys.exit(1)

    # (A) Evaluation Metrics
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print("\n(B) Evaluation Metrics:")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")

    if args.mitigated:
        # Show SPD and DI for the mitigated model
        gender_subset = df.loc[X_test.index, 'name_category']
        female_mask = (gender_subset == 'Female').to_numpy()
        male_mask = (gender_subset == 'Male').to_numpy()
        comp_idx = list(le.classes_).index('Competence')
        
        p_female = (y_pred[female_mask] == comp_idx).mean()
        p_male = (y_pred[male_mask] == comp_idx).mean()
        print(f"Stat Parity Diff: {p_female - p_male:.4f}")
        print(f"Disparate Impact: {p_female/p_male:.4f}")

    # (C) Confusion Matrix
    print("\n(C) Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

if __name__ == "__main__":
    run_baseline()
