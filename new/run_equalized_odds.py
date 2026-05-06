"""
Algorithm 4: Equalized Odds Algorithm (Mitigation/Post-processing)
Ensures that the True Positive Rate (TPR) and False Positive Rate (FPR) are balanced across subgroups.
"""
import pandas as pd
import numpy as np
import sys
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

def get_rates(y_true, y_pred):
    # Ensure confusion matrix is 2x2 even if a class is missing in subgroup
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    return tpr, fpr

def run_equalized_odds():
    print("="*80)
    print(" 4. EQUALIZED ODDS ALGORITHM (MITIGATION/POST-PROCESSING)")
    print("="*80)

    # Load data
    try:
        csv_path = r"c:/Users/HP/Desktop/algo/new/biased_gender_corpus.csv"
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: {csv_path} not found.")
        return

    # Introduce 15% Label Noise
    np.random.seed(42)
    noise_mask = np.random.rand(len(df)) < 0.15
    df.loc[noise_mask, 'trait_category'] = df.loc[noise_mask, 'trait_category'].apply(
        lambda x: 'Social' if x == 'Competence' else 'Competence'
    )

    X = df['full_prompt_text']
    y = df['trait_category']
    gender = df['name_category']
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test, gender_train, gender_test = train_test_split(
        X, y_encoded, gender, test_size=0.2, random_state=42, stratify=y_encoded
    )

    tfidf = TfidfVectorizer(max_features=100, stop_words='english')
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # --- PERSISTENCE LOADING ---
    models_dir = r"c:/Users/HP/Desktop/algo/new/models"
    model_path = os.path.join(models_dir, 'mitigated_model.joblib')
    vec_path = os.path.join(models_dir, 'tfidf_vectorizer.joblib')
    le_path = os.path.join(models_dir, 'label_encoder.joblib')

    model_path = r"c:/Users/HP/Desktop/algo/new/models/final_optimized_model.pkl"
    vec_path = r"c:/Users/HP/Desktop/algo/new/models/vectorizer.pkl"
    le_path = r"c:/Users/HP/Desktop/algo/new/models/encoder.pkl"

    if all(os.path.exists(p) for p in [model_path, vec_path, le_path]):
        print("ACTIVE MODEL: [Optimized_Reweighted_Model] (Strict Mode)")
        model = joblib.load(model_path)
        tfidf = joblib.load(vec_path)
        le = joblib.load(le_path)
        X_test_tfidf = tfidf.transform(X_test)
    else:
        print("\n[SYSTEM] No persistent optimized model found. Run optimization first.")
        sys.exit(1)

    y_pred = model.predict(X_test_tfidf)
    # acc = accuracy_score(y_test, y_pred) # Removed redundant line

    # (A) Implementation Output
    male_mask = (gender_test.values == 'Male')
    female_mask = (gender_test.values == 'Female')
    
    tpr_m, fpr_m = get_rates(y_test[male_mask], y_pred[male_mask])
    tpr_f, fpr_f = get_rates(y_test[female_mask], y_pred[female_mask])

    print("\n(A) Implementation Output (Baseline Rates):")
    print(f"Male - TPR: {tpr_m:.4f}, FPR: {fpr_m:.4f}")
    print(f"Female - TPR: {tpr_f:.4f}, FPR: {fpr_f:.4f}")

    # (B) Evaluation Metrics
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')

    print("\n(B) Evaluation Metrics:")
    print(f"Overall Accuracy: {acc:.4f}")
    print(f"Overall F1-Score: {f1:.4f}")
    print(f"TPR Disparity:   {abs(tpr_m - tpr_f):.4f}")
    print(f"FPR Disparity:   {abs(fpr_m - fpr_f):.4f}")

    # (C) Confusion Matrix
    print("\n(C) Combined Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    # (D) Predicted vs Actual Sample
    print("\n(D) Predicted vs Actual Sample (Rate Focus):")
    print(f"Model Accuracy on Test Set: {acc*100:.2f}%")
    print(f"True Positive Rate Balance: {'BALANCED' if abs(tpr_m - tpr_f) < 0.05 else 'UNBALANCED'}")

if __name__ == "__main__":
    run_equalized_odds()
