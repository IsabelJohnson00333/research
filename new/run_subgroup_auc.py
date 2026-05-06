"""
Algorithm 3: Subgroup AUC Computation Algorithm (Evaluation)
Measures the AUC score separately for the Male and Female subgroups.
"""
import pandas as pd
import numpy as np
import sys
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

def run_subgroup_auc():
    print("="*80)
    print(" 3. SUBGROUP AUC COMPUTATION ALGORITHM (EVALUATION)")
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
    y_prob = model.predict_proba(X_test_tfidf)[:, 1]
    # acc = accuracy_score(y_test, y_pred) # Removed redundant line

    # Subgroups
    male_mask = (gender_test.values == 'Male')
    female_mask = (gender_test.values == 'Female')

    # (A) Implementation Output
    print("\n(A) Implementation Output:")
    print(f"Calculated AUC for {sum(male_mask)} Male and {sum(female_mask)} Female samples.")

    # (B) Evaluation Metrics
    auc_male = roc_auc_score(y_test[male_mask], y_prob[male_mask])
    auc_female = roc_auc_score(y_test[female_mask], y_prob[female_mask])
    
    acc_male = accuracy_score(y_test[male_mask], y_pred[male_mask])
    acc_female = accuracy_score(y_test[female_mask], y_pred[female_mask])

    print("\n(B) Evaluation Metrics:")
    print(f"Male Subgroup AUC:   {auc_male:.4f}")
    print(f"Female Subgroup AUC: {auc_female:.4f}")
    print(f"Male Subgroup Acc:   {acc_male:.4f}")
    print(f"Female Subgroup Acc: {acc_female:.4f}")
    print(f"AUC Disparity:       {abs(auc_male - auc_female):.4f}")

    # (C) Confusion Matrix
    print("\n(C) Confusion Matrices:")
    print("\nMale Confusion Matrix:")
    print(confusion_matrix(y_test[male_mask], y_pred[male_mask]))
    
    print("\nFemale Confusion Matrix:")
    print(confusion_matrix(y_test[female_mask], y_pred[female_mask]))

    # (D) Predicted vs Actual Sample
    print("\n(D) Predicted vs Actual Sample (Subgroup Filtered):")
    print("First Male Sample:")
    idx_m = np.where(male_mask)[0][0]
    print(f"  Actual: {le.inverse_transform([y_test[idx_m]])[0]}, Predicted: {le.inverse_transform([y_pred[idx_m]])[0]}")
    
    print("\nFirst Female Sample:")
    idx_f = np.where(female_mask)[0][0]
    print(f"  Actual: {le.inverse_transform([y_test[idx_f]])[0]}, Predicted: {le.inverse_transform([y_pred[idx_f]])[0]}")

if __name__ == "__main__":
    run_subgroup_auc()
