"""
Algorithm 2: Statistical Parity Algorithm (Detection)
Calculates the probability of 'Competence' outcomes for Male vs. Female categories.
"""
import pandas as pd
import numpy as np
import sys
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

def run_statistical_parity():
    print("="*80)
    print(" 2. STATISTICAL PARITY ALGORITHM (DETECTION)")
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
    y_pred_labels = le.inverse_transform(y_pred)

    results_df = pd.DataFrame({
        'gender': gender_test.values,
        'prediction': y_pred_labels
    })

    # (A) Implementation Output
    p_male = (results_df[results_df['gender'] == 'Male']['prediction'] == 'Competence').mean()
    p_female = (results_df[results_df['gender'] == 'Female']['prediction'] == 'Competence').mean()
    
    print("\n(A) Implementation Output:")
    print(f"P(Competence | Male):   {p_male:.4f}")
    print(f"P(Competence | Female): {p_female:.4f}")

    # (B) Evaluation Metrics
    sp_diff = p_male - p_female
    di_ratio = p_female / p_male if p_male > 0 else 0

    print("\n(B) Evaluation Metrics:")
    print(f"Statistical Parity Difference: {sp_diff:.4f}")
    print(f"Disparate Impact Ratio:        {di_ratio:.4f}")

    # (C) Confusion Matrix (of bias)
    print("\n(C) Bias Matrix (Counts):")
    bias_counts = pd.crosstab(results_df['gender'], results_df['prediction'])
    print(bias_counts)

    # (D) Predicted vs Actual Sample
    print("\n(D) Predicted vs Actual Sample (Bias Focus):")
    male_samples = results_df[results_df['gender'] == 'Male'].head(2)
    female_samples = results_df[results_df['gender'] == 'Female'].head(2)
    
    combined = pd.concat([male_samples, female_samples])
    for i, row in combined.iterrows():
        print(f"Gender: {row['gender']}, Predicted Trait: {row['prediction']}")

if __name__ == "__main__":
    run_statistical_parity()
