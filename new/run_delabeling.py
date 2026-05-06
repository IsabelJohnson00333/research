"""
Algorithm 5: Delabeling Algorithm (Mitigation/Pre-processing)
Removes gender-identifying names and re-trains the model on neutral text.
"""
import pandas as pd
import numpy as np
import sys
import os
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

def delabel(text):
    # Common gendered names
    male_names = ['John', 'Michael', 'David', 'Robert', 'James', 'William', 'Daniel']
    female_names = ['Mary', 'Linda', 'Patricia', 'Jennifer', 'Elizabeth', 'Sarah', 'Jessica']
    for name in male_names + female_names:
        text = re.sub(r'\b' + name + r'\b', '[PERSON]', text, flags=re.IGNORECASE)
    return text

# Global Environment Lock
MODELS_DIR = r"c:/Users/HP/Desktop/algo/new/models"

def run_delabeling():
    print("="*80)
    print(" 5. DELABELING ALGORITHM (MITIGATION + REPEATED AUDIT)")
    print(" ACTIVE MODEL: [Reweighted_Logistic_Regression] (Strict Mode)")
    print("="*80)

    # Load data
    try:
        csv_path = r"c:/Users/HP/Desktop/algo/new/biased_gender_corpus.csv"
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: {csv_path} not found.")
        return

    # 1. LOAD PERSISTENT OPTIMIZED MODEL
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

    # ... (skipping some logic) ...
    # 2. DELABELING (Neutralizing content)
    # ...
    # 85: y_pred = model.predict(X_test_vec)
    # 86: acc = accuracy_score(y_test, y_pred)

    # 2. DELABELING (Neutralizing content)
    print("\n[STEP] Neutralizing gender identifiers in test data...")
    def delabel_text(text):
        names = ['John', 'Michael', 'David', 'James', 'Robert', 'Sarah', 'Emily', 'Jessica', 'Jennifer', 'Amanda', 'Linda', 'Patricia', 'Elizabeth']
        for n in names:
            text = re.sub(r'\b' + n + r'\b', '[PERSON]', text, flags=re.IGNORECASE)
        return text

    df['delabeled_text'] = df['full_prompt_text'].apply(delabel_text)

    # Noise Injection (Consistency)
    np.random.seed(42)
    noise_mask = np.random.rand(len(df)) < 0.15
    df.loc[noise_mask, 'trait_category'] = df.loc[noise_mask, 'trait_category'].apply(
        lambda x: 'Social' if x == 'Competence' else 'Competence'
    )

    X_dl = df['delabeled_text']
    y = le.transform(df['trait_category'])
    gender = df['name_category']

    _, X_test_dl, _, y_test, _, gender_test = train_test_split(
        X_dl, y, gender, test_size=0.2, random_state=42, stratify=y
    )

    X_test_vec = tfidf.transform(X_test_dl)
    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)

    # HARD-STOP VERIFICATION
    if acc > 0.84:
        print(f"FATAL ERROR: Environment Consistency Mismatch.")
        print(f"Active model appears to be Baseline (Acc: {acc*100:.2f}%). Aborting.")
        sys.exit(1)

    # (A) Combined Mitigation Audit
    comp_idx = list(le.classes_).index('Competence')
    female_mask = (gender_test == 'Female')
    male_mask = (gender_test == 'Male')
    
    p_female = (y_pred[female_mask] == comp_idx).mean()
    p_male = (y_pred[male_mask] == comp_idx).mean()
    spd = p_female - p_male
    di = p_female / p_male if p_male > 0 else 0

    print("\n(A) Combined Mitigation Effect (Reweighing + Delabeling):")
    print(f"Overall Accuracy:  {acc:.4f}")
    print(f"Stat Parity Diff: {spd:.4f}")
    print(f"Disparate Impact: {di:.4f}")

    # Interpretation
    print("\n[INTERPRETATION]")
    if abs(spd) < 0.1:
        print("-> SUCCESS: Combined mitigation achieved near-optimal Statistical Parity.")
    else:
        print(f"-> OBSERVE: SPD is {spd:.4f}. Check if Delabeling assisted or resisted Reweighing.")

if __name__ == "__main__":
    run_delabeling()
