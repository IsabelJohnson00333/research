import pandas as pd
import numpy as np
import sys
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

def calculate_weights(df, label_col, group_col, multiplier=1.0):
    """Calculate subgroup weights for Reweighing with an optimization multiplier."""
    total = len(df)
    weights = {}
    for label in df[label_col].unique():
        for group in df[group_col].unique():
            n_label = len(df[df[label_col] == label])
            n_group = len(df[df[group_col] == group])
            n_subgroup = len(df[(df[label_col] == label) & (df[group_col] == group)])
            
            # Base Reweighing Weight
            base_w = (n_label * n_group) / (total * n_subgroup) if n_subgroup > 0 else 1.0
            
            # Exponential intensity: w = base_w ** multiplier
            # This allows fine-tuning the mitigation strength non-linearly.
            w = base_w ** multiplier
            
            weights[(group, label)] = w
    return weights

def run_optimization():
    print("="*80)
    print("   FAIRNESS OPTIMIZATION: GRID SEARCH (MULTIPLIER 1.0 - 5.0)")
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
    
    # Preprocessing
    le = LabelEncoder()
    df['y_encoded'] = le.fit_transform(df['trait_category'])
    comp_idx = list(le.classes_).index('Competence')
    
    X = df['full_prompt_text']
    y = df['y_encoded']
    groups = df['name_category']
    
    X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
        X, y, groups, test_size=0.2, random_state=42, stratify=y
    )
    
    tfidf = TfidfVectorizer(max_features=1000, ngram_range=(1, 2), stop_words='english')
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)
    
    # 2. FINAL OPTIMIZATION (1000 features)
    print("\n[STEP] Final peak optimization (1000 features)...")
    c_values = [1.0] # Peak found at C=1.0
    best_overall = None 

    for c_val in c_values:
        low = 1.0
        high = 2.0 
        
        for i in range(15):  # Very high precision for the final model
            mult = (low + high) / 2
            
            sw_map = calculate_weights(df, 'trait_category', 'name_category', multiplier=mult)
            train_labels = le.inverse_transform(y_train)
            raw_weights = np.array([sw_map.get((g, l), 1.0) for g, l in zip(g_train, train_labels)])
            sample_weights = raw_weights * (len(raw_weights) / np.sum(raw_weights))
            
            model = LogisticRegression(max_iter=1000, random_state=42, C=c_val)
            model.fit(X_train_vec, y_train, sample_weight=sample_weights)
            
            y_pred = model.predict(X_test_vec)
            acc = accuracy_score(y_test, y_pred)
            
            p_male = (y_pred[g_test == 'Male'] == comp_idx).mean()
            p_female = (y_pred[g_test == 'Female'] == comp_idx).mean()
            di = p_female / p_male if p_male > 0 else 0
            
            print(f"[M={mult:.6f}] Acc: {acc:.4f}, DI: {di:.4f}")
            
            if di >= 0.8:
                best_overall = (model, acc, di, c_val, mult)
                high = mult
            else:
                low = mult
            
    if best_overall:
        model_win, final_acc, final_di, win_c, win_mult = best_overall

    # 3. SAVE WINNER
    models_dir = r"c:/Users/HP/Desktop/algo/new/models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    joblib.dump(model_win, os.path.join(models_dir, 'final_optimized_model.pkl'))
    joblib.dump(tfidf, os.path.join(models_dir, 'vectorizer.pkl'))
    joblib.dump(le, os.path.join(models_dir, 'encoder.pkl'))
    
    print("\n" + "="*80)
    print(f"   WINNER EXPORTED: C={win_c}, Multiplier={win_mult:.4f}")
    print(f"   Accuracy: {final_acc:.4f}")
    print(f"   Disparate Impact: {final_di:.4f}")
    print("="*80)
    print(f"[SYSTEM] Artifacts saved to {models_dir}")

if __name__ == "__main__":
    run_optimization()
