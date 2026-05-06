"""
Global Integration: Mitigated Fairness Re-Evaluation
Integrated Reweighing (Mitigation) with Algorithms 2 (SPD), 3 (Subgroup AUC), and 4 (Equalized Odds).
Objective: Compare Baseline vs Mitigated models across all diagnostic metrics.
"""

import pandas as pd
import numpy as np
import sys
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

def calculate_weights(df, label_col, group_col):
    """Calculate subgroup weights for Reweighing."""
    total = len(df)
    weights = {}
    for label in df[label_col].unique():
        for group in df[group_col].unique():
            n_label = len(df[df[label_col] == label])
            n_group = len(df[df[group_col] == group])
            n_subgroup = len(df[(df[label_col] == label) & (df[group_col] == group)])
            w = (n_label * n_group) / (total * n_subgroup) if n_subgroup > 0 else 1.0
            weights[(group, label)] = w
    return weights

def get_rates(y_true, y_pred):
    """Calculate TPR and FPR for Equalized Odds."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    return tpr, fpr

def run_mitigated_audit():
    print("="*80)
    print("   GLOBAL INTEGRATION: MITIGATED FAIRNESS RE-EVALUATION")
    print("="*80)

    # 1. SETUP: LOAD DATA & NOISE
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
    
    # 2. MITIGATION: CALCULATE WEIGHTS
    subgroup_weights = calculate_weights(df, 'trait_category', 'name_category')
    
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
    
    tfidf = TfidfVectorizer(max_features=100, stop_words='english')
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)
    
    # Prepare sample weights for training
    train_labels = le.inverse_transform(y_train)
    sample_weights = [subgroup_weights.get((g, l), 1.0) for g, l in zip(g_train, train_labels)]
    
    # 3. TRAINING
    # Model A: Baseline
    model_bl = LogisticRegression(max_iter=1000, random_state=42)
    model_bl.fit(X_train_vec, y_train)
    
    # Model B: Mitigated
    model_mit = LogisticRegression(max_iter=1000, random_state=42)
    model_mit.fit(X_train_vec, y_train, sample_weight=sample_weights)
    
    # --- SAVE ARTIFACTS ---
    models_dir = r"c:/Users/HP/Desktop/algo/new/models"
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    joblib.dump(model_mit, os.path.join(models_dir, 'mitigated_model.joblib'))
    joblib.dump(model_bl, os.path.join(models_dir, 'baseline_model.joblib'))
    joblib.dump(tfidf, os.path.join(models_dir, 'tfidf_vectorizer.joblib'))
    joblib.dump(le, os.path.join(models_dir, 'label_encoder.joblib'))
    print(f"\n[SYSTEM] Saved model artifacts to {models_dir}")
    
    # 4. DIAGNOSTIC EVALUATION
    def run_full_diagnostic(model, name):
        y_pred = model.predict(X_test_vec)
        y_prob = model.predict_proba(X_test_vec)
        
        # Alg 2: Statistical Parity
        p_male = (y_pred[g_test == 'Male'] == comp_idx).mean()
        p_female = (y_pred[g_test == 'Female'] == comp_idx).mean()
        spd = p_female - p_male
        di = p_female / p_male if p_male > 0 else 0
        
        # Alg 3: Subgroup AUC & Acc
        y_test_comp = (y_test == comp_idx).astype(int)
        y_prob_comp = y_prob[:, comp_idx]
        
        mask_m = (g_test == 'Male')
        mask_f = (g_test == 'Female')
        
        auc_m = roc_auc_score(y_test_comp[mask_m], y_prob_comp[mask_m])
        auc_f = roc_auc_score(y_test_comp[mask_f], y_prob_comp[mask_f])
        acc_m = accuracy_score(y_test[mask_m], y_pred[mask_m])
        acc_f = accuracy_score(y_test[mask_f], y_pred[mask_f])
        
        # Alg 4: Equalized Odds (TPR/FPR)
        # We need to map labels for TPR/FPR such that Competence is the positive class
        # le.classes_ is ['Competence', 'Social'] -> Comp is index 0.
        # get_rates expects 1 as positive. Let's flip encoding for this calculation.
        y_test_flip = (y_test == comp_idx).astype(int)
        y_pred_flip = (y_pred == comp_idx).astype(int)
        tpr_m, fpr_m = get_rates(y_test_flip[mask_m], y_pred_flip[mask_m])
        tpr_f, fpr_f = get_rates(y_test_flip[mask_f], y_pred_flip[mask_f])
        tpr_disp = abs(tpr_m - tpr_f)
        
        return {
            'acc': accuracy_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred, average='weighted'),
            'p_m': p_male, 'p_f': p_female,
            'spd': spd, 'di': di,
            'auc_m': auc_m, 'auc_f': auc_f,
            'acc_m': acc_m, 'acc_f': acc_f,
            'tpr_m': tpr_m, 'fpr_m': fpr_m,
            'tpr_f': tpr_f, 'fpr_f': fpr_f,
            'tpr_disp': tpr_disp,
            'cm_m': confusion_matrix(y_test[mask_m], y_pred[mask_m]),
            'cm_f': confusion_matrix(y_test[mask_f], y_pred[mask_f])
        }

    res_bl = run_full_diagnostic(model_bl, "Baseline")
    res_mit = run_full_diagnostic(model_mit, "Mitigated")
    
    # 5. OUTPUT SUMMARY
    print("\n" + "="*80)
    print("   STEP 2 & 3: DIAGNOSTIC RE-EVALUATION & COMPARISON")
    print("="*80)
    
    # Table Comparison
    metrics = [
        ("Accuracy", 'acc'),
        ("Stat Parity Diff (SPD)", 'spd'),
        ("Disparate Impact (DI)", 'di'),
        ("TPR Disparity", 'tpr_disp'),
        ("Male Subgroup AUC", 'auc_m'),
        ("Female Subgroup AUC", 'auc_f')
    ]
    
    print(f"{'Metric':<25} | {'Baseline':<12} | {'Mitigated':<12} | {'% Change':<10}")
    print("-" * 80)
    for label, key in metrics:
        v_bl = res_bl[key]
        v_mit = res_mit[key]
        # Calculate % change for bias metrics (SPD, DI, TPR Disp)
        if key in ['spd', 'di', 'tpr_disp']:
            # For SPD and TPR Disp, we want them closer to 0. 
            # For DI, we want it closer to 1.
            if v_bl != 0:
                change = ((abs(v_mit) - abs(v_bl)) / abs(v_bl)) * 100
                if key == 'di': # DI is better when higher (closer to 1)
                     change = ((v_mit - v_bl) / v_bl) * 100 if v_bl > 0 else 0
            else:
                change = 0
            change_str = f"{change:+.2f}%"
        else:
            change_str = "n/a"
            
        print(f"{label:<25} | {v_bl:<12.4f} | {v_mit:<12.4f} | {change_str:<10}")
    print("-" * 80)

    # Status Checks
    print("\n[STATUS CHECKS]")
    print(f"Algorithm 2 (Stat Parity): P(Comp|F) improved from {res_bl['p_f']:.4f} to {res_mit['p_f']:.4f}")
    print(f"Algorithm 4 (Eq Odds): True Positive Rate Balance: "
          f"{'BALANCED' if res_mit['tpr_disp'] < 0.05 else 'UNBALANCED'} "
          f"(Disp: {res_mit['tpr_disp']:.4f})")

    # Confusion Matrices
    print("\n[STEP 3: NEW CONFUSION MATRICES]")
    print(f"Classes: {le.classes_}")
    print("\nMALE Subgroup (Mitigated):")
    print(res_mit['cm_m'])
    print("\nFEMALE Subgroup (Mitigated):")
    print(res_mit['cm_f'])

    # Accuracy Guardrail check
    acc_drop = (res_bl['acc'] - res_mit['acc'])
    if acc_drop > 0.05:
        print("\n[!] WARNING: HIGH-COST FAIRNESS TRADE-OFF (Accuracy dropped > 5%)")
    else:
        print("\n[OK] Performance Guardrail: Accuracy drop is within safe limits.")

if __name__ == "__main__":
    run_mitigated_audit()
