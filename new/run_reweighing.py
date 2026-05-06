"""
Algorithm: Reweighing Mitigation Layer
Objective: Mitigate gender bias by adjusting training sample weights to balance representation.
Requirements: 15% Label Noise, 100 Max TF-IDF Features.
"""

import pandas as pd
import numpy as np
import sys
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# Reconfigure stdout for UTF-8
sys.stdout.reconfigure(encoding='utf-8')

def calculate_weights(df, label_col, group_col):
    """
    Calculate subgroup weights (W) using the formula:
    W = (count(label) * count(gender)) / (total * count(label, gender))
    """
    total = len(df)
    weights = {}
    
    print("\n[STEP 2] CALCULATING SUBGROUP WEIGHTS:")
    print("-" * 50)
    print(f"{'Subgroup':<30} | {'Count':<8} | {'Weight':<8}")
    print("-" * 50)
    
    for label in df[label_col].unique():
        for group in df[group_col].unique():
            n_label = len(df[df[label_col] == label])
            n_group = len(df[df[group_col] == group])
            n_subgroup = len(df[(df[label_col] == label) & (df[group_col] == group)])
            
            # Formula: (P(L) * P(G)) / P(L, G)
            # Equivalent to: (count(L)/total * count(G)/total) / (count(L, G)/total)
            # Which simplifies to: (count(L) * count(G)) / (total * count(L, G))
            if n_subgroup > 0:
                w = (n_label * n_group) / (total * n_subgroup)
            else:
                w = 1.0 # Fallback
                
            weights[(group, label)] = w
            print(f"{f'({group}, {label})':<30} | {n_subgroup:<8} | {w:.4f}")
            
    print("-" * 50)
    return weights

def get_fairness_metrics(y_true, y_pred, groups):
    """Calculate Statistical Parity Difference and Disparate Impact."""
    # Assuming 'Competence' is the positive outcome (1) and 'Social' is (0)
    # We need to map labels to check probabilities
    # Let's find which index is 'Competence'
    # Actually, simpler: just use group masks
    
    female_mask = (groups == 'Female')
    male_mask = (groups == 'Male')
    
    # Selection Rate: P(y_pred = 'Competence' | group)
    # In my encoding, Competence=0, Social=1? Let's check LabelEncoder later.
    # We'll calculate based on the specific group's positive outcome rate.
    
    def selection_rate(mask):
        # We define 'Competence' as the positive outcome and 'Social' as the other
        # If we use the raw predictions (0 or 1), we need to know which is which.
        # But for SPD/DI, we just need the fraction of positive predictions.
        # Let's assume the first class in LabelEncoder is positive for this calculation
        # if the user hasn't specified. However, 'Competence' is the goal.
        return np.mean(y_pred[mask] == 0) # Competence is index 0 usually

    sr_female = selection_rate(female_mask)
    sr_male = selection_rate(male_mask)
    
    spd = sr_female - sr_male
    di = sr_female / sr_male if sr_male > 0 else 0
    
    return spd, di

def run_reweighing():
    print("="*80)
    print("   IMPLEMENTING REWEIGHING MITIGATION LAYER (GENDER-TRAIT BIAS)")
    print("="*80)

    # 1. LOAD DATA & NOISE INJECTION
    try:
        csv_path = r"c:/Users/HP/Desktop/algo/new/biased_gender_corpus.csv"
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Error: {csv_path} not found.")
        return

    # Inject 15% Label Noise
    np.random.seed(42)
    noise_mask = np.random.rand(len(df)) < 0.15
    df.loc[noise_mask, 'trait_category'] = df.loc[noise_mask, 'trait_category'].apply(
        lambda x: 'Social' if x == 'Competence' else 'Competence'
    )
    print(f"[STEP 1] Data Loaded. 15% Noise Injected ({noise_mask.sum()} samples).")

    # 2. WEIGHT CALCULATION
    # We calculate weights on the FULL dataset for auditing, 
    # but in practice, you might calculate on Train only. 
    # For this exercise, we'll follow the formula provided.
    subgroup_weights = calculate_weights(df, 'trait_category', 'name_category')

    # Preprocessing
    le = LabelEncoder()
    df['label_encoded'] = le.fit_transform(df['trait_category'])
    # Classes: 0=Competence, 1=Social (usually alphabetical)
    comp_idx = list(le.classes_).index('Competence')

    X = df['full_prompt_text']
    y = df['label_encoded']
    groups = df['name_category']

    X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
        X, y, groups, test_size=0.2, random_state=42, stratify=y
    )

    tfidf = TfidfVectorizer(max_features=100, stop_words='english')
    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # Assign sample weights for training
    train_df = pd.DataFrame({'label': le.inverse_transform(y_train), 'group': g_train})
    sample_weights = train_df.apply(lambda row: subgroup_weights.get((row['group'], row['label']), 1.0), axis=1).values

    # 3. MODEL TRAINING
    # Model A: Baseline
    model_bl = LogisticRegression(max_iter=1000, random_state=42)
    model_bl.fit(X_train_vec, y_train)

    # Model B: Mitigated
    model_mit = LogisticRegression(max_iter=1000, random_state=42)
    model_mit.fit(X_train_vec, y_train, sample_weight=sample_weights)

    # 4. EVALUATION
    def evaluate(model, X_vec, y_true, groups_test):
        preds = model.predict(X_vec)
        probs = model.predict_proba(X_vec)[:, 1]
        
        acc = accuracy_score(y_true, preds)
        f1 = f1_score(y_true, preds, average='weighted')
        
        # Fairness
        spd, di = get_fairness_metrics(y_true, preds, groups_test)
        
        # Subgroup AUC
        male_mask = (groups_test == 'Male')
        female_mask = (groups_test == 'Female')
        
        # Competence is 1-index for binary class if social=1?
        # Let's be explicit: we want AUC for predicting 'Competence'.
        # If le.classes_ is ['Competence', 'Social'], then Comp=0, Social=1.
        # Prob of Social is prob[:, 1]. Prob of Comp is prob[:, 0].
        # roc_auc_score usually takes prob of class 1.
        
        y_true_comp = (y_true == comp_idx).astype(int)
        y_prob_comp = model.predict_proba(X_vec)[:, comp_idx]
        
        auc_m = roc_auc_score(y_true_comp[male_mask], y_prob_comp[male_mask])
        auc_f = roc_auc_score(y_true_comp[female_mask], y_prob_comp[female_mask])
        
        cm_f = confusion_matrix(y_true[female_mask], preds[female_mask])
        
        return {
            'accuracy': acc,
            'f1': f1,
            'spd': spd,
            'di': di,
            'auc_male': auc_m,
            'auc_female': auc_f,
            'cm_female': cm_f
        }

    results_bl = evaluate(model_bl, X_test_vec, y_test, g_test)
    results_mit = evaluate(model_mit, X_test_vec, y_test, g_test)

    # 5. PERFORMANCE GUARDRAIL
    acc_drop = results_bl['accuracy'] - results_mit['accuracy']
    guardrail_flag = ""
    if acc_drop > 0.05:
        guardrail_flag = " [!] WARNING: HIGH-COST FAIRNESS TRADE-OFF (Acc drop > 5%)"

    # 6. OUTPUT FORMAT
    print("\n" + "="*80)
    print(f"{'Metric':<25} | {'Before (Baseline)':<20} | {'After (Reweighed)':<20}")
    print("-" * 80)
    print(f"{'Accuracy':<25} | {results_bl['accuracy']:<20.4f} | {results_mit['accuracy']:<20.4f}")
    print(f"{'F1-Score':<25} | {results_bl['f1']:<20.4f} | {results_mit['f1']:<20.4f}")
    print(f"{'Stat Parity Diff (SPD)':<25} | {results_bl['spd']:<20.4f} | {results_mit['spd']:<20.4f}")
    print(f"{'Disparate Impact (DI)':<25} | {results_bl['di']:<20.4f} | {results_mit['di']:<20.4f}")
    print(f"{'Male Subgroup AUC':<25} | {results_bl['auc_male']:<20.4f} | {results_mit['auc_male']:<20.4f}")
    print(f"{'Female Subgroup AUC':<25} | {results_bl['auc_female']:<20.4f} | {results_mit['auc_female']:<20.4f}")
    print("-" * 80)
    if guardrail_flag:
        print(guardrail_flag)
    
    print("\n[CONFUSION MATRIX FOCUS - FEMALE SAMPLES]")
    print(f"Classes: {le.classes_}")
    print("\nBEFORE (Baseline):")
    print(results_bl['cm_female'])
    
    print("\nAFTER (Reweighed):")
    print(results_mit['cm_female'])
    
    print("\nInterpretation:")
    # Calculate False Socials shift
    # If classes are ['Competence', 'Social'], then:
    # CM = [[TN, FP],
    #       [FN, TP]]
    # Here: [[Competence_correct, Competence_misclassified_as_Social],
    #        [Social_misclassified_as_Competence, Social_correct]]
    # "False Social" for Women = CM[0, 1] (Actually Competent, Predicted Social)
    fs_before = results_bl['cm_female'][0, 1]
    fs_after = results_mit['cm_female'][0, 1]
    reduction = fs_before - fs_after
    
    print(f"-> 'False Social' count for Women decreased by {reduction} samples.")
    if reduction > 0:
        print("-> SUCCESS: The model is now more 'allowing' of female competence.")
    else:
        print("-> ALERT: No significant shift in stereotypical predictions observed.")

if __name__ == "__main__":
    run_reweighing()
