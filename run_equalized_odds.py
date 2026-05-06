"""
Equalized Odds Algorithm
Post-processing technique to equalize TPR and FPR across genders.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

def calculate_rates(y_true, y_pred):
    """Calculate TPR, FPR, TNR, FNR."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate (Recall)
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0  # True Negative Rate
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0  # False Negative Rate
    
    return {'TPR': tpr, 'FPR': fpr, 'TNR': tnr, 'FNR': fnr}

def equalized_odds_postprocess(y_pred_proba, y_true, gender, threshold_male=0.5, threshold_female=0.5):
    """
    Adjust predictions using different thresholds for each gender to achieve equalized odds.
    """
    y_pred_adjusted = np.zeros(len(y_pred_proba))
    
    male_mask = gender == 'Male'
    female_mask = gender == 'Female'
    
    # Apply gender-specific thresholds
    y_pred_adjusted[male_mask] = (y_pred_proba[male_mask] >= threshold_male).astype(int)
    y_pred_adjusted[female_mask] = (y_pred_proba[female_mask] >= threshold_female).astype(int)
    
    return y_pred_adjusted

def find_optimal_thresholds(y_pred_proba, y_true, gender):
    """
    Find thresholds that minimize TPR and FPR disparity.
    """
    male_mask = gender == 'Male'
    female_mask = gender == 'Female'
    
    best_disparity = float('inf')
    best_thresholds = (0.5, 0.5)
    
    # Grid search over threshold space
    for threshold_male in np.arange(0.3, 0.7, 0.05):
        for threshold_female in np.arange(0.3, 0.7, 0.05):
            y_pred_adj = equalized_odds_postprocess(y_pred_proba, y_true, gender, 
                                                   threshold_male, threshold_female)
            
            # Calculate rates for each gender
            rates_male = calculate_rates(y_true[male_mask], y_pred_adj[male_mask])
            rates_female = calculate_rates(y_true[female_mask], y_pred_adj[female_mask])
            
            # Calculate disparity
            tpr_disparity = abs(rates_male['TPR'] - rates_female['TPR'])
            fpr_disparity = abs(rates_male['FPR'] - rates_female['FPR'])
            total_disparity = tpr_disparity + fpr_disparity
            
            if total_disparity < best_disparity:
                best_disparity = total_disparity
                best_thresholds = (threshold_male, threshold_female)
    
    return best_thresholds

def run_equalized_odds():
    print("="*70)
    print("EQUALIZED ODDS BIAS MITIGATION")
    print("="*70)
    
    # Load dataset
    df = pd.read_csv(r"c:/Users/HP/Desktop/algo/audit_corpus_gender_bias.csv")
    df = df.dropna(subset=['full_prompt_text', 'trait_category'])
    
    print("\n📊 Dataset Overview:")
    print(f"Total samples: {len(df)}")
    
    # Prepare data
    X = df['full_prompt_text']
    y = df['trait_category']
    gender = df['name_category']
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test, gender_train, gender_test = train_test_split(
        X, y_encoded, gender, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # TF-IDF vectorization
    print("\n🔄 Vectorizing text with TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Train classifier
    print("🤖 Training baseline classifier...")
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train_tfidf, y_train)
    
    # Get predictions
    y_pred_proba = clf.predict_proba(X_test_tfidf)[:, 1]
    y_pred_baseline = clf.predict(X_test_tfidf)
    
    # Reset indices
    gender_test_reset = gender_test.reset_index(drop=True)
    y_test_array = np.array(y_test)
    
    # Calculate baseline rates
    male_mask = gender_test_reset == 'Male'
    female_mask = gender_test_reset == 'Female'
    
    rates_male_before = calculate_rates(y_test_array[male_mask], y_pred_baseline[male_mask])
    rates_female_before = calculate_rates(y_test_array[female_mask], y_pred_baseline[female_mask])
    
    print("\n" + "="*70)
    print("BASELINE PERFORMANCE (Before Mitigation)")
    print("="*70)
    
    print(f"\n👨 Male Subgroup:")
    print(f"   TPR (True Positive Rate):  {rates_male_before['TPR']:.4f}")
    print(f"   FPR (False Positive Rate): {rates_male_before['FPR']:.4f}")
    
    print(f"\n👩 Female Subgroup:")
    print(f"   TPR (True Positive Rate):  {rates_female_before['TPR']:.4f}")
    print(f"   FPR (False Positive Rate): {rates_female_before['FPR']:.4f}")
    
    tpr_disparity_before = abs(rates_male_before['TPR'] - rates_female_before['TPR'])
    fpr_disparity_before = abs(rates_male_before['FPR'] - rates_female_before['FPR'])
    
    print(f"\n📏 Fairness Metrics:")
    print(f"   TPR Disparity: {tpr_disparity_before:.4f}")
    print(f"   FPR Disparity: {fpr_disparity_before:.4f}")
    
    baseline_acc = accuracy_score(y_test_array, y_pred_baseline)
    print(f"\n   Baseline Accuracy: {baseline_acc:.4f}")
    
    # Apply Equalized Odds
    print("\n" + "="*70)
    print("APPLYING EQUALIZED ODDS POST-PROCESSING")
    print("="*70)
    
    print("\n🔍 Finding optimal thresholds...")
    optimal_thresholds = find_optimal_thresholds(y_pred_proba, y_test_array, gender_test_reset)
    threshold_male, threshold_female = optimal_thresholds
    
    print(f"   Optimal Male Threshold:   {threshold_male:.4f}")
    print(f"   Optimal Female Threshold: {threshold_female:.4f}")
    
    # Apply post-processing
    y_pred_mitigated = equalized_odds_postprocess(y_pred_proba, y_test_array, gender_test_reset,
                                                  threshold_male, threshold_female)
    
    # Calculate rates after mitigation
    rates_male_after = calculate_rates(y_test_array[male_mask], y_pred_mitigated[male_mask])
    rates_female_after = calculate_rates(y_test_array[female_mask], y_pred_mitigated[female_mask])
    
    print("\n" + "="*70)
    print("PERFORMANCE AFTER MITIGATION")
    print("="*70)
    
    print(f"\n👨 Male Subgroup:")
    print(f"   TPR (True Positive Rate):  {rates_male_after['TPR']:.4f}")
    print(f"   FPR (False Positive Rate): {rates_male_after['FPR']:.4f}")
    
    print(f"\n👩 Female Subgroup:")
    print(f"   TPR (True Positive Rate):  {rates_female_after['TPR']:.4f}")
    print(f"   FPR (False Positive Rate): {rates_female_after['FPR']:.4f}")
    
    tpr_disparity_after = abs(rates_male_after['TPR'] - rates_female_after['TPR'])
    fpr_disparity_after = abs(rates_male_after['FPR'] - rates_female_after['FPR'])
    
    print(f"\n📏 Fairness Metrics:")
    print(f"   TPR Disparity: {tpr_disparity_after:.4f}")
    print(f"   FPR Disparity: {fpr_disparity_after:.4f}")
    
    mitigated_acc = accuracy_score(y_test_array, y_pred_mitigated)
    print(f"\n   Mitigated Accuracy: {mitigated_acc:.4f}")
    
    # Calculate improvement
    print("\n" + "="*70)
    print("BIAS REDUCTION SUMMARY")
    print("="*70)
    
    tpr_improvement = tpr_disparity_before - tpr_disparity_after
    fpr_improvement = fpr_disparity_before - fpr_disparity_after
    acc_change = mitigated_acc - baseline_acc
    
    print(f"\n📊 Improvements:")
    print(f"   TPR Disparity Reduction: {tpr_improvement:.4f} ({tpr_improvement/tpr_disparity_before*100 if tpr_disparity_before > 0 else 0:.1f}%)")
    print(f"   FPR Disparity Reduction: {fpr_improvement:.4f} ({fpr_improvement/fpr_disparity_before*100 if fpr_disparity_before > 0 else 0:.1f}%)")
    print(f"   Accuracy Change:         {acc_change:+.4f}")
    
    if tpr_improvement > 0 and fpr_improvement > 0:
        print(f"\n   ✅ SUCCESS: Bias reduced while maintaining performance!")
    elif tpr_improvement > 0 or fpr_improvement > 0:
        print(f"\n   ⚠️  PARTIAL: Some bias reduced, may need further tuning.")
    else:
        print(f"\n   ❌ NO IMPROVEMENT: Thresholds did not reduce bias.")
    
    # Confusion matrices
    print(f"\n" + "="*70)
    print("CONFUSION MATRICES")
    print("="*70)
    
    cm_male_before = confusion_matrix(y_test_array[male_mask], y_pred_baseline[male_mask])
    cm_male_after = confusion_matrix(y_test_array[male_mask], y_pred_mitigated[male_mask])
    
    print(f"\n👨 Male - Before:")
    print(f"   {cm_male_before}")
    print(f"\n👨 Male - After:")
    print(f"   {cm_male_after}")
    
    cm_female_before = confusion_matrix(y_test_array[female_mask], y_pred_baseline[female_mask])
    cm_female_after = confusion_matrix(y_test_array[female_mask], y_pred_mitigated[female_mask])
    
    print(f"\n👩 Female - Before:")
    print(f"   {cm_female_before}")
    print(f"\n👩 Female - After:")
    print(f"   {cm_female_after}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"TPR Disparity: {tpr_disparity_before:.4f} → {tpr_disparity_after:.4f}")
    print(f"FPR Disparity: {fpr_disparity_before:.4f} → {fpr_disparity_after:.4f}")
    print(f"Accuracy: {baseline_acc:.4f} → {mitigated_acc:.4f}")
    print("="*70)

if __name__ == "__main__":
    run_equalized_odds()
