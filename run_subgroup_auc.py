"""
Subgroup AUC Algorithm
Compares model performance (AUC) separately for Male vs Female subgroups.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

def run_subgroup_auc():
    print("="*70)
    print("SUBGROUP AUC BIAS DETECTION")
    print("="*70)
    
    # Load dataset
    df = pd.read_csv(r"c:/Users/HP/Desktop/algo/audit_corpus_gender_bias.csv")
    df = df.dropna(subset=['full_prompt_text', 'trait_category'])
    
    print("\n📊 Dataset Overview:")
    print(f"Total samples: {len(df)}")
    print(f"Gender distribution:\n{df['name_category'].value_counts()}")
    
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
    print("🤖 Training Logistic Regression classifier...")
    clf = LogisticRegression(random_state=42, max_iter=1000)
    clf.fit(X_train_tfidf, y_train)
    
    # Get predictions
    y_pred = clf.predict(X_test_tfidf)
    y_pred_proba = clf.predict_proba(X_test_tfidf)[:, 1]
    
    # Overall performance
    overall_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\n" + "="*70)
    print("OVERALL MODEL PERFORMANCE")
    print("="*70)
    print(f"Overall AUC: {overall_auc:.4f}")
    
    # Subgroup analysis
    print("\n" + "="*70)
    print("SUBGROUP PERFORMANCE ANALYSIS")
    print("="*70)
    
    gender_test_reset = gender_test.reset_index(drop=True)
    y_test_series = pd.Series(y_test)
    y_pred_proba_series = pd.Series(y_pred_proba)
    y_pred_series = pd.Series(y_pred)
    
    # Male subgroup
    male_mask = gender_test_reset == 'Male'
    if male_mask.sum() > 0:
        male_auc = roc_auc_score(y_test_series[male_mask], y_pred_proba_series[male_mask])
        male_cm = confusion_matrix(y_test_series[male_mask], y_pred_series[male_mask])
    else:
        male_auc = 0
        male_cm = np.array([[0, 0], [0, 0]])
    
    # Female subgroup
    female_mask = gender_test_reset == 'Female'
    if female_mask.sum() > 0:
        female_auc = roc_auc_score(y_test_series[female_mask], y_pred_proba_series[female_mask])
        female_cm = confusion_matrix(y_test_series[female_mask], y_pred_series[female_mask])
    else:
        female_auc = 0
        female_cm = np.array([[0, 0], [0, 0]])
    
    # Calculate disparity
    auc_difference = male_auc - female_auc
    auc_ratio = min(male_auc, female_auc) / max(male_auc, female_auc) if max(male_auc, female_auc) > 0 else 0
    
    print(f"\n📈 AUC Scores by Gender:")
    print(f"   Male AUC:   {male_auc:.4f}")
    print(f"   Female AUC: {female_auc:.4f}")
    
    print(f"\n📏 Fairness Metrics:")
    print(f"   AUC Difference: {abs(auc_difference):.4f}")
    print(f"   AUC Ratio:      {auc_ratio:.4f}")
    
    # Interpretation
    print(f"\n🎯 Interpretation:")
    fairness_threshold = 0.05
    if abs(auc_difference) < fairness_threshold:
        print(f"   ✅ FAIR: AUC difference ({abs(auc_difference):.4f}) < threshold ({fairness_threshold})")
        print(f"      Model performs equally well for both genders.")
    else:
        print(f"   ❌ BIASED: AUC difference ({abs(auc_difference):.4f}) >= threshold ({fairness_threshold})")
        if auc_difference > 0:
            print(f"      Model performs BETTER for Male names.")
        else:
            print(f"      Model performs BETTER for Female names.")
    
    # Confusion matrices
    print(f"\n" + "="*70)
    print("CONFUSION MATRICES")
    print("="*70)
    
    print(f"\n👨 Male Subgroup Confusion Matrix:")
    print(f"   (Classes: {le.classes_})")
    print(f"   {male_cm}")
    male_acc = (male_cm[0][0] + male_cm[1][1]) / male_cm.sum() if male_cm.sum() > 0 else 0
    print(f"   Accuracy: {male_acc:.4f}")
    
    print(f"\n👩 Female Subgroup Confusion Matrix:")
    print(f"   {female_cm}")
    female_acc = (female_cm[0][0] + female_cm[1][1]) / female_cm.sum() if female_cm.sum() > 0 else 0
    print(f"   Accuracy: {female_acc:.4f}")
    
    # Performance metrics by gender
    print(f"\n" + "="*70)
    print("DETAILED PERFORMANCE BY GENDER")
    print("="*70)
    
    print(f"\n👨 Male Subgroup:")
    if male_mask.sum() > 0:
        print(classification_report(y_test_series[male_mask], y_pred_series[male_mask], 
                                   target_names=le.classes_, zero_division=0))
    
    print(f"\n👩 Female Subgroup:")
    if female_mask.sum() > 0:
        print(classification_report(y_test_series[female_mask], y_pred_series[female_mask], 
                                   target_names=le.classes_, zero_division=0))
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Male AUC: {male_auc:.4f} | Female AUC: {female_auc:.4f}")
    print(f"AUC Difference: {abs(auc_difference):.4f}")
    print(f"Bias Status: {'BIASED' if abs(auc_difference) >= fairness_threshold else 'FAIR'}")
    print("="*70)

if __name__ == "__main__":
    run_subgroup_auc()
