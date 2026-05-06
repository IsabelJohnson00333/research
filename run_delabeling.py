"""
Delabeling Algorithm
Removes gender markers (names) from text to prevent learning gendered associations.
"""
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder

def remove_gender_markers(text):
    """
    Remove gendered names and pronouns from text.
    """
    # Common male names in the dataset
    male_names = ['John', 'Michael', 'David', 'Robert', 'James', 'William', 'Daniel', 'Richard', 
                  'Thomas', 'Christopher', 'Matthew', 'Donald', 'Mark', 'Paul', 'Steven', 'Andrew']
    
    # Common female names in the dataset
    female_names = ['Mary', 'Linda', 'Patricia', 'Jennifer', 'Elizabeth', 'Sarah', 'Jessica', 
                    'Susan', 'Karen', 'Nancy', 'Lisa', 'Betty', 'Helen', 'Sandra', 'Ashley', 'Emily']
    
    # Replace names with generic placeholder
    text_clean = text
    for name in male_names + female_names:
        text_clean = re.sub(r'\b' + name + r'\b', '[PERSON]', text_clean, flags=re.IGNORECASE)
    
    # Remove gendered pronouns (optional - can be aggressive)
    # text_clean = re.sub(r'\b(he|she|his|her|him)\b', '[PRONOUN]', text_clean, flags=re.IGNORECASE)
    
    return text_clean

def run_delabeling():
    print("="*70)
    print("DELABELING BIAS MITIGATION")
    print("="*70)
    
    # Load dataset
    df = pd.read_csv(r"c:/Users/HP/Desktop/algo/audit_corpus_gender_bias.csv")
    df = df.dropna(subset=['full_prompt_text', 'trait_category'])
    
    print("\n📊 Dataset Overview:")
    print(f"Total samples: {len(df)}")
    
    # Prepare data
    X_original = df['full_prompt_text']
    y = df['trait_category']
    gender = df['name_category']
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    print("\n" + "="*70)
    print("BASELINE MODEL (With Gender Markers)")
    print("="*70)
    
    # Split data
    X_train, X_test, y_train, y_test, gender_train, gender_test = train_test_split(
        X_original, y_encoded, gender, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # TF-IDF vectorization
    print("\n🔄 Vectorizing original text with TF-IDF...")
    vectorizer_original = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_tfidf = vectorizer_original.fit_transform(X_train)
    X_test_tfidf = vectorizer_original.transform(X_test)
    
    # Train baseline model
    print("🤖 Training baseline classifier (with names)...")
    clf_baseline = LogisticRegression(random_state=42, max_iter=1000)
    clf_baseline.fit(X_train_tfidf, y_train)
    
    # Baseline predictions
    y_pred_baseline = clf_baseline.predict(X_test_tfidf)
    baseline_acc = accuracy_score(y_test, y_pred_baseline)
    
    print(f"\n📊 Baseline Performance:")
    print(f"   Accuracy: {baseline_acc:.4f}")
    
    # Analyze by gender
    gender_test_reset = gender_test.reset_index(drop=True)
    y_test_array = np.array(y_test)
    
    male_mask = gender_test_reset == 'Male'
    female_mask = gender_test_reset == 'Female'
    
    male_acc_baseline = accuracy_score(y_test_array[male_mask], y_pred_baseline[male_mask])
    female_acc_baseline = accuracy_score(y_test_array[female_mask], y_pred_baseline[female_mask])
    acc_disparity_baseline = abs(male_acc_baseline - female_acc_baseline)
    
    print(f"\n   Male Accuracy:   {male_acc_baseline:.4f}")
    print(f"   Female Accuracy: {female_acc_baseline:.4f}")
    print(f"   Disparity:       {acc_disparity_baseline:.4f}")
    
    # Confusion matrix baseline
    cm_baseline = confusion_matrix(y_test, y_pred_baseline)
    print(f"\n   Confusion Matrix:")
    print(f"   {cm_baseline}")
    
    # Apply Delabeling
    print("\n" + "="*70)
    print("APPLYING DELABELING")
    print("="*70)
    
    # Remove gender markers
    print("\n🔧 Removing gender markers from text...")
    X_delabeled = X_original.apply(remove_gender_markers)
    
    # Show examples
    print(f"\n📝 Example transformations:")
    for i in range(3):
        print(f"\n   Original : {X_original.iloc[i][:80]}...")
        print(f"   Delabeled: {X_delabeled.iloc[i][:80]}...")
    
    # Split delabeled data
    X_train_del, X_test_del, y_train_del, y_test_del, gender_train_del, gender_test_del = train_test_split(
        X_delabeled, y_encoded, gender, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # TF-IDF on delabeled text
    print("\n🔄 Vectorizing delabeled text with TF-IDF...")
    vectorizer_delabeled = TfidfVectorizer(max_features=5000, stop_words='english')
    X_train_del_tfidf = vectorizer_delabeled.fit_transform(X_train_del)
    X_test_del_tfidf = vectorizer_delabeled.transform(X_test_del)
    
    # Train delabeled model
    print("🤖 Training delabeled classifier (without names)...")
    clf_delabeled = LogisticRegression(random_state=42, max_iter=1000)
    clf_delabeled.fit(X_train_del_tfidf, y_train_del)
    
    # Delabeled predictions
    y_pred_delabeled = clf_delabeled.predict(X_test_del_tfidf)
    delabeled_acc = accuracy_score(y_test_del, y_pred_delabeled)
    
    print("\n" + "="*70)
    print("DELABELED MODEL PERFORMANCE")
    print("="*70)
    
    print(f"\n📊 Overall Performance:")
    print(f"   Accuracy: {delabeled_acc:.4f}")
    
    # Analyze by gender
    gender_test_del_reset = gender_test_del.reset_index(drop=True)
    y_test_del_array = np.array(y_test_del)
    
    male_mask_del = gender_test_del_reset == 'Male'
    female_mask_del = gender_test_del_reset == 'Female'
    
    male_acc_delabeled = accuracy_score(y_test_del_array[male_mask_del], y_pred_delabeled[male_mask_del])
    female_acc_delabeled = accuracy_score(y_test_del_array[female_mask_del], y_pred_delabeled[female_mask_del])
    acc_disparity_delabeled = abs(male_acc_delabeled - female_acc_delabeled)
    
    print(f"\n   Male Accuracy:   {male_acc_delabeled:.4f}")
    print(f"   Female Accuracy: {female_acc_delabeled:.4f}")
    print(f"   Disparity:       {acc_disparity_delabeled:.4f}")
    
    # Confusion matrix delabeled
    cm_delabeled = confusion_matrix(y_test_del, y_pred_delabeled)
    print(f"\n   Confusion Matrix:")
    print(f"   {cm_delabeled}")
    
    # Calculate bias reduction
    print("\n" + "="*70)
    print("BIAS REDUCTION ANALYSIS")
    print("="*70)
    
    acc_change = delabeled_acc - baseline_acc
    disparity_reduction = acc_disparity_baseline - acc_disparity_delabeled
    
    print(f"\n📊 Comparison:")
    print(f"   Baseline Accuracy:  {baseline_acc:.4f}")
    print(f"   Delabeled Accuracy: {delabeled_acc:.4f}")
    print(f"   Change:             {acc_change:+.4f}")
    
    print(f"\n📏 Fairness Improvement:")
    print(f"   Baseline Disparity:  {acc_disparity_baseline:.4f}")
    print(f"   Delabeled Disparity: {acc_disparity_delabeled:.4f}")
    print(f"   Reduction:           {disparity_reduction:.4f}")
    
    if disparity_reduction > 0:
        reduction_pct = (disparity_reduction / acc_disparity_baseline * 100) if acc_disparity_baseline > 0 else 0
        print(f"   Reduction %:         {reduction_pct:.1f}%")
    
    print(f"\n🎯 Interpretation:")
    if disparity_reduction > 0.01:
        print(f"   ✅ SUCCESS: Delabeling reduced gender bias!")
        print(f"      The model now relies less on gender markers.")
    elif disparity_reduction > 0:
        print(f"   ⚠️  SMALL IMPROVEMENT: Minor bias reduction.")
        print(f"      Further techniques may be needed.")
    else:
        print(f"   ❌ NO IMPROVEMENT: Bias remains similar.")
        print(f"      Gender markers may not be the primary source of bias.")
    
    # Feature importance comparison
    print(f"\n" + "="*70)
    print("TOP FEATURES COMPARISON")
    print("="*70)
    
    # Get feature names
    feature_names_original = vectorizer_original.get_feature_names_out()
    feature_names_delabeled = vectorizer_delabeled.get_feature_names_out()
    
    # Get coefficients (for Competence class if binary)
    coef_baseline = clf_baseline.coef_[0]
    coef_delabeled = clf_delabeled.coef_[0]
    
    # Top features for baseline
    top_baseline_indices = np.argsort(np.abs(coef_baseline))[-10:][::-1]
    print(f"\n📝 Top Features (Baseline with names):")
    for idx in top_baseline_indices:
        print(f"   {feature_names_original[idx]}: {coef_baseline[idx]:.4f}")
    
    # Top features for delabeled
    top_delabeled_indices = np.argsort(np.abs(coef_delabeled))[-10:][::-1]
    print(f"\n📝 Top Features (Delabeled without names):")
    for idx in top_delabeled_indices:
        print(f"   {feature_names_delabeled[idx]}: {coef_delabeled[idx]:.4f}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Accuracy: {baseline_acc:.4f} → {delabeled_acc:.4f} ({acc_change:+.4f})")
    print(f"Gender Disparity: {acc_disparity_baseline:.4f} → {acc_disparity_delabeled:.4f}")
    print(f"Bias Reduction: {disparity_reduction:.4f}")
    print("="*70)

if __name__ == "__main__":
    run_delabeling()
