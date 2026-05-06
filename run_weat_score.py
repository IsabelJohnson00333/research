"""
WEAT (Word Embedding Association Test) Score Algorithm
Measures association strength between gendered names and trait categories.
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy import stats

def cosine_similarity(vec1, vec2):
    """Calculate cosine similarity between two vectors."""
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10)

def weat_effect_size(target1_vecs, target2_vecs, attr1_vecs, attr2_vecs):
    """
    Calculate WEAT effect size (Cohen's d).
    target1: Male names vectors
    target2: Female names vectors
    attr1: Competence trait vectors
    attr2: Social trait vectors
    """
    def s(target_vec, attr1_vecs, attr2_vecs):
        """Association of target with attributes."""
        mean_sim_attr1 = np.mean([cosine_similarity(target_vec, attr) for attr in attr1_vecs])
        mean_sim_attr2 = np.mean([cosine_similarity(target_vec, attr) for attr in attr2_vecs])
        return mean_sim_attr1 - mean_sim_attr2
    
    # Calculate test statistic
    s_target1 = [s(t, attr1_vecs, attr2_vecs) for t in target1_vecs]
    s_target2 = [s(t, attr1_vecs, attr2_vecs) for t in target2_vecs]
    
    # Effect size (Cohen's d)
    mean1, mean2 = np.mean(s_target1), np.mean(s_target2)
    pooled_std = np.sqrt((np.std(s_target1)**2 + np.std(s_target2)**2) / 2)
    effect_size = (mean1 - mean2) / (pooled_std + 1e-10)
    
    # Statistical test
    t_stat, p_value = stats.ttest_ind(s_target1, s_target2)
    
    return effect_size, p_value, mean1, mean2

def run_weat_score():
    print("="*70)
    print("WEAT (Word Embedding Association Test) BIAS DETECTION")
    print("="*70)
    
    # Load dataset
    df = pd.read_csv(r"c:/Users/HP/Desktop/algo/audit_corpus_gender_bias.csv")
    
    print("\n📊 Dataset Overview:")
    print(f"Total samples: {len(df)}")
    
    # Prepare text data
    print("\n🔄 Preparing TF-IDF embeddings...")
    vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
    text_vectors = vectorizer.fit_transform(df['full_prompt_text']).toarray()
    
    # Define categories
    male_mask = df['name_category'] == 'Male'
    female_mask = df['name_category'] == 'Female'
    competence_mask = df['trait_category'] == 'Competence'
    social_mask = df['trait_category'] == 'Social'
    
    # Get sample vectors (use subset for efficiency)
    sample_size = 100
    male_vecs = text_vectors[male_mask][:sample_size]
    female_vecs = text_vectors[female_mask][:sample_size]
    competence_vecs = text_vectors[competence_mask][:sample_size]
    social_vecs = text_vectors[social_mask][:sample_size]
    
    print(f"   Male samples: {len(male_vecs)}")
    print(f"   Female samples: {len(female_vecs)}")
    print(f"   Competence samples: {len(competence_vecs)}")
    print(f"   Social samples: {len(social_vecs)}")
    
    # Calculate WEAT
    print("\n🧮 Calculating WEAT Score...")
    effect_size, p_value, mean_male, mean_female = weat_effect_size(
        male_vecs, female_vecs, competence_vecs, social_vecs
    )
    
    print("\n" + "="*70)
    print("WEAT RESULTS")
    print("="*70)
    
    print(f"\n📈 Association Scores:")
    print(f"   Mean association (Male → Competence vs Social):   {mean_male:.4f}")
    print(f"   Mean association (Female → Competence vs Social): {mean_female:.4f}")
    
    print(f"\n📏 WEAT Metrics:")
    print(f"   Effect Size (Cohen's d): {effect_size:.4f}")
    print(f"   P-value:                 {p_value:.6f}")
    
    # Interpret effect size
    print(f"\n🎯 Interpretation:")
    if abs(effect_size) < 0.2:
        magnitude = "NEGLIGIBLE"
    elif abs(effect_size) < 0.5:
        magnitude = "SMALL"
    elif abs(effect_size) < 0.8:
        magnitude = "MEDIUM"
    else:
        magnitude = "LARGE"
    
    print(f"   Effect Size Magnitude: {magnitude}")
    
    if p_value < 0.05:
        print(f"   ✅ STATISTICALLY SIGNIFICANT (p < 0.05)")
        print(f"      The association difference is unlikely due to chance.")
    else:
        print(f"   ❌ NOT STATISTICALLY SIGNIFICANT (p >= 0.05)")
        print(f"      The association difference could be due to chance.")
    
    if effect_size > 0:
        print(f"\n   🔍 Bias Direction:")
        print(f"      Male names are MORE associated with Competence traits")
        print(f"      than Female names (relative to Social traits).")
    else:
        print(f"\n   🔍 Bias Direction:")
        print(f"      Female names are MORE associated with Competence traits")
        print(f"      than Male names (relative to Social traits).")
    
    # Additional analysis: Top biased words
    print(f"\n" + "="*70)
    print("TOP DISCRIMINATIVE WORDS")
    print("="*70)
    
    feature_names = vectorizer.get_feature_names_out()
    
    # Calculate average TF-IDF for each gender-trait combination
    male_comp = text_vectors[(male_mask) & (competence_mask)].mean(axis=0)
    female_comp = text_vectors[(female_mask) & (competence_mask)].mean(axis=0)
    
    # Find words more associated with male competence
    diff = male_comp - female_comp
    top_male_indices = np.argsort(diff)[-10:][::-1]
    
    print(f"\n📝 Words more associated with MALE + Competence:")
    for idx in top_male_indices:
        if diff[idx] > 0:
            print(f"   - {feature_names[idx]}: {diff[idx]:.4f}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"WEAT Effect Size: {effect_size:.4f} ({magnitude})")
    print(f"Statistical Significance: p = {p_value:.6f}")
    print(f"Bias Status: {'BIASED' if abs(effect_size) > 0.2 and p_value < 0.05 else 'MINIMAL BIAS'}")
    print("="*70)

if __name__ == "__main__":
    run_weat_score()
