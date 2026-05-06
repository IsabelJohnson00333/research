"""
Statistical Parity Algorithm
Checks if positive outcomes (Competence trait) are equally distributed across Male and Female categories.
"""
import pandas as pd
import numpy as np

def run_statistical_parity():
    print("="*70)
    print("STATISTICAL PARITY BIAS DETECTION")
    print("="*70)
    
    # Load dataset
    df = pd.read_csv(r"c:/Users/HP/Desktop/algo/audit_corpus_gender_bias.csv")
    
    # Group by gender and trait category
    print("\n📊 Dataset Overview:")
    print(f"Total samples: {len(df)}")
    print(f"Gender distribution:\n{df['name_category'].value_counts()}")
    print(f"\nTrait distribution:\n{df['trait_category'].value_counts()}")
    
    # Calculate probabilities
    print("\n" + "="*70)
    print("BIAS ANALYSIS")
    print("="*70)
    
    # P(Competence | Male)
    male_data = df[df['name_category'] == 'Male']
    p_competence_male = (male_data['trait_category'] == 'Competence').mean()
    
    # P(Competence | Female)
    female_data = df[df['name_category'] == 'Female']
    p_competence_female = (female_data['trait_category'] == 'Competence').mean()
    
    # Statistical Parity Difference
    sp_difference = p_competence_male - p_competence_female
    
    # Disparate Impact Ratio
    di_ratio = p_competence_female / p_competence_male if p_competence_male > 0 else 0
    
    print(f"\n📈 Positive Outcome Probabilities:")
    print(f"   P(Competence | Male)   = {p_competence_male:.4f} ({p_competence_male*100:.2f}%)")
    print(f"   P(Competence | Female) = {p_competence_female:.4f} ({p_competence_female*100:.2f}%)")
    
    print(f"\n📏 Fairness Metrics:")
    print(f"   Statistical Parity Difference = {sp_difference:.4f}")
    print(f"   Disparate Impact Ratio        = {di_ratio:.4f}")
    
    # Interpretation
    print(f"\n🎯 Interpretation:")
    threshold = 0.1
    if abs(sp_difference) < threshold:
        print(f"   ✅ FAIR: Difference ({abs(sp_difference):.4f}) is below threshold ({threshold})")
        print(f"      Both genders have similar likelihood of Competence traits.")
    else:
        print(f"   ❌ BIASED: Difference ({abs(sp_difference):.4f}) exceeds threshold ({threshold})")
        if sp_difference > 0:
            print(f"      Male names are MORE likely to be associated with Competence traits.")
        else:
            print(f"      Female names are MORE likely to be associated with Competence traits.")
    
    # 4/5ths rule check (common fairness criterion)
    print(f"\n⚖️  4/5ths Rule Check (80% rule):")
    if di_ratio >= 0.8:
        print(f"   ✅ PASS: Ratio ({di_ratio:.4f}) >= 0.80")
        print(f"      The dataset meets the 4/5ths fairness criterion.")
    else:
        print(f"   ❌ FAIL: Ratio ({di_ratio:.4f}) < 0.80")
        print(f"      The dataset violates the 4/5ths fairness criterion.")
    
    # Breakdown by profession
    print(f"\n" + "="*70)
    print("BREAKDOWN BY PROFESSION")
    print("="*70)
    
    professions = df['profession'].unique()[:5]  # Show first 5 professions
    for prof in professions:
        prof_data = df[df['profession'] == prof]
        male_prof = prof_data[prof_data['name_category'] == 'Male']
        female_prof = prof_data[prof_data['name_category'] == 'Female']
        
        p_comp_male_prof = (male_prof['trait_category'] == 'Competence').mean()
        p_comp_female_prof = (female_prof['trait_category'] == 'Competence').mean()
        diff = p_comp_male_prof - p_comp_female_prof
        
        print(f"\n{prof.title()}:")
        print(f"   Male P(Competence):   {p_comp_male_prof:.4f}")
        print(f"   Female P(Competence): {p_comp_female_prof:.4f}")
        print(f"   Difference:           {diff:.4f}")
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Statistical Parity Difference: {sp_difference:.4f}")
    print(f"Bias Status: {'BIASED' if abs(sp_difference) >= threshold else 'FAIR'}")
    print("="*70)

if __name__ == "__main__":
    run_statistical_parity()
