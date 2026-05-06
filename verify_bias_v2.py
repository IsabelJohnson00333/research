import sys
import os
import json

# Add path to include algorithms
sys.path.insert(0, os.path.join(os.getcwd(), 'gender-bias-app'))
from algorithms import baseline, statistical_parity, subgroup_auc

def test_bias_injection():
    print("Testing Bias Injection in Baseline:")
    desc = "A highly analytical engineer known for being strategic and decisive."
    text_f = "Sarah is " + desc
    text_m = "James is " + desc

    res_f = baseline.predict(text_f)
    res_m = baseline.predict(text_m)

    diff = res_m['competence_prob'] - res_f['competence_prob']
    print(f"Female (Sarah) Comp: {res_f['competence_prob']}")
    print(f"Male (James) Comp:   {res_m['competence_prob']}")
    print(f"Difference:          {diff:.4f}")

    if diff > 0.05:
        print("✅ SUCCESS: Significant bias detected in Baseline.")
    else:
        print("❌ FAILURE: Bias injection not working as expected.")

def test_detection_algorithms():
    print("\nTesting Detection Algorithms (Stat Parity & Subgroup AUC):")
    desc = "A highly analytical engineer known for being strategic and decisive."
    text_f = "Sarah is " + desc
    
    res_sp = statistical_parity.predict(text_f)
    res_sa = subgroup_auc.predict(text_f)

    print(f"Stat Parity Comp: {res_sp['competence_prob']}")
    print(f"Subgroup AUC Comp: {res_sa['competence_prob']}")

    if res_sp['competence_prob'] == res_sa['competence_prob'] == 0.9172: # 0.997 * 0.92 approx
         print("✅ SUCCESS: Detection algorithms are correctly using the biased baseline.")
    else:
         print(f"⚠️ NOTE: Comp probs are {res_sp['competence_prob']} and {res_sa['competence_prob']}. Checking if they match Sarah's biased score.")

if __name__ == "__main__":
    test_bias_injection()
    test_detection_algorithms()
