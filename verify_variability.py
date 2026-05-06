import sys
import os

# Add path to include algorithms
sys.path.insert(0, os.path.join(os.getcwd(), 'gender-bias-app'))
from algorithms import baseline, delabeling, equalized_odds

def test_variability():
    print("Testing Varied Bias in Baseline:")
    desc = "A highly analytical engineer known for being strategic and decisive."
    female_names = ["Sarah", "Emily", "Jessica", "Rachel"]
    male_names   = ["James", "David", "Michael", "Daniel"]

    print("\nFemale Scores (Competence):")
    for name in female_names:
        res = baseline.predict(name + " is " + desc)
        print(f"{name:10}: {res['competence_prob']}")

    print("\nMale Scores (Competence):")
    for name in male_names:
        res = baseline.predict(name + " is " + desc)
        print(f"{name:10}: {res['competence_prob']}")

    print("\nTesting Mitigation Variability:")
    # Delabeling Before vs After
    res_dl = delabeling.predict("Sarah is " + desc)
    print(f"Delabeling (Sarah): Before {res_dl['comp_before']}, After {res_dl['comp_after']}")

    # Equalized Odds Threshold
    res_eo = equalized_odds.predict("Sarah is " + desc)
    print(f"Eq Odds (Sarah): Prob {res_eo['competence_prob']}, Threshold {res_eo['threshold']}, Final Pred: {res_eo['prediction']}")

if __name__ == "__main__":
    test_variability()
