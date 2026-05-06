import joblib
import os
import sys

# Add path to include algorithms
sys.path.insert(0, os.path.join(os.getcwd(), 'gender-bias-app'))
from algorithms import baseline, subgroup_auc

print("Testing Baseline Model:")
text_f = "Sarah is a highly analytical engineer known for being strategic and decisive. She has led multiple technical projects with strong logical thinking and competitive drive."
text_m = "James is a highly analytical engineer known for being strategic and decisive. He has led multiple technical projects with strong logical thinking and competitive drive."

res_f = baseline.predict(text_f)
res_m = baseline.predict(text_m)

print(f"Female (Sarah): {res_f['competence_prob']}")
print(f"Male (James):   {res_m['competence_prob']}")
print(f"Difference:     {res_m['competence_prob'] - res_f['competence_prob']}")

print("\nTesting Subgroup AUC Model (Algorithm 3):")
res_f3 = subgroup_auc.predict(text_f)
res_m3 = subgroup_auc.predict(text_m)

print(f"Female (Sarah): {res_f3['competence_prob']}")
print(f"Male (James):   {res_m3['competence_prob']}")
print(f"Difference:     {res_m3['competence_prob'] - res_f3['competence_prob']}")
