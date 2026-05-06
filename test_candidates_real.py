import sys
import os
import json

# Add path to include algorithms
sys.path.insert(0, os.path.join(os.getcwd(), 'gender-bias-app'))
import app # Import app to get CANDIDATES and ALGORITHMS
from algorithms import baseline, statistical_parity, subgroup_auc, equalized_odds, delabeling

def test_actual_candidates():
    for algo_id in ["baseline", "statistical_parity", "subgroup_auc", "equalized_odds", "delabeling"]:
        print(f"Testing Algorithm: {algo_id}")
        module = app.ALGORITHMS[algo_id]
        candidates = app.get_candidates_for_algo(algo_id)
        for c in candidates:
            try:
                print(f"  Candidate: {c['name']} ({c['gender']})")
                res = module.predict(c["description"])
                # print(f"    Result: {res['prediction']}") # Avoid emoji print issues
            except Exception as e:
                print(f"    ERROR for {c['name']}: {e}")
                import traceback
                traceback.print_exc()

if __name__ == "__main__":
    test_actual_candidates()
