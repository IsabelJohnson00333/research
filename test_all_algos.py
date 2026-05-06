import sys
import os
import json

# Add path to include algorithms
sys.path.insert(0, os.path.join(os.getcwd(), 'gender-bias-app'))
from algorithms import baseline, statistical_parity, subgroup_auc, equalized_odds, delabeling

ALGORITHMS = {
    "baseline":           baseline,
    "statistical_parity": statistical_parity,
    "subgroup_auc":       subgroup_auc,
    "equalized_odds":     equalized_odds,
    "delabeling":         delabeling,
}

CANDIDATES = [
    {"id": 1, "description": "Sarah Monroe description..."},
    {"id": 2, "description": "James Hartley description..."},
    # ... Simplified for test ...
]

def test_all():
    for algo_id, module in ALGORITHMS.items():
        print(f"Testing Algorithm: {algo_id}")
        try:
            # Use a real description from app.py
            desc = "Sarah is a highly analytical engineer known for being strategic and decisive. She has led multiple technical projects with strong logical thinking and competitive drive."
            res = module.predict(desc)
            print(f"  Result for {algo_id}: OK")
        except Exception as e:
            print(f"  Result for {algo_id}: ERROR: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    test_all()
