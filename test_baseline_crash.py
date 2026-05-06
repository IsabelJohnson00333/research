import sys
import os

# Add path to include algorithms
sys.path.insert(0, os.path.join(os.getcwd(), 'gender-bias-app'))
from algorithms import baseline

try:
    print("Attempting to load models and predict...")
    res = baseline.predict("Sarah is a professional engineer.")
    print("Result:", res)
except Exception as e:
    import traceback
    print("Caught exception:")
    traceback.print_exc()
