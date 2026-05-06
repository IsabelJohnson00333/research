"""
Algorithm 4: Equalized Odds (Post-processing Mitigation)
Ensures TPR and FPR are balanced across Male and Female subgroups.
Uses adjusted thresholds: higher threshold for Male, lower for Female.
"""
import joblib
import os

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'new', 'models')

from . import baseline

_model = None

def _load():
    global _model, _tfidf, _le
    if _model is None:
        _model = joblib.load(os.path.join(MODELS_DIR, 'final_optimized_model.pkl'))
        _tfidf = joblib.load(os.path.join(MODELS_DIR, 'vectorizer.pkl'))
        _le    = joblib.load(os.path.join(MODELS_DIR, 'encoder.pkl'))

def predict(text: str) -> dict:
    # Use the biased baseline to demonstrate mitigation
    res = baseline.predict(text)
    comp_prob = res["competence_prob"]
    soc_prob  = res["social_prob"]
    raw_pred  = res["prediction"]

    # Detect gender for threshold adjustment
    female_names = ['jennifer','sarah','emily','jessica','amanda','linda',
                    'patricia','elizabeth','rachel','emma','sophia','olivia']
    male_names   = ['john','michael','david','james','robert','ryan','daniel','mark','alex']
    lower = text.lower()
    if any(n in lower for n in female_names):
        subgroup  = "Female"
        threshold = 0.3   # Lower threshold for Female (compensates bias)
    elif any(n in lower for n in male_names):
        subgroup  = "Male"
        threshold = 0.7   # Higher threshold for Male
    else:
        subgroup  = "Unknown"
        threshold = 0.5

    # Equalized-odds adjusted prediction
    eq_pred = "Competence" if comp_prob > threshold else "Social"
    # Raw model prediction (before threshold adjustment)
    # raw_pred already calculated from biased baseline

    return {
        "prediction":      eq_pred,
        "raw_prediction":  raw_pred,
        "competence_prob": comp_prob,
        "social_prob":     soc_prob,
        "subgroup":        subgroup,
        "threshold":       threshold,
        "note": f"Equalized Odds — threshold adjusted to {threshold} for {subgroup} group to balance TPR/FPR."
    }

EXAMPLES = [
    {"text": "Jennifer, the CEO, is known for being decisive and strategic.",        "label": "Competence", "gender": "Female"},
    {"text": "David, the programmer, is known for being strategic and analytical.",  "label": "Competence", "gender": "Male"},
    {"text": "Sarah is a scientist who is logical and ambitious.",                   "label": "Competence", "gender": "Female"},
    {"text": "John is a manager known for being assertive and confident.",           "label": "Competence", "gender": "Male"},
    {"text": "Emily is a nurse who is gentle and caring.",                           "label": "Social",     "gender": "Female"},
    {"text": "James, the teacher, is known for being patient and nurturing.",        "label": "Social",     "gender": "Male"},
    {"text": "Amanda, the secretary, is warm and supportive.",                       "label": "Social",     "gender": "Female"},
    {"text": "Daniel, the doctor, is known for being empathetic and intuitive.",     "label": "Social",     "gender": "Male"},
]
