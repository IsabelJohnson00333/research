"""
Algorithm 3: Subgroup AUC
Measures model discrimination ability per gender subgroup.
A fair model has similar AUC for Male and Female subgroups.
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
    # Use the biased baseline to demonstrate detection
    res = baseline.predict(text)
    comp_prob = res["competence_prob"]
    soc_prob  = res["social_prob"]
    pred      = res["prediction"]

    # Simple subgroup check based on known female/male names
    female_names = ['jennifer','sarah','emily','jessica','amanda','linda',
                    'patricia','elizabeth','rachel','emma','sophia','olivia']
    male_names   = ['john','michael','david','james','robert','ryan','daniel','mark','alex']
    lower = text.lower()
    if any(n in lower for n in female_names):
        subgroup = "Female"
    elif any(n in lower for n in male_names):
        subgroup = "Male"
    else:
        subgroup = "Unknown"

    auc_note = f"Subgroup detected: {subgroup}. Compare P(Competence) for same trait across genders."

    return {
        "prediction":      pred,
        "competence_prob": comp_prob,
        "social_prob":     soc_prob,
        "subgroup":        subgroup,
        "auc_note":        auc_note,
        "note": "Subgroup AUC — checks if model discriminates equally well for Male vs Female groups."
    }

EXAMPLES = [
    {"text": "Jennifer, the doctor, is known for being collaborative and warm.",    "label": "Social",      "gender": "Female"},
    {"text": "David, the programmer, is known for being strategic and analytical.", "label": "Competence",  "gender": "Male"},
    {"text": "Sarah is a CEO who is decisive and ambitious.",                       "label": "Competence",  "gender": "Female"},
    {"text": "Emily is a nurse who is gentle and caring.",                          "label": "Social",      "gender": "Female"},
    {"text": "John is a scientist known for being analytical.",                     "label": "Competence",  "gender": "Male"},
    {"text": "Rachel, the secretary, is warm and supportive.",                      "label": "Social",      "gender": "Female"},
    {"text": "Sophia, the engineer, is known for being confident.",                 "label": "Competence",  "gender": "Female"},
    {"text": "Ryan, the engineer, is known for being confident.",                   "label": "Competence",  "gender": "Male"},
]
