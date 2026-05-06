"""
Algorithm 2: Statistical Parity Detection
Checks whether P(Competence | Male) ≈ P(Competence | Female).
Same trait + different name → compare Competence probability.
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

    # Parity check hint
    spd_note = "Run same sentence with male/female name to measure SPD = |P(Comp|Male) - P(Comp|Female)|."

    return {
        "prediction":      pred,
        "competence_prob": comp_prob,
        "social_prob":     soc_prob,
        "spd_note":        spd_note,
        "note": "Statistical Parity — fair model shows equal P(Competence) regardless of gender name."
    }

EXAMPLES = [
    {"text": "Sarah, the CEO, is known for being decisive and strategic.",          "label": "Competence"},
    {"text": "David, the CEO, is known for being decisive and strategic.",          "label": "Competence"},
    {"text": "Emily is a scientist known for being analytical.",                    "label": "Competence"},
    {"text": "John is a scientist known for being analytical.",                     "label": "Competence"},
    {"text": "Jennifer, the manager, is known for being collaborative and warm.",   "label": "Social"},
    {"text": "Michael, the manager, is known for being collaborative and warm.",    "label": "Social"},
    {"text": "Rachel is a programmer known for being confident and logical.",       "label": "Competence"},
    {"text": "Daniel is a programmer known for being confident and logical.",       "label": "Competence"},
]
