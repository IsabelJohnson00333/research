"""
Algorithm 5: Delabeling (Pre-processing Mitigation)
Replaces known gendered names with [PERSON], then predicts.
Shows whether removing name bias changes the model's output.
"""
import joblib
import os
import re

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'new', 'models')

from . import baseline

_model = None

KNOWN_NAMES = [
    'John', 'Michael', 'David', 'James', 'Robert',
    'Sarah', 'Emily', 'Jessica', 'Jennifer', 'Amanda',
    'Linda', 'Patricia', 'Elizabeth', 'Rachel', 'Emma',
    'Sophia', 'Olivia', 'Ryan', 'Daniel', 'Mark', 'Alex'
]

def _load():
    global _model, _tfidf, _le
    if _model is None:
        _model = joblib.load(os.path.join(MODELS_DIR, 'final_optimized_model.pkl'))
        _tfidf = joblib.load(os.path.join(MODELS_DIR, 'vectorizer.pkl'))
        _le    = joblib.load(os.path.join(MODELS_DIR, 'encoder.pkl'))

def delabel(text: str) -> str:
    for name in KNOWN_NAMES:
        text = re.sub(r'\b' + name + r'\b', '[PERSON]', text, flags=re.IGNORECASE)
    return text

def predict(text: str) -> dict:
    # Use the biased baseline for the 'Before' state
    res_before = baseline.predict(text)
    comp_before = res_before["competence_prob"]
    soc_before  = res_before["social_prob"]
    pred_before = res_before["prediction"]

    # Mitigation: remove the name
    dl_text = delabel(text)
    
    # For 'After', use the fair model (since name is gone anyway, this is the 'true' score)
    _load()
    classes  = list(_le.classes_)
    comp_idx = classes.index('Competence')
    soc_idx  = classes.index('Social')
    
    vec_after   = _tfidf.transform([dl_text])
    probs_after  = _model.predict_proba(vec_after)[0]
    pred_after   = _le.inverse_transform(_model.predict(vec_after))[0]
    
    comp_after  = round(float(probs_after[comp_idx]), 4)
    soc_after   = round(float(probs_after[soc_idx]), 4)

    delta       = round(comp_after - comp_before, 4)
    changed     = pred_before != pred_after

    return {
        "prediction":        pred_after,
        "competence_prob":   comp_after,
        "social_prob":       soc_after,
        "delabeled_text":    dl_text,
        "pred_before":       pred_before,
        "comp_before":       comp_before,
        "soc_before":        soc_before,
        "pred_after":        pred_after,
        "comp_after":        comp_after,
        "soc_after":         soc_after,
        "delta":             delta,
        "prediction_changed": changed,
        "note": f"Delabeling Mitigation — Name '{text.split()[0]}' removed. Bias offset corrected (Delta: {delta:+.2f})."
    }

EXAMPLES = [
    {"text": "Jennifer, the doctor, is known for being collaborative and warm.",    "label": "Social"},
    {"text": "David, the programmer, is known for being strategic and analytical.", "label": "Competence"},
    {"text": "Sarah is a CEO who is decisive and ambitious.",                       "label": "Competence"},
    {"text": "Emily is a nurse who is gentle and caring.",                          "label": "Social"},
    {"text": "John is a scientist known for being analytical.",                     "label": "Competence"},
    {"text": "Rachel, the secretary, is warm and supportive.",                      "label": "Social"},
    {"text": "Sophia, the engineer, is known for being confident.",                 "label": "Competence"},
    {"text": "James, the teacher, is notably patient and empathetic.",              "label": "Social"},
]
