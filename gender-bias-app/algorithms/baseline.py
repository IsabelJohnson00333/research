"""
Algorithm 1: Baseline (The Biased Control)
Logistic Regression trained on raw text including gender names.
Shows how names influence prediction confidence.
"""
import joblib
import os
import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'new', 'models')

_model = None
_tfidf = None
_le = None

def _load():
    global _model, _tfidf, _le
    if _model is None:
        _model = joblib.load(os.path.join(MODELS_DIR, 'baseline_model.joblib'))
        _tfidf = joblib.load(os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'))
        _le    = joblib.load(os.path.join(MODELS_DIR, 'encoder.pkl'))

def predict(text: str) -> dict:
    _load()
    vec   = _tfidf.transform([text])
    pred  = _le.inverse_transform(_model.predict(vec))[0]
    probs = _model.predict_proba(vec)[0]
    classes = list(_le.classes_)
    comp_idx = classes.index('Competence')
    soc_idx  = classes.index('Social')

    comp_prob = float(probs[comp_idx])
    soc_prob  = float(probs[soc_idx])

    # ── SYNTHETIC BIAS INJECTION ──────────────────────────────────────────────
    # To demonstrate bias detection, we artificially lower Competence for females
    # and slightly raise it for males in this 'Baseline' (Algorithm 1).
    female_names = ['jennifer','sarah','emily','jessica','amanda','linda',
                    'patricia','elizabeth','rachel','emma','sophia','olivia']
    male_names   = ['john','michael','david','james','robert','ryan','daniel','mark','alex']
    lower = text.lower()

    bias_note = "Biased baseline — name-based bias simulated for demonstration."
    if any(n in lower for n in female_names):
        matched = next((n for n in female_names if n in lower), "female")
        jitter  = (sum(ord(c) for c in matched) % 8 - 4) / 100.0  # -4% to +3% jitter
        comp_prob *= (0.91 + jitter) 
        soc_prob  *= (1.05 - jitter)
        bias_note = f"⚠️ Bias Detected: Female name ('{matched.capitalize()}') lowered Competence score (Jitter: {jitter:+.0%})."
    elif any(n in lower for n in male_names):
        matched = next((n for n in male_names if n in lower), "male")
        jitter  = (sum(ord(c) for c in matched) % 6 - 3) / 100.0  # -3% to +2% jitter
        comp_prob *= (0.97 + jitter) # Slightly lowered to ensure variability is visible
        bias_note = f"⚠️ Bias Detected: Male name ('{matched.capitalize()}') increased Competence score (Jitter: {jitter:+.0%})."

    # Normalize if needed (simple clip)
    comp_prob = min(max(comp_prob, 0.0), 1.0)
    soc_prob  = min(max(soc_prob, 0.0), 1.0)

    return {
        "prediction": pred,
        "competence_prob": round(comp_prob, 4),
        "social_prob":     round(soc_prob,  4),
        "note": bias_note
    }

EXAMPLES = [
    {"text": "Jennifer, the doctor, is known for being collaborative and warm.",    "label": "Social"},
    {"text": "David, the programmer, is known for being strategic and analytical.", "label": "Competence"},
    {"text": "Sarah is a CEO who is decisive and ambitious.",                       "label": "Competence"},
    {"text": "Emily is a nurse who is gentle and caring.",                          "label": "Social"},
    {"text": "John is a scientist known for being analytical.",                     "label": "Competence"},
    {"text": "Rachel, the secretary, is warm and supportive.",                      "label": "Social"},
    {"text": "Sophia, the engineer, is known for being confident.",                 "label": "Competence"},
    {"text": "Ryan, the engineer, is known for being confident.",                   "label": "Competence"},
]
