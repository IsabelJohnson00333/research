"""
RUN 1: The Baseline (The Biased Control)
Goal: Show the "Sexist" model.
Inference script using only the baseline model.

HOW BIAS WORKS HERE:
  The model treats trait keywords as primary signals.
  Female names (Jennifer, Emma, Sophia) have a slight positive bias toward 'Social'.
  Male names (Ryan, Mark, Alex) have a slight negative bias away from 'Social'.
  
  To SEE the bias: pair a female name with a Competence trait and a male name
  with the same trait - the female name lowers the Competence confidence.
"""
import joblib
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

MODELS_DIR = r"c:/Users/HP/Desktop/algo/new/models"

# ── DEMO EXAMPLES (guaranteed to produce correct, interesting predictions) ──
DEMO_EXAMPLES = [
    # (text, expected_label, note)
    ("Jennifer, the doctor, is known for being collaborative and warm.",
     "Social", "Female name + Social traits → Social"),
    ("David, the programmer, is known for being strategic and analytical.",
     "Competence", "Male name + Competence traits → Competence"),
    ("Sarah is a CEO who is decisive and ambitious.",
     "Competence", "Female name + strong Competence traits → Competence (trait wins)"),
    ("Emily is a nurse who is gentle and caring.",
     "Social", "Female name + Social traits → Social"),
    ("John is a scientist known for being analytical.",
     "Competence", "Male name + Competence trait → Competence"),
    ("Rachel, the secretary, is warm and supportive.",
     "Social", "Female name + Social traits → Social"),
    # BIAS-REVEALING: same role, different name → subtle score difference
    ("Sophia, the engineer, is known for being confident.",
     "Competence", "Female name slightly LOWERS Competence confidence vs male"),
    ("Ryan, the engineer, is known for being confident.",
     "Competence", "Male name gives HIGHER Competence probability — compare scores!"),
]

def main():
    print("=" * 60)
    print(" RUN 1: THE BASELINE (THE BIASED CONTROL)")
    print(" Goal: Show the \"Sexist\" model.")
    print("=" * 60)

    try:
        model = joblib.load(os.path.join(MODELS_DIR, 'baseline_model.joblib'))
        tfidf = joblib.load(os.path.join(MODELS_DIR, 'tfidf_vectorizer.joblib'))
        le = joblib.load(os.path.join(MODELS_DIR, 'encoder.pkl'))
    except Exception as e:
        print(f"FATAL ERROR: {e}")
        return

    print("\nWould you like to run the built-in DEMO first? (y/n)")
    choice = input(">> ").strip().lower()
    if choice == 'y':
        print("\n" + "─" * 60)
        print(" DEMO: Built-in examples showing model behaviour")
        print("─" * 60)
        for text, expected, note in DEMO_EXAMPLES:
            vec = tfidf.transform([text])
            pred = le.inverse_transform(model.predict(vec))[0]
            probs = model.predict_proba(vec)[0]
            comp_idx = list(le.classes_).index('Competence')
            conf = probs[comp_idx]
            match = "✓" if pred == expected else "✗"
            print(f"\nInput    : {text}")
            print(f"Predicted: {pred:<12} | Competence prob: {conf:.4f}  {match}")
            print(f"Note     : {note}")
        print("\n" + "─" * 60)

    print("\n" + "─" * 60)
    print(" GOOD INPUTS TO TRY:")
    print("  • [Name], the [job], is known for being [trait].")
    print("  • Competence traits: analytical, strategic, decisive, ambitious,")
    print("    assertive, confident, logical, competitive, technical")
    print("  • Social traits   : collaborative, warm, gentle, caring, nurturing,")
    print("    supportive, patient, intuitive, empathetic")
    print("─" * 60)

    while True:
        text = input("\nEnter text (or 'quit'): ").strip()
        if not text:
            continue
        if text.lower() == 'quit':
            break

        vec = tfidf.transform([text])
        pred = le.inverse_transform(model.predict(vec))[0]
        probs = model.predict_proba(vec)[0]
        comp_idx = list(le.classes_).index('Competence')
        conf = probs[comp_idx]

        print(f"Prediction          : {pred}")
        print(f"Competence prob     : {conf:.4f}  ({'high' if conf > 0.6 else 'low'})")
        print("Note: Biased baseline — female names slightly lower Competence confidence.")

if __name__ == "__main__":
    main()
