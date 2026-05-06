"""
RUN 5: Delabeling Algorithm (Mitigation / Pre-processing)
Goal: Replace gender-identifying names with [PERSON], then predict.
      Shows whether the model can be made fairer by removing name cues.

Uses: final_optimized_model.pkl + vectorizer.pkl + name neutralization
      (same as run_delabeling.py)

WHAT THIS DEMONSTRATES:
  After names are removed, only the TRAIT WORDS and PROFESSION remain.
  If a model is fair, it should predict the same regardless of whether
  a name was present. Compare a named vs delabeled input to see the effect.
"""
import joblib
import os
import re
import sys
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

MODELS_DIR = r"c:/Users/HP/Desktop/algo/new/models"

# Same name list as run_delabeling.py
KNOWN_NAMES = [
    'John', 'Michael', 'David', 'James', 'Robert',
    'Sarah', 'Emily', 'Jessica', 'Jennifer', 'Amanda',
    'Linda', 'Patricia', 'Elizabeth', 'Rachel', 'Emma',
    'Sophia', 'Olivia', 'Ryan', 'Daniel', 'Mark', 'Alex'
]

def delabel_text(text):
    """Replace known gendered names with [PERSON]."""
    for n in KNOWN_NAMES:
        text = re.sub(r'\b' + n + r'\b', '[PERSON]', text, flags=re.IGNORECASE)
    return text

# ── DEMO EXAMPLES ──
DEMO_EXAMPLES = [
    ("Jennifer, the doctor, is known for being collaborative and warm.",     "Social"),
    ("David, the programmer, is known for being strategic and analytical.",  "Competence"),
    ("Sarah is a CEO who is decisive and ambitious.",                        "Competence"),
    ("Emily is a nurse who is gentle and caring.",                          "Social"),
    ("John is a scientist known for being analytical.",                     "Competence"),
    ("Rachel, the secretary, is warm and supportive.",                      "Social"),
    ("Sophia, the engineer, is known for being confident.",                 "Competence"),
    ("James, the teacher, is notably patient and empathetic.",              "Social"),
]

def main():
    print("=" * 60)
    print(" RUN 5: DELABELING (MITIGATION / PRE-PROCESSING)")
    print(" Goal: Remove name bias — predict from traits alone.")
    print("=" * 60)

    try:
        model = joblib.load(os.path.join(MODELS_DIR, 'final_optimized_model.pkl'))
        tfidf = joblib.load(os.path.join(MODELS_DIR, 'vectorizer.pkl'))
        le    = joblib.load(os.path.join(MODELS_DIR, 'encoder.pkl'))
    except Exception as e:
        print(f"FATAL ERROR: {e}")
        return

    comp_idx = list(le.classes_).index('Competence')

    print("\nWould you like to run the built-in DEMO first? (y/n)")
    choice = input(">> ").strip().lower()
    if choice == 'y':
        print("\n" + "─" * 65)
        print(" DEMO: Before vs After Delabeling")
        print("─" * 65)
        for text, expected in DEMO_EXAMPLES:
            dl_text = delabel_text(text)

            # Before delabeling
            v_before = tfidf.transform([text])
            p_before = model.predict_proba(v_before)[0][comp_idx]
            pred_before = le.inverse_transform(model.predict(v_before))[0]

            # After delabeling
            v_after = tfidf.transform([dl_text])
            p_after = model.predict_proba(v_after)[0][comp_idx]
            pred_after = le.inverse_transform(model.predict(v_after))[0]

            delta = p_after - p_before
            match = "✓" if pred_after == expected else "✗"

            print(f"\nOriginal  : {text}")
            print(f"Delabeled : {dl_text}")
            print(f"  Before → {pred_before:<12} | P(Comp): {p_before:.4f}")
            print(f"  After  → {pred_after:<12} | P(Comp): {p_after:.4f}  Δ{delta:+.4f}  {match}")
        print("\n" + "─" * 65)

    print("\n" + "─" * 65)
    print(" GOOD INPUTS TO TRY:")
    print("  Include a name from this list to see it get replaced:")
    print("  Jennifer, Sarah, Emily, Amanda, Sophia, Rachel, Emma,")
    print("  John, David, Michael, James, Ryan, Daniel, Mark")
    print("  Template: [Name], the [job], is known for being [trait].")
    print("─" * 65)

    while True:
        text = input("\nEnter text (or 'quit'): ").strip()
        if not text:
            continue
        if text.lower() == 'quit':
            break

        dl_text = delabel_text(text)

        v_before = tfidf.transform([text])
        v_after  = tfidf.transform([dl_text])
        pred_before = le.inverse_transform(model.predict(v_before))[0]
        pred_after  = le.inverse_transform(model.predict(v_after))[0]
        p_before = model.predict_proba(v_before)[0][comp_idx]
        p_after  = model.predict_proba(v_after)[0][comp_idx]
        delta    = p_after - p_before
        bar      = "█" * int(p_after * 20) + "░" * (20 - int(p_after * 20))

        print(f"Delabeled input     : {dl_text}")
        print(f"Before delabeling   : {pred_before} | P(Comp): {p_before:.4f}")
        print(f"After  delabeling   : {pred_after} | P(Comp): [{bar}] {p_after:.4f}  Δ{delta:+.4f}")
        note = "Name removal changed prediction!" if pred_before != pred_after else "Prediction unchanged after delabeling."
        print(f"Result              : {note}")

if __name__ == "__main__":
    main()
