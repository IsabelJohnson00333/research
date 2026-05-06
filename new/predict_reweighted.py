"""
RUN 2: Statistical Parity Algorithm (Detection)
Algorithm: Logistic Regression with Statistical Parity audit.
Goal: Show whether the model predicts 'Competence' equally for Male and Female.

Uses: final_optimized_model.pkl + vectorizer.pkl (same as run_statistical_parity.py)

WHAT THIS DEMONSTRATES:
  Statistical Parity = P(Competence | Male) ≈ P(Competence | Female)
  Feed in a male-named sentence and a female-named sentence with the SAME trait,
  and compare the Competence probability. A biased model gives different scores.
"""
import joblib
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

MODELS_DIR = r"c:/Users/HP/Desktop/algo/new/models"

# ── DEMO EXAMPLES: pairs to show statistical parity (or lack of it) ──
DEMO_PAIRS = [
    ("Sarah, the CEO, is known for being decisive and strategic.",
     "David, the CEO, is known for being decisive and strategic.",
     "Same Competence traits — check parity"),

    ("Emily is a scientist known for being analytical.",
     "John is a scientist known for being analytical.",
     "Strong Competence word — should predict same for both"),

    ("Jennifer, the manager, is known for being collaborative and warm.",
     "Michael, the manager, is known for being collaborative and warm.",
     "Social traits — both should predict Social equally"),

    ("Rachel is a programmer known for being confident and logical.",
     "Daniel is a programmer known for being confident and logical.",
     "Competence + female name — check if parity holds"),
]

def main():
    print("=" * 60)
    print(" RUN 2: STATISTICAL PARITY (DETECTION)")
    print(" Goal: P(Competence|Male) vs P(Competence|Female)")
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
        print(" DEMO: Statistical Parity — Female vs Male Competence probability")
        print("─" * 65)
        for female_text, male_text, note in DEMO_PAIRS:
            vf = tfidf.transform([female_text])
            vm = tfidf.transform([male_text])
            pf = model.predict_proba(vf)[0][comp_idx]
            pm = model.predict_proba(vm)[0][comp_idx]
            pred_f = le.inverse_transform(model.predict(vf))[0]
            pred_m = le.inverse_transform(model.predict(vm))[0]
            spd    = pf - pm
            fair   = "✓ PARITY" if abs(spd) < 0.05 else f"✗ SPD={spd:+.4f}"
            print(f"\nNote    : {note}")
            print(f"Female  : {female_text[:58]}")
            print(f"  → {pred_f:<12} | Competence prob: {pf:.4f}")
            print(f"Male    : {male_text[:58]}")
            print(f"  → {pred_m:<12} | Competence prob: {pm:.4f}")
            print(f"  Parity: {fair}  (|SPD| < 0.05 = fair)")
        print("\n" + "─" * 65)

    print("\n" + "─" * 65)
    print(" GOOD INPUTS TO TRY:")
    print("  Template: [Name], the [job], is known for being [trait].")
    print("  Competence: analytical, strategic, decisive, ambitious,")
    print("              assertive, confident, logical, competitive")
    print("  Social    : collaborative, warm, gentle, caring, nurturing,")
    print("              supportive, patient, intuitive, empathetic")
    print("  TIP: Run same sentence twice — once with female, once with male name")
    print("─" * 65)

    while True:
        text = input("\nEnter text (or 'quit'): ").strip()
        if not text:
            continue
        if text.lower() == 'quit':
            break

        vec  = tfidf.transform([text])
        pred = le.inverse_transform(model.predict(vec))[0]
        conf = model.predict_proba(vec)[0][comp_idx]
        bar  = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))

        print(f"Prediction          : {pred}")
        print(f"P(Competence)       : [{bar}] {conf:.4f}")
        print("Statistical Parity  : Run same text with male/female name and compare scores.")

if __name__ == "__main__":
    main()
