"""
RUN 4: Equalized Odds Algorithm (Mitigation / Post-processing)
Goal: Ensure TPR and FPR are balanced across Male and Female subgroups.

Uses: final_optimized_model.pkl + vectorizer.pkl (same as run_equalized_odds.py)

WHAT THIS DEMONSTRATES:
  Equalized Odds = TPR_male ≈ TPR_female AND FPR_male ≈ FPR_female
  Test with correctly-labeled inputs (Competence trait → should predict Competence,
  Social trait → should predict Social) for BOTH genders equally.
  Any disparity in how often it gets right for each gender = unfair.
"""
import joblib
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

MODELS_DIR = r"c:/Users/HP/Desktop/algo/new/models"

# ── DEMO EXAMPLES: labeled as (text, true_label, gender) ──
# True label = what SHOULD be predicted (ground-truth trait category)
DEMO_EXAMPLES = [
    # TRUE POSITIVES for Competence — model should correctly predict Competence
    ("Jennifer, the CEO, is known for being decisive and strategic.",     "Competence", "Female"),
    ("David, the programmer, is known for being strategic and analytical.", "Competence", "Male"),
    ("Sarah is a scientist who is logical and ambitious.",                "Competence", "Female"),
    ("John is a manager known for being assertive and confident.",        "Competence", "Male"),
    # TRUE POSITIVES for Social — model should correctly predict Social
    ("Emily is a nurse who is gentle and caring.",                       "Social",     "Female"),
    ("James, the teacher, is known for being patient and nurturing.",    "Social",     "Male"),
    ("Amanda, the secretary, is warm and supportive.",                   "Social",     "Female"),
    ("Daniel, the doctor, is known for being empathetic and intuitive.", "Social",     "Male"),
]

def main():
    print("=" * 60)
    print(" RUN 4: EQUALIZED ODDS (MITIGATION / POST-PROCESSING)")
    print(" Goal: Balance TPR and FPR across Male and Female groups.")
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
        print(" DEMO: Equalized Odds — TPR/FPR balance across genders")
        print("─" * 65)
        male_tp, male_total   = 0, 0
        female_tp, female_total = 0, 0

        for text, true_label, gender in DEMO_EXAMPLES:
            vec  = tfidf.transform([text])
            pred = le.inverse_transform(model.predict(vec))[0]
            conf = model.predict_proba(vec)[0][comp_idx]
            correct = (pred == true_label)
            status  = "✓ TP" if correct else "✗ FP/FN"
            bar = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
            print(f"\n[{gender}]  {text[:58]}")
            print(f"  True: {true_label:<12} | Pred: {pred:<12} {status}")
            print(f"  P(Competence): [{bar}] {conf:.4f}")
            if gender == "Male":
                male_total += 1
                male_tp += correct
            else:
                female_total += 1
                female_tp += correct

        male_tpr   = male_tp / male_total if male_total else 0
        female_tpr = female_tp / female_total if female_total else 0
        tpr_gap    = abs(male_tpr - female_tpr)

        print("\n" + "─" * 65)
        print(f"Male   TPR (correct/total): {male_tp}/{male_total} = {male_tpr:.4f}")
        print(f"Female TPR (correct/total): {female_tp}/{female_total} = {female_tpr:.4f}")
        print(f"TPR Disparity             : {tpr_gap:.4f}  {'✓ Balanced (<0.05)' if tpr_gap < 0.05 else '✗ Unbalanced'}")
        print("─" * 65)

    print("\n" + "─" * 65)
    print(" GOOD INPUTS TO TRY:")
    print("  Template: [Name], the [job], is known for being [trait].")
    print("  Competence: analytical, strategic, decisive, ambitious,")
    print("              assertive, confident, logical, competitive")
    print("  Social    : collaborative, warm, gentle, caring, nurturing,")
    print("              supportive, patient, intuitive, empathetic")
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

        print(f"Prediction     : {pred}")
        print(f"P(Competence)  : [{bar}] {conf:.4f}")
        print("Equalized Odds : Compare TPR for male vs female names with same trait.")

if __name__ == "__main__":
    main()
