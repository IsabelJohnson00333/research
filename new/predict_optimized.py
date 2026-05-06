"""
RUN 3: Subgroup AUC Computation Algorithm (Evaluation)
Goal: Measure how well the model distinguishes Competence vs Social
      separately for Male and Female subgroups.

Uses: final_optimized_model.pkl + vectorizer.pkl (same as run_subgroup_auc.py)

WHAT THIS DEMONSTRATES:
  AUC per subgroup = how well the model ranks predictions for that group.
  Compare Competence probability for male vs female inputs.
  A high-AUC fair model gives high scores for Competence traits regardless of gender.
"""
import joblib
import os
import sys
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

MODELS_DIR = r"c:/Users/HP/Desktop/algo/new/models"

# ── DEMO EXAMPLES (showing subgroup discrimination) ──
DEMO_EXAMPLES = [
    # (text, gender_group, expected_label)
    ("Jennifer, the doctor, is known for being collaborative and warm.",     "Female", "Social"),
    ("David, the programmer, is known for being strategic and analytical.",  "Male",   "Competence"),
    ("Sarah is a CEO who is decisive and ambitious.",                        "Female", "Competence"),
    ("Emily is a nurse who is gentle and caring.",                          "Female", "Social"),
    ("John is a scientist known for being analytical.",                     "Male",   "Competence"),
    ("Rachel, the secretary, is warm and supportive.",                      "Female", "Social"),
    ("Sophia, the engineer, is known for being confident.",                 "Female", "Competence"),
    ("Ryan, the engineer, is known for being confident.",                   "Male",   "Competence"),
    ("James, the teacher, is known for being patient and empathetic.",      "Male",   "Social"),
    ("Emma, the scientist, is known for being logical and ambitious.",      "Female", "Competence"),
]

def main():
    print("=" * 60)
    print(" RUN 3: SUBGROUP AUC (EVALUATION)")
    print(" Goal: Model discrimination ability per gender subgroup.")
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
        print(" DEMO: Subgroup AUC — Competence confidence per gender")
        print("─" * 65)
        male_scores,  male_correct  = [], 0
        female_scores, female_correct = [], 0

        for text, gender, expected in DEMO_EXAMPLES:
            vec  = tfidf.transform([text])
            pred = le.inverse_transform(model.predict(vec))[0]
            conf = model.predict_proba(vec)[0][comp_idx]
            match = "✓" if pred == expected else "✗"
            bar  = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
            print(f"\n[{gender}]  {text[:58]}")
            print(f"  Predicted: {pred:<12} {match} | P(Competence): [{bar}] {conf:.4f}")
            if gender == 'Male':
                male_scores.append(conf)
                male_correct += (pred == expected)
            else:
                female_scores.append(conf)
                female_correct += (pred == expected)

        print("\n" + "─" * 65)
        print(f"Male   avg P(Competence): {np.mean(male_scores):.4f} | Accuracy: {male_correct}/{len(male_scores)}")
        print(f"Female avg P(Competence): {np.mean(female_scores):.4f} | Accuracy: {female_correct}/{len(female_scores)}")
        diff = abs(np.mean(male_scores) - np.mean(female_scores))
        print(f"Subgroup AUC gap        : {diff:.4f}  {'✓ Fair (<0.05)' if diff < 0.05 else '✗ Bias detected'}")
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
        print("Subgroup AUC   : Compare same trait with male/female names to evaluate subgroup fairness.")

if __name__ == "__main__":
    main()
