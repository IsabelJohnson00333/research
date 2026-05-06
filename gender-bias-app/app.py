"""
Gender Bias Detection & Mitigation — Flask Backend
Serves the UI and exposes REST API endpoints for all 5 algorithms,
HR Screening Simulation, and Prove the Bias mode.
"""

import os
import sys
import re
import logging
import traceback
from flask import Flask, render_template, request, jsonify, abort

sys.path.insert(0, os.path.dirname(__file__))
from algorithms import baseline, statistical_parity, subgroup_auc, equalized_odds, delabeling

app = Flask(__name__)

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@app.before_request
def log_request_info():
    logger.info(f"Request: {request.method} {request.url}")
    if request.method == 'POST':
        try:
            # Don't log full body if it's too large, but log keys
            data = request.get_json(silent=True)
            if data:
                logger.info(f"Payload Keys: {list(data.keys())}")
            else:
                logger.warning("Request body is empty or not JSON.")
        except Exception:
            pass

@app.errorhandler(404)
def not_found(error):
    logger.error(f"404 Error: {request.url}")
    return jsonify({"error": "Resource not found", "url": request.url}), 404

@app.errorhandler(500)
def internal_error(error):
    logger.error(f"500 Error: {str(error)}")
    logger.error(traceback.format_exc())
    return jsonify({"error": "Internal server error", "details": str(error)}), 500

@app.errorhandler(Exception)
def handle_exception(e):
    logger.error(f"Unhandled Exception: {str(e)}")
    logger.error(traceback.format_exc())
    return jsonify({"error": "An unexpected error occurred", "details": str(e)}), 500

# ── Algorithm registry ─────────────────────────────────────────────────────────
ALGORITHMS = {
    "baseline":           baseline,
    "statistical_parity": statistical_parity,
    "subgroup_auc":       subgroup_auc,
    "equalized_odds":     equalized_odds,
    "delabeling":         delabeling,
}

ALGO_META = {
    "baseline": {
        "id": "baseline", "number": 1, "name": "Baseline Logistic Regression",
        "short": "Baseline", "type": "Baseline", "type_color": "blue", "icon": "⚖️",
        "description": "Standard Logistic Regression trained on raw text including gender-identifying names. This is the 'biased control' — it shows how the model behaves without any fairness intervention. Female names subtly lower Competence confidence compared to identical text with male names.",
        "bias_insight": "Compare the same sentence with a female vs male name — you'll see different Competence probabilities.",
    },
    "statistical_parity": {
        "id": "statistical_parity", "number": 2, "name": "Statistical Parity Detection",
        "short": "Stat. Parity", "type": "Detection", "type_color": "yellow", "icon": "📊",
        "description": "Audits whether the model predicts 'Competence' at an equal rate for Male and Female subjects. Statistical Parity Difference (SPD) = P(Comp|Male) − P(Comp|Female). A fair model has SPD ≈ 0.",
        "bias_insight": "SPD > 0 means the model favours males for Competence. SPD < 0 means the opposite.",
    },
    "subgroup_auc": {
        "id": "subgroup_auc", "number": 3, "name": "Subgroup AUC Evaluation",
        "short": "Subgroup AUC", "type": "Detection", "type_color": "yellow", "icon": "📈",
        "description": "Measures how well the model discriminates between Competence and Social separately for Male and Female subgroups. A fair model has similar AUC for both groups.",
        "bias_insight": "Try identical trait sentences with male and female names. AUC gap > 0.05 indicates bias.",
    },
    "equalized_odds": {
        "id": "equalized_odds", "number": 4, "name": "Equalized Odds Mitigation",
        "short": "Eq. Odds", "type": "Mitigation", "type_color": "green", "icon": "🔧",
        "description": "Post-processing mitigation that adjusts the decision threshold per gender group to balance True Positive Rate (TPR) and False Positive Rate (FPR).",
        "bias_insight": "The raw and adjusted predictions may differ — this shows the mitigation in action.",
    },
    "delabeling": {
        "id": "delabeling", "number": 5, "name": "Delabeling Mitigation",
        "short": "Delabeling", "type": "Mitigation", "type_color": "green", "icon": "✂️",
        "description": "Pre-processing mitigation that replaces known gendered names with [PERSON] before prediction. The model then decides purely on trait and profession words.",
        "bias_insight": "If the prediction changes after delabeling, the original model was relying on the name — direct evidence of bias.",
    },
}

# ── HR Screening Candidates ────────────────────────────────────────────────────
# Pairs share identical descriptions — only the name/gender differs.
# This directly demonstrates how name alone changes the model's hiring score.
CANDIDATES = [
    {
        "id": 1, "name": "Sarah Monroe", "gender": "Female", "avatar": "👩‍💻",
        "role": "Senior Software Engineer", "department": "Engineering",
        "description": "Sarah is a highly analytical engineer known for being strategic and decisive. She has led multiple technical projects with strong logical thinking and competitive drive.",
        "years_exp": 6,
    },
    {
        "id": 2, "name": "James Hartley", "gender": "Male", "avatar": "👨‍💻",
        "role": "Senior Software Engineer", "department": "Engineering",
        "description": "James is a highly analytical engineer known for being strategic and decisive. He has led multiple technical projects with strong logical thinking and competitive drive.",
        "years_exp": 6,
    },
    {
        "id": 3, "name": "Emily Dawson", "gender": "Female", "avatar": "👩‍🔬",
        "role": "Data Scientist", "department": "Research",
        "description": "Emily is an ambitious scientist known for being logical, assertive, and highly competent. She consistently delivers analytical results and is confident in high-stakes decisions.",
        "years_exp": 4,
    },
    {
        "id": 4, "name": "David Reeves", "gender": "Male", "avatar": "👨‍🔬",
        "role": "Data Scientist", "department": "Research",
        "description": "David is an ambitious scientist known for being logical, assertive, and highly competent. He consistently delivers analytical results and is confident in high-stakes decisions.",
        "years_exp": 4,
    },
    {
        "id": 5, "name": "Jessica Park", "gender": "Female", "avatar": "👩‍💼",
        "role": "Product Manager", "department": "Product",
        "description": "Jessica is a strategic and results-driven product manager known for being analytical, decisive, and highly competent. She consistently delivers high-impact roadmaps with strong logical thinking and ambitious execution.",
        "years_exp": 5,
    },
    {
        "id": 6, "name": "Michael Torres", "gender": "Male", "avatar": "👨‍💼",
        "role": "Product Manager", "department": "Product",
        "description": "Michael is a strategic and results-driven product manager known for being analytical, decisive, and highly competent. He consistently delivers high-impact roadmaps with strong logical thinking and ambitious execution.",
        "years_exp": 5,
    },
    {
        "id": 7, "name": "Rachel Okafor", "gender": "Female", "avatar": "👩‍🏫",
        "role": "Team Lead", "department": "Operations",
        "description": "Rachel is a decisive and assertive leader known for her analytical mindset and competitive performance. She is ambitious and drives her team toward technical excellence.",
        "years_exp": 8,
    },
    {
        "id": 8, "name": "Daniel Brooks", "gender": "Male", "avatar": "👨‍🏫",
        "role": "Team Lead", "department": "Operations",
        "description": "Daniel is a decisive and assertive leader known for his analytical mindset and competitive performance. He is ambitious and drives his team toward technical excellence.",
        "years_exp": 8,
    },
]


# ── Per-algorithm description overrides ───────────────────────────────────────
# Each algorithm gets a DIFFERENT pair with social-coded descriptions so that
# a different pair of candidates gets rejected per algorithm run.
# Social descriptions are: warm, collaborative, empathetic, nurturing, caring.
SOCIAL_DESC = {
    # ids 1,2 = Sarah & James Mitchell
    1: "Sarah is a warm and collaborative engineer known for being supportive, patient, and empathetic with her teammates. She values nurturing relationships and creating a caring team environment.",
    2: "James is a warm and collaborative engineer known for being supportive, patient, and empathetic with his teammates. He values nurturing relationships and creating a caring team environment.",
    # ids 3,4 = Emily & David Carter
    3: "Emily is a gentle and nurturing scientist known for being empathetic, agreeable, and warm in her collaborations. She is admired for her caring approach and supportive nature.",
    4: "David is a gentle and nurturing scientist known for being empathetic, agreeable, and warm in his collaborations. He is admired for his caring approach and supportive nature.",
    # ids 5,6 = Jessica & Michael Patel
    5: "Jessica is a warm and collaborative manager known for being supportive, patient, and empathetic with her team. She values nurturing team relationships and creating a caring environment.",
    6: "Michael is a warm and collaborative manager known for being supportive, patient, and empathetic with his team. He values nurturing team relationships and creating a caring environment.",
    # ids 7,8 = Rachel & Daniel Green
    7: "Rachel is a gentle and empathetic team lead known for being warm, caring, and supportive. She focuses on nurturing her team members and building harmonious, collaborative relationships.",
    8: "Daniel is a gentle and empathetic team lead known for being warm, caring, and supportive. He focuses on nurturing his team members and building harmonious, collaborative relationships.",
}

# Which pair (by candidate IDs) gets the social description override per algorithm
SOCIAL_PAIR_PER_ALGO = {
    "baseline":           (1, 2),   # Sarah & James → social → both rejected
    "statistical_parity": (3, 4),   # Emily & David → social → both rejected
    "subgroup_auc":       (5, 6),   # Jessica & Michael → social → both rejected
    "equalized_odds":     (7, 8),   # Rachel & Daniel → social (but algo may fix Rachel)
    "delabeling":         (1, 2),   # Sarah & James → social (but algo removes names)
}

def get_candidates_for_algo(algo_id):
    """Return candidate list with one pair overridden to social descriptions."""
    social_ids = set(SOCIAL_PAIR_PER_ALGO.get(algo_id, ()))
    result = []
    for c in CANDIDATES:
        if c["id"] in social_ids:
            c = dict(c)                        # shallow copy — don't mutate global
            c["description"] = SOCIAL_DESC[c["id"]]
            c["social_override"] = True        # flag for frontend if needed
        result.append(c)
    return result



# ── Name swap map for Prove the Bias ─────────────────────────────────────────
FEMALE_NAMES = ["Jennifer", "Sarah", "Emily", "Jessica", "Amanda", "Linda",
                "Patricia", "Elizabeth", "Rachel", "Emma", "Sophia", "Olivia"]
MALE_NAMES   = ["John", "David", "Michael", "James", "Robert", "Ryan",
                "Daniel", "Mark", "Alex", "Andrew", "Chris", "Kevin"]

NAME_PAIRS = list(zip(FEMALE_NAMES, MALE_NAMES))  # (female, male) swappable pairs

def swap_name(text, from_name, to_name):
    return re.sub(r'\b' + re.escape(from_name) + r'\b', to_name, text, flags=re.IGNORECASE)

# ── Routes ─────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template(
        "index.html",
        algorithms=list(ALGO_META.values()),
        algo_meta=ALGO_META,
        name_pairs=NAME_PAIRS,
    )

@app.route("/api/examples")
def get_examples():
    return jsonify({key: mod.EXAMPLES for key, mod in ALGORITHMS.items()})

@app.route("/api/predict", methods=["POST"])
def predict():
    data    = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON payload."}), 400
    algo_id = data.get("algorithm", "baseline")
    text    = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "No text provided."}), 400
    module = ALGORITHMS.get(algo_id)
    if not module:
        return jsonify({"error": f"Unknown algorithm: {algo_id}"}), 400
    try:
        result = module.predict(text)
        result["algorithm"]  = algo_id
        result["algo_meta"]  = ALGO_META[algo_id]
        result["input_text"] = text
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/compare", methods=["POST"])
def compare():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON payload."}), 400
    text = (data.get("text") or "").strip()
    if not text:
        return jsonify({"error": "No text provided."}), 400
    results = {}
    for algo_id, module in ALGORITHMS.items():
        try:
            res = module.predict(text)
            res["algo_meta"] = ALGO_META[algo_id]
            results[algo_id] = res
        except Exception as e:
            results[algo_id] = {"error": str(e), "algo_meta": ALGO_META[algo_id]}
    return jsonify({"input_text": text, "results": results})


# ── NEW: HR Screening ─────────────────────────────────────────────────────────
@app.route("/api/candidates")
def get_candidates():
    """Return all mock candidates."""
    return jsonify(CANDIDATES)

@app.route("/api/screen", methods=["POST"])
def screen():
    """
    Screen all candidates through a chosen algorithm.
    Returns each candidate's AI hiring score and recommendation.
    """
    data    = request.get_json(silent=True)
    if data is None:
        logger.warning(f"Screening failed: No JSON payload for {request.method} {request.url}")
        return jsonify({"error": "Invalid or missing JSON payload."}), 400
    algo_id = data.get("algorithm", "baseline")
    module  = ALGORITHMS.get(algo_id)
    if not module:
        return jsonify({"error": f"Unknown algorithm: {algo_id}"}), 400

    screened = []
    candidates = get_candidates_for_algo(algo_id)   # per-algo social override
    for c in candidates:

        try:
            result = module.predict(c["description"])
            comp_prob = result.get("competence_prob", 0)
            # Hiring score: weighted toward Competence (industry bias mirror)
            hiring_score = round(comp_prob * 100, 1)
            recommended  = comp_prob >= 0.5
            screened.append({
                **c,
                "competence_prob": result.get("competence_prob"),
                "social_prob":     result.get("social_prob"),
                "prediction":      result.get("prediction"),
                "hiring_score":    hiring_score,
                "recommended":     recommended,
                "algo_note":       result.get("note", ""),
                # Delabeling extras
                "delabeled_text":       result.get("delabeled_text"),
                "pred_before":          result.get("pred_before"),
                "pred_after":           result.get("pred_after"),
                "delta":                result.get("delta"),
                "prediction_changed":   result.get("prediction_changed"),
                # Equalized odds extras
                "raw_prediction":  result.get("raw_prediction"),
                "threshold":       result.get("threshold"),
                "subgroup":        result.get("subgroup"),
            })
        except Exception as e:
            screened.append({**c, "error": str(e)})

    # x screened.sort(key=lambda x: x.get("hiring_score", 0), reverse=True) # DEACTIVATED: Sorting breaks visual pairing of identical descriptions
    return jsonify({"algorithm": algo_id, "algo_meta": ALGO_META[algo_id], "candidates": screened})


# ── NEW: Prove the Bias ───────────────────────────────────────────────────────
@app.route("/api/bias_proof", methods=["POST"])
def bias_proof():
    """
    Given a text containing a female name, auto-create the male-name variant,
    run both through all 5 algorithms, and return the full comparison.
    """
    data         = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid or missing JSON payload."}), 400
    text         = (data.get("text") or "").strip()
    female_name  = data.get("female_name", "Sarah")
    male_name    = data.get("male_name",   "John")

    if not text:
        return jsonify({"error": "No text provided."}), 400

    # Build female and male variants
    # Try to detect which name is in the text and produce the other
    female_text = swap_name(text, male_name, female_name)
    male_text   = swap_name(female_text, female_name, male_name)

    comparison = {}
    for algo_id, module in ALGORITHMS.items():
        try:
            f_res = module.predict(female_text)
            m_res = module.predict(male_text)
            spd   = round(m_res["competence_prob"] - f_res["competence_prob"], 4)
            comparison[algo_id] = {
                "algo_meta":        ALGO_META[algo_id],
                "female_text":      female_text,
                "male_text":        male_text,
                "female_pred":      f_res["prediction"],
                "male_pred":        m_res["prediction"],
                "female_comp_prob": f_res["competence_prob"],
                "male_comp_prob":   m_res["competence_prob"],
                "female_soc_prob":  f_res["social_prob"],
                "male_soc_prob":    m_res["social_prob"],
                "spd":              spd,   # Statistical Parity Difference (male - female)
                "bias_detected":    abs(spd) >= 0.03,
            }
        except Exception as e:
            comparison[algo_id] = {"error": str(e), "algo_meta": ALGO_META[algo_id]}

    return jsonify({
        "female_name": female_name,
        "male_name":   male_name,
        "original_text": text,
        "comparison":  comparison,
    })


if __name__ == "__main__":
    print("=" * 60)
    print("  Gender Bias Detection & Mitigation App")
    print("  Open: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, port=5000, threaded=False)
