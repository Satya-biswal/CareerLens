import os
import sys
import json
import logging
import requests
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
import shap

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

frontend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
app = Flask(__name__, static_folder=frontend_dir, static_url_path="")
CORS(app)

# Global variables for models and metadata
models_ready = False
clf_model = None
reg_model = None
clf_explainer = None
reg_explainer = None
encoders = {}
feature_columns = []
model_metrics = {}

CATEGORICAL_COLS = [
    "gender",
    "course_type",
    "specialization",
    "institute_tier",
    "target_sector"
]

NUMERICAL_COLS = [
    "age",
    "year_of_study",
    "cgpa",
    "backlogs",
    "internship_months",
    "internship_performance",
    "skill_certifications",
    "projects",
    "extracurricular_score",
    "historical_placement_rate",
    "institute_avg_salary",
    "placement_cell_activity",
    "recruiter_participation",
    "job_demand_index",
    "region_job_density",
    "macroeconomic_index",
    "job_portal_activity",
    "interview_pipeline",
    "resume_updates",
    "mock_interviews",
    "aptitude_test_score"
]

CLASS_LABELS = [
    "Placed within 3 months",
    "Placed within 6 months",
    "Placed within 12 months",
    "High Risk Delayed"
]

# API Keys
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

def generate_synthetic_data(n_samples=8000, random_state=42):
    np.random.seed(random_state)
    logger.info(f"Generating {n_samples} synthetic student records for training...")
    
    genders = np.random.choice(["Male", "Female", "Other"], size=n_samples, p=[0.55, 0.43, 0.02])
    course_types = np.random.choice(["Engineering", "Management", "Commerce", "Science", "Arts", "Other"], size=n_samples, p=[0.50, 0.20, 0.12, 0.10, 0.05, 0.03])
    
    specializations = []
    for c in course_types:
        if c == "Engineering":
            s = np.random.choice(["Computer Science", "Data Science / AI", "Electronics", "Mechanical", "Core Engineering"], p=[0.40, 0.25, 0.15, 0.12, 0.08])
        elif c == "Management":
            s = np.random.choice(["Finance", "Marketing", "General", "Data Science / AI"], p=[0.35, 0.35, 0.20, 0.10])
        elif c == "Commerce":
            s = np.random.choice(["Finance", "General", "Marketing"], p=[0.55, 0.30, 0.15])
        else:
            s = np.random.choice(["General", "Data Science / AI", "Other"], p=[0.60, 0.20, 0.20])
        specializations.append(s)
        
    institute_tiers = np.random.choice(["Tier1", "Tier2", "Tier3"], size=n_samples, p=[0.20, 0.45, 0.35])
    target_sectors = np.random.choice(["IT", "BFSI", "Healthcare", "Manufacturing", "Consulting", "Core Engineering", "Other"], size=n_samples, p=[0.40, 0.20, 0.10, 0.10, 0.10, 0.06, 0.04])
    
    age = np.random.randint(20, 26, size=n_samples)
    year_of_study = np.random.choice([3, 4], size=n_samples, p=[0.25, 0.75])
    
    cgpa = np.clip(np.random.normal(7.4, 1.2, size=n_samples), 4.5, 9.9)
    tier_mult = np.where(institute_tiers == "Tier1", 1.25, np.where(institute_tiers == "Tier2", 1.0, 0.8))
    
    backlogs = np.random.choice([0, 1, 2, 3, 4, 5], size=n_samples, p=[0.65, 0.18, 0.09, 0.04, 0.02, 0.02])
    internship_months = np.clip(np.random.poisson(3.5, size=n_samples) * (tier_mult * 0.8), 0, 18).astype(int)
    internship_performance = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.05, 0.12, 0.38, 0.30, 0.15])
    skill_certifications = np.random.poisson(2.5, size=n_samples)
    projects = np.random.poisson(3.2, size=n_samples)
    extracurricular_score = np.random.randint(1, 11, size=n_samples)
    
    hist_place_rate = np.clip(np.random.normal(65 * tier_mult, 12, size=n_samples), 20, 99)
    inst_avg_salary = np.clip(np.random.normal(7.0 * (tier_mult**1.5), 2.5, size=n_samples), 2.8, 32.0)
    placement_cell_act = np.clip(np.random.normal(6.5 * tier_mult, 1.8, size=n_samples), 1, 10).astype(int)
    recruiter_part = np.clip(np.random.normal(60 * tier_mult, 25, size=n_samples), 8, 180).astype(int)
    
    job_demand_index = np.random.randint(35, 98, size=n_samples)
    region_job_density = np.random.randint(30, 95, size=n_samples)
    macroeconomic_index = np.random.randint(40, 95, size=n_samples)
    
    job_portal_activity = np.random.randint(1, 11, size=n_samples)
    interview_pipeline = np.clip(np.random.poisson(1.8 * tier_mult, size=n_samples), 0, 8).astype(int)
    resume_updates = np.random.randint(1, 8, size=n_samples)
    mock_interviews = np.random.randint(0, 8, size=n_samples)
    aptitude_test_score = np.clip(np.random.normal(68, 15, size=n_samples), 25, 99)
    
    placement_score = (
        (cgpa - 5.0) * 12.0
        - (backlogs * 16.0)
        + (internship_months * 4.0)
        + (internship_performance * 6.0)
        + (skill_certifications * 4.5)
        + (projects * 5.0)
        + (tier_mult * 20.0)
        + (hist_place_rate * 0.35)
        + (job_demand_index * 0.25)
        + (interview_pipeline * 7.5)
        + (mock_interviews * 3.0)
        + (aptitude_test_score * 0.3)
        + np.random.normal(0, 12, size=n_samples)
    )
    
    q70, q40, q18 = np.percentile(placement_score, [68, 38, 16])
    timeline_class = np.zeros(n_samples, dtype=int)
    timeline_class[placement_score >= q70] = 0
    timeline_class[(placement_score < q70) & (placement_score >= q40)] = 1
    timeline_class[(placement_score < q40) & (placement_score >= q18)] = 2
    timeline_class[placement_score < q18] = 3
    
    base_sal = inst_avg_salary * 0.75 + (cgpa * 0.8) + (skill_certifications * 0.6) + (projects * 0.5) + (internship_months * 0.4)
    spec_mult = np.array([1.35 if "Computer" in s or "Data" in s or "AI" in s else (1.2 if "Finance" in s else 1.0) for s in specializations])
    salary_lpa = np.clip(base_sal * spec_mult + np.random.normal(0, 1.2, size=n_samples) - (backlogs * 0.5), 2.5, 45.0)
    salary_lpa = np.round(salary_lpa, 2)
    
    df = pd.DataFrame({
        "age": age,
        "gender": genders,
        "course_type": course_types,
        "specialization": specializations,
        "year_of_study": year_of_study,
        "cgpa": np.round(cgpa, 2),
        "backlogs": backlogs,
        "internship_months": internship_months,
        "internship_performance": internship_performance,
        "skill_certifications": skill_certifications,
        "projects": projects,
        "extracurricular_score": extracurricular_score,
        "institute_tier": institute_tiers,
        "historical_placement_rate": np.round(hist_place_rate, 1),
        "institute_avg_salary": np.round(inst_avg_salary, 2),
        "placement_cell_activity": placement_cell_act,
        "recruiter_participation": recruiter_part,
        "target_sector": target_sectors,
        "job_demand_index": job_demand_index,
        "region_job_density": region_job_density,
        "macroeconomic_index": macroeconomic_index,
        "job_portal_activity": job_portal_activity,
        "interview_pipeline": interview_pipeline,
        "resume_updates": resume_updates,
        "mock_interviews": mock_interviews,
        "aptitude_test_score": np.round(aptitude_test_score, 1),
        "placement_timeline": timeline_class,
        "salary_lpa": salary_lpa
    })
    
    return df

def train_models():
    global models_ready, clf_model, reg_model, clf_explainer, reg_explainer, encoders, feature_columns, model_metrics
    try:
        csv_path = os.path.join(os.path.dirname(__file__), "placement_data_100k_lpa.csv")
        if os.path.exists(csv_path):
            logger.info(f"Loading dataset from {csv_path}...")
            df = pd.read_csv(csv_path)
        else:
            logger.info("Using synthetic data generation...")
            df = generate_synthetic_data(n_samples=8000)
            
        feature_columns = NUMERICAL_COLS + CATEGORICAL_COLS
        
        X = df[feature_columns].copy()
        encoders = {}
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
            
        y_clf = df["placement_timeline"].values
        y_reg = df["salary_lpa"].values
        
        X_train, X_test, y_clf_train, y_clf_test, y_reg_train, y_reg_test = train_test_split(
            X, y_clf, y_reg, test_size=0.2, random_state=42, stratify=y_clf
        )
        
        logger.info("Training LightGBM Multiclass Classifier...")
        clf_model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=4,
            n_estimators=120,
            learning_rate=0.07,
            num_leaves=31,
            random_state=42,
            verbose=-1
        )
        clf_model.fit(X_train, y_clf_train)
        
        clf_preds = clf_model.predict(X_test)
        clf_acc = accuracy_score(y_clf_test, clf_preds)
        clf_f1 = f1_score(y_clf_test, clf_preds, average="weighted")
        
        logger.info("Training LightGBM Regressor...")
        reg_model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=120,
            learning_rate=0.07,
            num_leaves=31,
            random_state=42,
            verbose=-1
        )
        reg_model.fit(X_train, y_reg_train)
        
        reg_preds = reg_model.predict(X_test)
        reg_rmse = np.sqrt(mean_squared_error(y_reg_test, reg_preds))
        reg_r2 = r2_score(y_reg_test, reg_preds)
        
        logger.info("Initializing SHAP TreeExplainers...")
        clf_explainer = shap.TreeExplainer(clf_model)
        reg_explainer = shap.TreeExplainer(reg_model)
        
        model_metrics = {
            "clf_accuracy": round(float(clf_acc), 4),
            "clf_f1": round(float(clf_f1), 4),
            "reg_rmse_lpa": round(float(reg_rmse), 3),
            "reg_r2": round(float(reg_r2), 4),
            "total_features": len(feature_columns),
            "trained_samples": len(df)
        }
        
        models_ready = True
        logger.info(f"Models trained successfully! Metrics: {model_metrics}")
    except Exception as e:
        logger.error(f"Failed to train models: {e}", exc_info=True)
        raise e
def get_groq_commentary(student_data, predicted_class_idx, predicted_salary, salary_range, risk_level, top_features):
    global GROQ_API_KEY
    if not GROQ_API_KEY:
        return None
        
    try:
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        
        prompt = f"""
You are an expert AI Career and Education Loan Risk Assessment Analyst for CareerLens AI.
Analyze the following student profile, Machine Learning predictions, and SHAP feature drivers.

--- PREDICTIONS & PROFILE ---
- Placement Timeline: {CLASS_LABELS[predicted_class_idx]}
- Expected Salary: ₹{predicted_salary:.2f} LPA (Range: ₹{salary_range[0]:.2f} - ₹{salary_range[1]:.2f} LPA)
- Risk Level: {risk_level}
- Student: Course={student_data.get('course_type')}, Spec={student_data.get('specialization')}, Tier={student_data.get('institute_tier')}, CGPA={student_data.get('cgpa')}, Backlogs={student_data.get('backlogs')}, Internships={student_data.get('internship_months')}mo, Certs={student_data.get('skill_certifications')}, Projects={student_data.get('projects')}, Pipeline Leads={student_data.get('interview_pipeline')}
- Top SHAP Drivers: {json.dumps(top_features[:6])}

Return STRICTLY a JSON object with this exact structure (NO extra text, NO markdown codeblocks):
{{
  "summary": "2-3 concise sentences summarizing student placement viability and salary outlook in plain English.",
  "strengths": ["Key strength 1", "Key strength 2", "Key strength 3"],
  "concerns": ["Key risk factor 1", "Key risk factor 2"],
  "recommendations": ["Actionable step 1", "Actionable step 2", "Actionable step 3"],
  "lender_alert": "1-2 sentences direct actionable guidance for education loan repayment risk."
}}
"""
        payload = {
            "model": "openai/gpt-oss-120b",
            "messages": [
                {"role": "system", "content": "You are a professional credit and placement intelligence risk analyst. Always respond in valid JSON format."},
                {"role": "user", "content": prompt}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
            "max_tokens": 500
        }
        
        res = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=12)
        if res.status_code == 200:
            res_json = res.json()
            content = res_json["choices"][0]["message"]["content"].strip()
            data = json.loads(content)
            data["engine"] = "Groq AI (GPT OSS 120B · Ultra-fast)"
            return data
        else:
            logger.warning(f"Groq API returned {res.status_code}: {res.text}")
            return None
    except Exception as e:
        logger.warning(f"Groq API error: {e}")
        return None

def generate_rule_based_ai_commentary(student_data, predicted_class_idx, predicted_salary, risk_level, top_features):
    cgpa = float(student_data.get("cgpa", 7.0))
    backlogs = int(student_data.get("backlogs", 0))
    tier = str(student_data.get("institute_tier", "Tier2"))
    internships = int(student_data.get("internship_months", 0))
    certs = int(student_data.get("skill_certifications", 0))
    projects = int(student_data.get("projects", 0))
    mock_ints = int(student_data.get("mock_interviews", 0))
    pipeline = int(student_data.get("interview_pipeline", 0))
    spec = str(student_data.get("specialization", "General"))
    
    strengths = []
    concerns = []
    recommendations = []
    
    if cgpa >= 8.5:
        strengths.append(f"Strong academic standing with CGPA of {cgpa:.2f} providing high initial screening clearance.")
    elif cgpa >= 7.5:
        strengths.append(f"Consistent academic record with CGPA of {cgpa:.2f}.")
        
    if tier == "Tier1":
        strengths.append("High-reputation Tier-1 campus placement ecosystem with direct access to marquee recruiters.")
    elif tier == "Tier2":
        strengths.append("Tier-2 institutional placement track record with stable regional employer relations.")
        
    if internships >= 3:
        strengths.append(f"Substantial practical industry exposure ({internships} months of internship experience).")
    if certs >= 2:
        strengths.append(f"Demonstrated self-directed learning with {certs} verified technical/industry certifications.")
    if projects >= 3:
        strengths.append(f"Solid portfolio of {projects} practical applied projects in {spec}.")
        
    if not strengths:
        strengths.append("Active participation in placement preparation activities and baseline domain coursework.")
        
    if backlogs > 0:
        concerns.append(f"Presence of {backlogs} active/historical backlog(s) may disqualify applicant from rigid corporate screening filters.")
    if internships == 0:
        concerns.append("Lack of formal internship or industry experience hampers competitive positioning.")
    if tier == "Tier3":
        concerns.append("Tier-3 institute footprint requires proactive off-campus outreach and portfolio differentiation.")
    if pipeline <= 1:
        concerns.append(f"Sparse active interview pipeline ({pipeline} leads), indicating vulnerability to market hiring freezes.")
    if mock_ints < 2:
        concerns.append("Limited mock interview drills may lead to sub-optimal conversion in technical and behavioral rounds.")
        
    if not concerns:
        concerns.append("Competitive job market dynamics necessitate maintaining consistent pipeline activity.")
        
    if backlogs > 0:
        recommendations.append(f"Priority 1: Clear all remaining {backlogs} backlogs immediately to unlock tier-1 eligibility filters.")
    elif internships == 0:
        recommendations.append("Priority 1: Secure a 2-3 month virtual or industry internship/freelance project to validate applied competence.")
    else:
        recommendations.append("Priority 1: Accelerate active applications across job portals and alumni referrals to expand interview pipeline.")
        
    if certs < 2:
        recommendations.append("Priority 2: Earn 1-2 recognized industry certifications in high-demand tools (e.g. AWS, System Design, Advanced Analytics).")
    else:
        recommendations.append("Priority 2: Refine resume with quantifiable impact metrics and optimize ATS keyword density.")
        
    if mock_ints < 3:
        recommendations.append("Priority 3: Complete at least 3-5 structured peer/mentor mock interviews to boost round conversion rate.")
    else:
        recommendations.append("Priority 3: Focus on domain case studies and company-specific coding/analytical round patterns.")
        
    timeline_desc = CLASS_LABELS[predicted_class_idx]
    summary = (
        f"Candidate presents a {risk_level.lower()}-risk profile with an expected placement outcome '{timeline_desc}' "
        f"and an estimated starting package of ₹{predicted_salary:.2f} LPA. Key drivers include academic track record "
        f"(CGPA: {cgpa:.2f}), institute tier ({tier}), and practical project portfolio ({projects} projects, {internships} internship months)."
    )
    
    if risk_level == "Low":
        lender_alert = (
            f"LOW REPAYMENT RISK: Fast placement within 3 months anticipated at ~₹{predicted_salary:.2f} LPA. "
            f"Recommended for standard loan terms with standard 6-month moratorium post graduation."
        )
    elif risk_level == "Medium":
        lender_alert = (
            f"MODERATE REPAYMENT RISK: Placement expected within 6 months at ~₹{predicted_salary:.2f} LPA. "
            f"Recommended loan sanction with standard 6-9 month grace period and career milestone tracking."
        )
    elif risk_level == "Medium-High":
        lender_alert = (
            f"ELEVATED REPAYMENT RISK: Placement estimated within 6-12 months. Recommend extended 9-12 month moratorium, "
            f"co-borrower inclusion, and mandatory enrollment in placement enablement programs."
        )
    else:
        lender_alert = (
            f"HIGH REPAYMENT RISK: Placement delay exceeding 12 months likely due to profile friction (backlogs/tier/pipeline). "
            f"Strict underwriter review required: recommend mandatory co-signer, structured milestone-based disbursement, and 12-month moratorium."
        )
        
    return {
        "summary": summary,
        "strengths": strengths[:3],
        "concerns": concerns[:3],
        "recommendations": recommendations[:3],
        "lender_alert": lender_alert,
        "engine": "Rule-Based AI Engine (Built-in)"
    }

def get_ai_commentary(student_data, predicted_class_idx, predicted_salary, salary_range, risk_level, top_features):
    groq_res = get_groq_commentary(student_data, predicted_class_idx, predicted_salary, salary_range, risk_level, top_features)
    if groq_res:
        return groq_res
    return generate_rule_based_ai_commentary(student_data, predicted_class_idx, predicted_salary, risk_level, top_features)

@app.route("/", methods=["GET"])
def root():
    return send_from_directory(frontend_dir, "index.html")

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "healthy" if models_ready else "initializing",
        "models_ready": models_ready,
        "groq_configured": bool(GROQ_API_KEY),
        "gemini_configured": bool(GEMINI_API_KEY),
        "total_features": len(feature_columns),
        "metrics": model_metrics
    })

@app.route("/api/model-info", methods=["GET"])
def model_info():
    if not models_ready:
        return jsonify({"error": "Models are still training"}), 503
        
    return jsonify({
        "features": {
            "categorical": CATEGORICAL_COLS,
            "numerical": NUMERICAL_COLS,
            "all": feature_columns
        },
        "classes": CLASS_LABELS,
        "metrics": model_metrics
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    if not models_ready:
        return jsonify({"error": "Models are still training. Please retry in a few seconds."}), 503
        
    try:
        payload = request.get_json() or {}
        
        row = {}
        for col in NUMERICAL_COLS:
            val = payload.get(col, 0)
            try:
                row[col] = float(val)
            except Exception:
                row[col] = 0.0
                
        for col in CATEGORICAL_COLS:
            val = str(payload.get(col, "Other"))
            le = encoders.get(col)
            if le:
                if val in le.classes_:
                    row[col] = int(le.transform([val])[0])
                else:
                    row[col] = 0
            else:
                row[col] = 0
                
        feature_df = pd.DataFrame([row])[feature_columns]
        
        clf_probs = clf_model.predict_proba(feature_df)[0]
        pred_class_idx = int(np.argmax(clf_probs))
        pred_timeline = CLASS_LABELS[pred_class_idx]
        
        pred_salary = float(reg_model.predict(feature_df)[0])
        pred_salary = max(2.5, round(pred_salary, 2))
        salary_min = max(2.0, round(pred_salary * 0.88, 2))
        salary_max = round(pred_salary * 1.15, 2)
        
        if pred_class_idx == 0 and clf_probs[0] >= 0.45:
            risk_level = "Low"
            risk_color = "#10b981"
        elif pred_class_idx == 1 or (pred_class_idx == 0 and clf_probs[0] < 0.45):
            risk_level = "Medium"
            risk_color = "#f59e0b"
        elif pred_class_idx == 2:
            risk_level = "Medium-High"
            risk_color = "#f97316"
        else:
            risk_level = "High"
            risk_color = "#ef4444"
            
        shap_values_clf = clf_explainer.shap_values(feature_df)
        if isinstance(shap_values_clf, list):
            target_shap = shap_values_clf[pred_class_idx][0]
        elif len(shap_values_clf.shape) == 3:
            target_shap = shap_values_clf[0, :, pred_class_idx]
        else:
            target_shap = shap_values_clf[0]
            
        feature_shap_pairs = []
        for i, col in enumerate(feature_columns):
            orig_val = payload.get(col, row[col])
            impact = float(target_shap[i])
            feature_shap_pairs.append({
                "feature": col.replace("_", " ").title(),
                "raw_key": col,
                "value": orig_val,
                "impact": round(impact, 4),
                "direction": "positive" if impact > 0 else "negative"
            })
            
        feature_shap_pairs.sort(key=lambda x: abs(x["impact"]), reverse=True)
        top_shap_features = feature_shap_pairs[:10]
        
        ai_commentary = get_ai_commentary(
            student_data=payload,
            predicted_class_idx=pred_class_idx,
            predicted_salary=pred_salary,
            salary_range=(salary_min, salary_max),
            risk_level=risk_level,
            top_features=top_shap_features
        )
        
        response_data = {
            "placement_timeline": pred_timeline,
            "predicted_class_index": pred_class_idx,
            "class_probabilities": {
                CLASS_LABELS[i]: round(float(clf_probs[i]), 4) for i in range(len(CLASS_LABELS))
            },
            "salary_lpa": {
                "predicted": pred_salary,
                "range_min": salary_min,
                "range_max": salary_max,
                "formatted": f"₹{pred_salary:.2f} LPA"
            },
            "risk_assessment": {
                "level": risk_level,
                "color": risk_color,
                "score_percent": round((1 - float(clf_probs[0])) * 100, 1)
            },
            "shap_analysis": {
                "top_features": top_shap_features,
                "base_value": round(float(clf_explainer.expected_value[pred_class_idx] if isinstance(clf_explainer.expected_value, (list, np.ndarray)) else clf_explainer.expected_value), 4)
            },
            "ai_insights": ai_commentary
        }
        
        return jsonify(response_data)
        
    except Exception as e:
        logger.error(f"Error in /api/predict: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

@app.route("/api/set-groq-key", methods=["POST"])
def set_groq_key():
    global GROQ_API_KEY
    data = request.get_json() or {}
    key = data.get("api_key", "").strip()
    if not key:
        return jsonify({"error": "No API key provided"}), 400
        
    GROQ_API_KEY = key
    os.environ["GROQ_API_KEY"] = key
    return jsonify({"message": "Groq API key updated and active!", "active": True})

if __name__ == "__main__":
    train_models()
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"CareerLens AI Backend running on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)