# 🎓 CareerLens AI — Placement Intelligence Platform( Tenzorx 2026 National Hackathon)

An end-to-end AI-powered web application that predicts student placement timelines, estimates starting salaries, and generates explainable risk assessments for education loan lenders — powered by **LightGBM**, **SHAP**, and **Google Gemini AI**.

---

## 🏗 Project Structure

```
career-success/
├── backend/
│   ├── app.py              ← Flask API server + ML models + SHAP + Gemini
│   └── requirements.txt    ← Python dependencies
├── frontend/
│   └── index.html          ← Single-file React-style UI (vanilla JS)
├── start.sh                ← Mac/Linux startup script
├── start.bat               ← Windows startup script
└── README.md
```

---

## 🚀 Quick Start

### Mac / Linux
```bash
chmod +x start.sh
./start.sh
```

### Windows
Double-click `start.bat` or run:
```cmd
start.bat
```

That's it! The script will:
1. Create a Python virtual environment
2. Install all dependencies
3. Train the ML models (first run ~30s)
4. Start the Flask backend on **http://localhost:5000**
5. Open the frontend in your browser

---

## 🛠 Manual Setup (if scripts don't work)

```bash
# 1. Create & activate virtual environment
cd backend
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Set Gemini key
export GEMINI_API_KEY="your_key_here"

# 4. Start backend
python app.py

# 5. Open frontend (in new terminal or browser)
open ../frontend/index.html
```

---

## 🔑 Gemini API Key

The AI commentary (summaries, recommendations, lender alerts) is powered by **Google Gemini 1.5 Flash**.

**Get a FREE key:** https://aistudio.google.com/app/apikey

You can set it:
- **Before startup:** via environment variable `GEMINI_API_KEY`
- **During startup:** the script will ask you
- **After startup:** click ⚙ **Gemini API Key** button in the top-right of the UI

---

## 🧠 How It Works

### Model Architecture

| Component | Details |
|-----------|---------|
| **Classification** | LightGBM Multiclass — predicts placement timeline (3/6/12 months or High Risk) |
| **Regression** | LightGBM Regressor — predicts expected starting salary (LPA) |
| **Explainability** | SHAP TreeExplainer — identifies top 10 features driving each prediction |
| **AI Commentary** | Google Gemini 1.5 Flash — generates summaries, recommendations, lender alerts |

### Input Features (26 total)

**Student Academic:**
- Age, Gender, Course Type, Specialization, Year of Study
- CGPA, Backlogs, Internship Duration & Performance
- Skill Certifications, Projects, Extracurricular Score

**Institute Level:**
- Institute Tier (Tier1/2/3)
- Historical Placement Rate, Average Salary
- Placement Cell Activity, Recruiter Participation

**Industry & Market:**
- Target Sector (IT/BFSI/Healthcare/Manufacturing/Other)
- Job Demand Index, Region Job Density, Macroeconomic Index

**Real-Time Signals:**
- Job Portal Activity, Interview Pipeline, Resume Updates, Mock Interviews

### Outputs

| Output | Description |
|--------|-------------|
| **Placement Timeline** | Placed within 3/6/12 months or High Risk Delayed |
| **Class Probabilities** | Probability distribution across all 4 classes |
| **Salary Prediction** | Point estimate + confidence range (LPA) |
| **Risk Level** | Low / Medium / Medium-High / High |
| **SHAP Features** | Top 10 features with positive/negative attribution |
| **AI Summary** | Gemini-generated plain English analysis |
| **Strengths & Concerns** | Bullet-point profile assessment |
| **Recommendations** | 3 actionable next steps |
| **Lender Alert** | Single-sentence repayment risk alert |

---

## 🌐 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Check backend status |
| `/api/model-info` | GET | Get feature list, classes, metrics |
| `/api/predict` | POST | Run prediction on student profile |
| `/api/set-gemini-key` | POST | Update Gemini API key at runtime |

### Example Request
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "cgpa": 8.5,
    "internship_months": 6,
    "skill_certifications": 3,
    "institute_tier": "Tier1",
    "course_type": "Engineering",
    "sector": "IT",
    "job_demand_index": 80,
    ...
  }'
```

---

## 📦 Dependencies

```
flask, flask-cors          ← Web server
lightgbm                   ← ML models
scikit-learn               ← Preprocessing & metrics
shap                       ← Explainability
numpy, pandas              ← Data processing
google-generativeai        ← Gemini AI commentary
```

---

## 🎯 Problem Statement Alignment

This system addresses **Placement Risk Modeling for Education Loan Borrowers**:

✅ Predicts placement timeline (3/6/12 months + high risk)  
✅ Estimates expected starting salary  
✅ Identifies high-risk students for early lender intervention  
✅ SHAP explainability for model transparency  
✅ Gemini AI-generated plain-English summaries  
✅ Actionable recommendations (skill-up, resume, interviews)  
✅ Lender-specific risk alerts  

---

## 🔧 Customization

**To use the original Kaggle dataset instead of synthetic data:**
1. Download `placement_data_100k_lpa.csv`
2. Place it in the `backend/` folder
3. In `app.py`, replace the `generate_synthetic_data()` call in `train_models()` with:
   ```python
   df = pd.read_csv("backend/placement_data_100k_lpa.csv")
   # Then apply the column drops from the notebook
   ```

**To add Optuna hyperparameter tuning:** The `objective_clf` and `objective_reg` functions from the notebook can replace the fixed params in `train_models()`.

screenshots of model working 
<img width="1911" height="868" alt="Screenshot 2026-08-20 141215" src="https://github.com/user-attachments/assets/770b74fc-a048-44ca-9fca-973bb51df59f" />

<img width="1082" height="870" alt="image" src="https://github.com/user-attachments/assets/ddba5e89-225e-4b10-870a-11678a6b8ff2" />


CERTICATE OF PARTICIPATION
<img width="3391" height="1787" alt="tenzorx hackathon participate certificate" src="https://github.com/user-attachments/assets/5347af47-e0b2-4b0c-a658-892e8a88f49d" />

