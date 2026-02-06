# 🎯 Customer Churn Prediction System

[![Python](https://img.shields.io/badge/Python-3.7%2B-blue.svg)](https://www.python.org/)
[![ML](https://img.shields.io/badge/ML-XGBoost-green.svg)](https://xgboost.ai/)
[![Accuracy](https://img.shields.io/badge/Accuracy-86.5%25-success.svg)](https://github.com)

> End-to-end ML solution predicting customer churn with 86.5% accuracy. Identifies 849 high-risk customers and provides $269,900 retention strategy recommendations.

---

## 📋 Contents

[Overview](#-overview) • [Business Impact](#-business-impact) • [Installation](#-installation) • [Usage](#-usage) • [Project Structure](#-project-structure) • [Model Performance](#-model-performance) • [GitHub Push](#-github-setup)

---

## 🎯 Overview

Predicts which customers will churn **before they leave** using XGBoost ML model trained on 10,000 customer records. Acquiring new customers costs **5-7x more** than retention - this system enables proactive intervention.

**Key Capabilities:**
- ✅ 86.5% prediction accuracy with 0.8686 ROC-AUC
- ✅ Risk segmentation (High/Medium/Low) for targeted campaigns
- ✅ Automated PDF reports + Power BI dashboards
- ✅ Feature importance analysis (Age, Geography, Products drive churn)

---

## 💼 Business Impact

| Metric | Value |
|--------|-------|
| **High-Risk Customers** | 849 (8.5%) - Need immediate action |
| **Medium-Risk** | 1,188 (11.9%) - Proactive engagement |
| **Retention Budget** | $269,900 ($200/high-risk + $100/medium) |
| **Expected ROI** | 40-50% retention = ~900 customers saved |
| **Cost Savings** | Retention << acquisition cost |

**Strategic Value:** Proactive targeting, optimized spending, data-driven decisions replace reactive blanket campaigns.

---

## 🚀 Installation

```bash
# Clone repository
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python 3.7+, numpy, pandas, scikit-learn, xgboost, matplotlib

---

## 💻 Usage

**Step 1: Train Model & Generate Predictions**
```bash
cd Code
python churn_prediction.py
```
- Trains 3 models (Logistic Regression, Random Forest, XGBoost)
- Selects best model (XGBoost with ROC-AUC: 0.8686)
- Generates predictions with risk scores
- Creates outputs in `Code/outputs/` (~4 seconds)

**Step 2: Generate Business Report** (Optional)
```bash
python generate_report.py
```
- Creates 5-page PDF with executive summary, insights, recommendations

**Outputs:**
```
outputs/
├── churn_predictions.csv         # All customers + risk scores
├── model_metrics.csv             # Model comparison
├── feature_importance.csv        # Top churn drivers
├── feature_importance_chart.png
├── confusion_matrix_chart.png
└── BUSINESS_CHURN_REPORT.pdf
```

**Customize Risk Thresholds:**
```python
# Edit in churn_prediction.py
def assign_risk_segment(prob):
    if prob >= 0.70: return "High Risk"
    elif prob >= 0.40: return "Medium Risk"
    else: return "Low Risk"
```

---

## 📂 Project Structure

```
FUTURE_ML_TASK-2/
├── Code/
│   ├── churn_prediction.py       # ML pipeline (415 lines)
│   ├── generate_report.py        # PDF report generator (639 lines)
│   ├── Churn_Modelling.csv       # Training data (10k records)
│   └── outputs/                  # Generated results
├── Power Bi/
│   └── Churn prediction.pbix     # Interactive dashboard
├── Data/                         # Raw data backup
├── README.md
├── .gitignore                    # Excludes venv, cache
└── requirements.txt
```

**Key Files:**
- `churn_prediction.py` - Data preprocessing, feature engineering, model training, predictions
- `generate_report.py` - Business analysis, visualizations, PDF generation
- `churn_predictions.csv` - Main output with customer risk scores
- `Churn prediction.pbix` - Power BI dashboard for interactive analysis

---

## 📊 Model Performance

**Model Comparison:**

| Model | Accuracy | Precision | Recall | ROC-AUC | Training Time |
|-------|----------|-----------|--------|---------|---------------|
| **XGBoost** ⭐ | **86.5%** | **72.9%** | **47.4%** | **0.8686** | 1.00s |
| Random Forest | 86.0% | 71.1% | 46.0% | 0.8608 | 2.73s |
| Logistic Regression | 81.0% | 55.1% | 21.2% | 0.7462 | 0.03s |

**Confusion Matrix (XGBoost Test Set):**
```
                 Predicted: No Churn    Predicted: Churn
Actual No Churn         1,571                 24
Actual Churn              214                191
```
- **98.5% specificity** - Very low false alarms (only 24/1,595)
- **47.4% recall** - Catches half of actual churners
- **Business value:** No wasted retention spend on false positives

**Top 5 Churn Drivers:**
1. Age - Older customers churn more
2. Geography (Germany) - Geographic patterns exist
3. Number of Products - Product count impacts loyalty
4. Active Member Status - Inactive = higher risk
5. Account Balance - Balance patterns predict churn

---

## 📈 Results & Outputs

**churn_predictions.csv** contains:
- Customer ID, demographics (age, gender, geography)
- Account details (balance, products, tenure, activity)
- `churn_prediction` (0/1) and `churn_probability` (0-1)
- `risk_segment` (High/Medium/Low)

**BUSINESS_CHURN_REPORT.pdf** includes:
- Page 1: Executive summary with key metrics
- Page 2: Risk segmentation analysis + retention budgets
- Page 3: Geographic/demographic insights
- Page 4: Model performance + feature importance
- Page 5: High-risk customer priority list

**Power BI Dashboard** (`Power Bi/Churn prediction.pbix`):
- Interactive filters (geography, age, gender, risk)
- KPI cards (total customers, churn rate, risk counts)
- Visualizations (distributions, trends, demographics)
- Drill-down capabilities for detailed analysis

---

## 🛠️ Technical Stack

**Core:** Python 3.7+, scikit-learn, XGBoost, pandas, NumPy, matplotlib  
**Pipeline:** Data cleaning → Feature engineering → Model training → Evaluation → Predictions  
**Techniques:** Class balancing, permutation feature importance, stratified sampling, pipeline automation

**ML Workflow:**
```
Raw CSV → Clean data → Engineer features (balance-to-salary, age groups)
→ Train-test split (80/20) → Preprocess (StandardScaler + OneHotEncoder)
→ Train 3 models → Select best (ROC-AUC) → Generate predictions
→ Risk segmentation → Output CSVs + charts + PDF
```

---

## 🚀 GitHub Setup

**First-Time Push:**
```bash
cd d:\FUTURE_ML_TASK-2
git init
git add .
git commit -m "Initial commit: Customer Churn Prediction System"

# Create repo on GitHub (github.com/new), then:
git remote add origin https://github.com/YOUR_USERNAME/customer-churn-prediction.git
git branch -M main
git push -u origin main
```

**Future Updates:**
```bash
git add .
git commit -m "Your changes description"
git push
```

**Protected by .gitignore:**
❌ `Code/.venv/` - Virtual environment  
❌ `__pycache__/` - Python cache  
❌ `.vscode/`, `*.tmp` - IDE/temp files  
✅ Code, data, outputs, docs - All pushed

**Common Commands:**
- `git status` - Check changes
- `git log` - View history
- `git pull` - Get updates

---

## 📌 Status & Roadmap

**✅ Production Ready** - Fully functional system

**Completed:**
✅ Multi-model pipeline (3 algorithms)  
✅ Automated selection (ROC-AUC based)  
✅ Risk segmentation system  
✅ PDF report generation  
✅ Power BI dashboard  

**Future:**
- [ ] Real-time API (Flask/FastAPI)
- [ ] Web dashboard
- [ ] Auto-retraining pipeline
- [ ] CRM integration

---

**Contributing:** Report bugs, suggest features, submit PRs via GitHub Issues. Follow PEP 8 style guide.

<div align="center">

**⭐ Star this repo if helpful! ⭐**

*Built with Python, scikit-learn, XGBoost*

</div>
