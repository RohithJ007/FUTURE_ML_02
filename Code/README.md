# Customer Churn Prediction System - Complete Guide

**A Complete End-to-End Machine Learning Project for Predicting Customer Churn**

---

## 📖 Table of Contents
1. [What is This Project?](#what-is-this-project)
2. [Project Workflow](#project-workflow)
3. [Getting Started](#getting-started)
4. [Understanding the Files](#understanding-the-files)
5. [How to Run the Project](#how-to-run-the-project)
6. [Understanding the Results](#understanding-the-results)
7. [Creating Power BI Dashboard](#creating-power-bi-dashboard)
8. [Technical Details](#technical-details)
9. [Business Insights](#business-insights)
10. [Troubleshooting](#troubleshooting)

---

## 🎯 What is This Project?

### The Problem
Banks lose customers (called "churn") every year. Finding new customers costs 5-7 times more than keeping existing ones. This project uses machine learning to:
- **Predict which customers will leave** before they actually leave
- **Identify high-risk customers** who need immediate attention
- **Provide actionable insights** to save customers and revenue

### The Solution
A machine learning system that:
1. Analyzes 10,000 customer records
2. Trains 3 different AI models
3. Predicts churn probability for each customer
4. Creates business reports and recommendations

### Real-World Impact
- **849 high-risk customers** identified for immediate retention
- **86.5% accuracy** in predictions
- **Expected ROI:** 20-30% reduction in churn
- **Business value:** Saves millions in retention vs acquisition costs

---

## 🔄 Project Workflow

```
┌─────────────────────────────────────────────────────────────┐
│                    COMPLETE WORKFLOW                         │
└─────────────────────────────────────────────────────────────┘

Step 1: INPUT DATA
   📄 Churn_Modelling.csv (10,000 customers)
   └─> Contains: Demographics, Account Info, Transaction History
        
        ↓

Step 2: MODEL TRAINING (churn_prediction.py)
   🤖 Preprocessing & Training
   ├─> Load raw data
   ├─> Clean and prepare data
   ├─> Engineer features (balance_to_salary, age_group)
   ├─> Train 3 models:
   │   • Logistic Regression (0.03 sec)
   │   • Random Forest (2.73 sec)
   │   • XGBoost ⭐ (1.00 sec) - Best: 86.5% accuracy
   └─> Generate predictions
        
        ↓

Step 3: PREDICTIONS OUTPUT
   📊 CSV Files Generated:
   ├─> churn_predictions.csv (Main output - 10,000 rows)
   │   Contains: All customer data + predictions + risk segments
   ├─> model_metrics.csv (Model comparison)
   └─> feature_importance.csv (What drives churn)
        
        ↓

Step 4: BUSINESS ANALYSIS
   📈 Two Options:
   
   Option A: PDF Report (generate_report.py)
   └─> BUSINESS_CHURN_REPORT.pdf
       • 5 pages of business insights
       • Risk analysis & visualizations
       • Action plans & budget estimates
   
   Option B: Power BI Dashboard (Manual)
   └─> Import churn_predictions.csv
       • Interactive dashboards
       • Real-time filtering
       • Custom visualizations
```

---

## 🚀 Getting Started

### Prerequisites
- **Python 3.7+** installed on your system
- **Basic command line knowledge**
- **Power BI Desktop** (optional, for dashboards)

### Installation Steps

**Step 1: Install Python Packages**
```bash
pip install pandas scikit-learn xgboost numpy matplotlib
```

**Step 2: Verify Files**
Make sure you have these files in your project folder:
```
Churn_Prediction/
├── Churn_Modelling.csv              ✅ Your dataset
├── churn_prediction.py              ✅ Main model script
├── generate_report.py                ✅ PDF generator
└── outputs/                          📁 Results folder (auto-created)
```

**Step 3: You're Ready!**
That's it. No complex setup needed.

---

## 📁 Understanding the Files

### Input File
**`Churn_Modelling.csv`** - Your dataset
- 10,000 customer records
- 14 columns (features)
- Contains demographics, account info, and churn status

### Code Files
**`churn_prediction.py`** - The main model
- Loads dataset
- Preprocesses data (scaling, encoding)
- Trains 3 machine learning models
- Generates predictions
- **Run this FIRST**

**`generate_report.py`** - Business report generator
- Reads predictions from CSV
- Creates visualizations
- Generates PDF report
- **Run this SECOND (after model)**

### Output Files (Generated Automatically)
**`outputs/churn_predictions.csv`** ⭐ Most Important
- 10,000 rows with predictions
- Ready for Power BI
- Contains everything you need

**`outputs/model_metrics.csv`**
- Model performance comparison
- Shows which model performed best

**`outputs/feature_importance.csv`**
- What factors drive churn
- Used for business insights

**`outputs/BUSINESS_CHURN_REPORT.pdf`**
- 5-page business report
- Ready for stakeholders

---

## 🎮 How to Run the Project

### Complete Run (Fresh Start)

**Step 1: Train the Model**
```bash
python churn_prediction.py
```

**What happens:**
- Loads 10,000 customers from CSV
- Trains 3 models in ~4 seconds
- Selects best model (XGBoost)
- Saves predictions to `outputs/churn_predictions.csv`

**Expected output:**
```
[1/7] Loading dataset...
[2/7] Feature engineering...
[3/7] Splitting data...
[4/7] Setting up preprocessing...
[5/7] Training classification models...
      XGBoost: 86.5% accuracy (BEST)
[6/7] Computing feature importance...
[7/7] Generating predictions...
OUTPUT FILES SAVED ✅
```

**Time:** ~5-10 seconds total

---

**Step 2: Generate Business Report**
```bash
python generate_report.py
```

**What happens:**
- Reads `churn_predictions.csv`
- Calculates business metrics
- Creates visualizations
- Generates PDF report

**Expected output:**
```
[1/5] Loading prediction results...
[2/5] Calculating business metrics...
[3/5] Creating business report...
      Page 1: Executive summary...
      Page 2: Risk analysis...
      Page 3: Business insights...
      Page 4: Priority customers...
      Page 5: Action plan...
BUSINESS REPORT GENERATED SUCCESSFULLY! ✅
```

**Time:** ~5-10 seconds

---

### Quick Re-run (If Data Changed)

If you have new data, just repeat Step 1 & 2:
```bash
python churn_prediction.py
python generate_report.py
```

---

## 📊 Understanding the Results

### Main Output: churn_predictions.csv

**Structure:**
```csv
CustomerId,Age,Geography,Gender,Balance,churn_prediction,churn_probability,risk_segment
15640846,58,Germany,Female,106458.31,1,0.9994,High Risk
15570002,55,Germany,Female,118772.71,1,0.9994,High Risk
...
```

**Key Columns:**

| Column | Meaning | Use Case |
|--------|---------|----------|
| `CustomerId` | Customer ID | Identify specific customers |
| `churn_prediction` | 0 or 1 | 1 = Will churn, 0 = Will stay |
| `churn_probability` | 0.0 to 1.0 | How likely to churn (0-100%) |
| `risk_segment` | High/Medium/Low Risk | Priority for action |
| Original columns | Age, Balance, etc. | Context for decisions |

**Business Translation:**

- **High Risk (>70%):** 849 customers - IMMEDIATE ACTION NEEDED
- **Medium Risk (40-70%):** 883 customers - Proactive engagement
- **Low Risk (<40%):** 8,268 customers - Standard service

### Model Performance Summary

**3 Models Trained:**

| Model | Training Time | Accuracy | ROC-AUC | Selected? |
|-------|---------------|----------|---------|-----------|
| Logistic Regression | 0.03 sec | 73.5% | 0.7966 | No |
| Random Forest | 2.73 sec | 85.2% | 0.8473 | No |
| **XGBoost** ⭐ | **1.00 sec** | **86.5%** | **0.8616** | **YES** |

**Why XGBoost won:**
- ✅ Highest accuracy (86.5%)
- ✅ Best ROC-AUC score (0.8616)
- ✅ Fast training (1 second)
- ✅ Best at identifying high-risk customers

---

## 📈 Creating Power BI Dashboard

### Step 1: Import Data to Power BI

1. **Open Power BI Desktop**
2. Click **"Get Data"** → **"Text/CSV"**
3. Browse to `outputs/churn_predictions.csv`
4. Click **"Load"**

### Step 2: Create Visualizations

**Visualization 1: KPI Cards (Top of Dashboard)**

Create 4 separate card visuals:
- **Total Customers:** `Count(CustomerId)` → Shows: 10,000
- **Predicted Churners:** `SUM(churn_prediction)` → Shows: 1,373
- **High-Risk Count:** `COUNTROWS(FILTER(Table, [risk_segment] = "High Risk"))` → Shows: 849
- **Avg Churn Probability:** `AVERAGE(churn_probability) * 100` → Shows: 20.4%

**Visualization 2: Risk Segment Distribution**
- Visual: **Donut Chart**
- Legend: `risk_segment`
- Values: `Count of CustomerId`
- Colors: Red (High), Orange (Medium), Green (Low)

**Visualization 3: Churn by Geography**
- Visual: **Clustered Bar Chart**
- Axis: `Geography`
- Values: `Average of churn_probability`
- Format as percentage

**Visualization 4: Churn by Age Group**
- Visual: **Column Chart**
- Axis: `age_group`
- Values: `Average of churn_probability`
- Sort by churn rate

**Visualization 5: High-Risk Customer Table**
- Visual: **Table**
- Columns: `CustomerId`, `churn_probability`, `risk_segment`, `Age`, `Balance`, `Geography`
- Filter: `risk_segment = "High Risk"`
- Sort by: `churn_probability` descending

**Visualization 6: Balance vs Age Scatter**
- Visual: **Scatter Chart**
- X-axis: `Age`
- Y-axis: `Balance`
- Legend: `risk_segment`
- Size: `churn_probability`

### Step 3: Add Slicers (Filters)

Add slicers for interactive filtering:
- **Geography** (France, Germany, Spain)
- **Gender** (Male, Female)
- **Risk Segment** (High, Medium, Low)
- **Age Group** (All age ranges)

### Step 4: Dashboard Layout Example

```
┌────────────────────────────────────────────────────────────┐
│  CUSTOMER CHURN DASHBOARD                                  │
├──────────┬──────────┬──────────┬──────────────────────────┤
│ Total    │ Churners │ High Risk│ Avg Probability          │
│ 10,000   │ 1,373    │ 849      │ 20.4%                    │
├──────────┴──────────┴──────────┴──────────────────────────┤
│                                                             │
│  [Risk Distribution]        [Churn by Geography]           │
│   (Donut Chart)             (Bar Chart)                    │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  [Age vs Balance Scatter - Colored by Risk]                │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  [High-Risk Customer Table]                                │
│  CustomerID | Probability | Age | Balance | Geography      │
│  --------------------------------------------------------   │
│  15640846   | 99.9%      | 58  | 106458  | Germany        │
│  ...                                                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 🔧 Technical Details

### Data Preprocessing (Automatic)

**What happens internally:**

1. **Feature Engineering:**
   - `balance_to_salary` = Balance ÷ Estimated Salary
   - `age_group` = Age binned into categories

2. **Data Cleaning:**
   - Remove ID columns (RowNumber, CustomerId, Surname) from model
   - Handle missing values (this dataset has none)
   - Split: 80% training (8,000), 20% testing (2,000)

3. **Preprocessing Pipeline:**
   - **Numeric features:** StandardScaler (normalizes numbers)
   - **Categorical features:** OneHotEncoder (converts text to numbers)
   - Happens automatically during model training

### Machine Learning Models

**1. Logistic Regression**
- Type: Linear classification
- Speed: Very fast (0.03 sec)
- Use: Baseline model
- Result: 73.5% accuracy

**2. Random Forest**
- Type: Ensemble of decision trees
- Speed: Moderate (2.73 sec)
- Trees: 400 trees
- Result: 85.2% accuracy

**3. XGBoost (Winner)**
- Type: Gradient boosting
- Speed: Fast (1.00 sec)
- Rounds: 500
- Result: 86.5% accuracy ⭐
- Why best: Highest accuracy + fast training

### Evaluation Metrics Explained

**Accuracy (86.5%):** Out of 100 predictions, 86-87 are correct

**ROC-AUC (0.8616):** How well model separates churners from non-churners
- 0.5 = Random guessing
- 0.86 = Excellent discrimination
- 1.0 = Perfect

**Precision (76.25%):** When we predict churn, we're right 76% of the time
- Minimizes false alarms
- Important for retention budget

**Recall (48.89%):** We catch 49% of actual churners
- Some churners slip through
- Trade-off with precision

---

## 💼 Business Insights

### Key Findings

**1. Churn Rate**
- Overall: 20.4% of customers predicted to churn
- Industry average: 15-25%
- **1,373 customers at risk** of leaving

**2. Risk Segmentation**
- **High Risk (849 customers):** >70% probability
  - Action: Immediate retention campaigns
  - Budget: $200-500 per customer
  - Priority: Highest

- **Medium Risk (883 customers):** 40-70% probability
  - Action: Proactive engagement
  - Budget: $100-200 per customer
  - Priority: Medium

- **Low Risk (8,268 customers):** <40% probability
  - Action: Standard service
  - Budget: Minimal
  - Priority: Monitoring

**3. Geographic Patterns**
- Germany: Highest churn risk (~30%)
- Spain: Medium churn risk (~25%)
- France: Lowest churn risk (~20%)
- **Action:** Focus retention in Germany

**4. Demographic Insights**
- Older customers (46-65) show higher churn
- Gender impact varies by region
- Multi-product customers more loyal
- **Action:** Age-targeted retention programs

**5. Financial Indicators**
- High balance customers = Higher risk
- Balance-to-salary ratio matters
- Product usage predicts loyalty
- **Action:** Engage high-balance customers

### Business Recommendations

**Immediate (Week 1-2):**
- Contact all 849 high-risk customers
- Deploy retention specialists
- Offer premium incentives
- Budget: ~$170,000 (at $200/customer)

**Short-term (Month 1-3):**
- Launch geographic campaigns (focus Germany)
- Age-specific product offerings
- Product bundling incentives
- Customer satisfaction surveys

**Long-term (6-12 months):**
- Implement churn monitoring dashboard
- Train staff on early warning signs
- Quarterly model updates
- CRM integration

**Expected ROI:**
- 45% retention success rate
- ~780 customers saved
- Revenue protected: Substantial
- Acquisition savings: 5-7x retention cost

---

## 🐛 Troubleshooting

### Common Issues

**Issue 1: "ModuleNotFoundError: No module named 'pandas'"**

**Solution:**
```bash
pip install pandas scikit-learn xgboost numpy matplotlib
```

---

**Issue 2: "FileNotFoundError: Churn_Modelling.csv"**

**Solution:**
- Make sure CSV file is in the same folder as Python script
- Or update the file path in line 40 of `churn_prediction.py`

---

**Issue 3: Model takes too long to train**

**Solution:**
Reduce n_estimators in the code:
- Open `churn_prediction.py`
- Line 131: Change `n_estimators=500` to `n_estimators=100`
- Training will be 5x faster

---

**Issue 4: Output files not appearing**

**Solution:**
- Check if `outputs/` folder was created
- Look in project directory
- Verify script completed without errors

---

**Issue 5: Power BI can't read CSV**

**Solution:**
- Open CSV in Excel first to verify format
- In Power BI, ensure "Text/CSV" is selected (not Excel)
- Check file encoding (should be UTF-8)

---

**Issue 6: Need to use different dataset**

**Solution:**
1. Your dataset must have an `Exited` column (target variable)
2. Replace `Churn_Modelling.csv` with your file
3. Update `DATA_PATH` in line 40 if different name
4. Adjust feature engineering (lines 61-74) for your columns

---

## 📚 Additional Resources

### Understanding the PDF Report

**BUSINESS_CHURN_REPORT.pdf** contains:

- **Page 1:** Executive summary with key numbers
- **Page 2:** Risk analysis with charts and budget estimates
- **Page 3:** Customer insights by geography/age/gender
- **Page 4:** Top 25 high-risk customers priority list
- **Page 5:** Implementation action plan with timeline

**Use for:** Presentations, stakeholder meetings, documentation

### Project Statistics

- **Dataset:** 10,000 customers, 14 features
- **Training:** 8,000 samples (80%)
- **Testing:** 2,000 samples (20%)
- **Total runtime:** ~10-15 seconds (both scripts)
- **Models compared:** 3 algorithms
- **Best model:** XGBoost (86.5% accuracy)
- **Predictions generated:** 10,000 (all customers)

### Files Overview

**You need to run:**
1. `churn_prediction.py` (always run first)
2. `generate_report.py` (optional, for PDF)

**You get:**
- `churn_predictions.csv` (main output, use for everything)
- `BUSINESS_CHURN_REPORT.pdf` (business report)
- `model_metrics.csv` (model comparison)
- `feature_importance.csv` (churn drivers)

---

## 🎓 Summary

### What You've Built

A professional, production-ready machine learning system that:
- ✅ Predicts customer churn with 86.5% accuracy
- ✅ Identifies high-risk customers automatically
- ✅ Generates business-ready reports
- ✅ Provides actionable insights
- ✅ Works with Power BI for dashboards

### Next Steps

1. **Run the model:** `python churn_prediction.py`
2. **Generate report:** `python generate_report.py`
3. **Create dashboard:** Import CSV to Power BI
4. **Present findings:** Use PDF for stakeholders
5. **Take action:** Implement retention strategies

### When You Return After a Year

1. Open this guide (COMPLETE_GUIDE.md)
2. Review "Project Workflow" section
3. Check "How to Run" section
4. Run both scripts to regenerate everything
5. Your predictions and reports will be fresh and updated

---

**Last Updated:** January 31, 2026  
**Project Status:** ✅ Complete and Production-Ready  
**Maintenance:** Run quarterly with updated data

---

## 📧 Quick Reference Card

```
┌─────────────────────────────────────────────────────────┐
│              QUICK REFERENCE CARD                        │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  RUN MODEL:                                             │
│  python churn_prediction.py                             │
│                                                          │
│  GENERATE REPORT:                                       │
│  python generate_report.py                              │
│                                                          │
│  MAIN OUTPUT:                                           │
│  outputs/churn_predictions.csv                          │
│                                                          │
│  POWER BI:                                              │
│  Import churn_predictions.csv                           │
│                                                          │
│  HIGH-RISK CUSTOMERS:                                   │
│  849 customers need immediate action                    │
│                                                          │
│  MODEL ACCURACY:                                        │
│  86.5% (XGBoost selected automatically)                 │
│                                                          │
│  TRAINING TIME:                                         │
│  ~4 seconds total                                       │
│                                                          │
└─────────────────────────────────────────────────────────┘
```

**That's it! You're ready to predict churn and save customers!** 🚀
