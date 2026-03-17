# 🏢 Predictive HR Analytics: Employee Flight Risk Engine

### **Executive Summary**
Employee attrition costs organizations an estimated **1.5x - 2x the annual salary** of the departing employee. This project transitions HR from a reactive "Exit Interview" model to a proactive "Retention Intervention" strategy. By leveraging **XGBoost** and **SHAP explainability**, this engine identifies high-risk employees with a **70% recall rate**, utilizing a mathematically tuned decision threshold tailored for real-world HR intervention costs.

---

### **The "Threshold Trap" & Business Logic**
Standard Machine Learning models often fail in HR datasets because they default to a blind 50% probability threshold, completely ignoring the severe class imbalance (84% Stay / 16% Quit). In this project, we proved that:
* **The Cost of a False Negative (Missing a Quitter):** ~$15,000+ (Recruitment & Onboarding costs).
* **The Cost of a False Positive (Checking in on a Happy Employee):** ~$10 (A cup of coffee).

By aggressively weighting the minority class (`scale_pos_weight`) and manually shifting our decision threshold down to **25%**, we maximized the business ROI—catching significantly more hidden flight risks while maintaining a highly manageable intervention workload for HR Leadership.

---

### **Top Predictive Drivers (SHAP Analysis)**
Using **SHapley Additive exPlanations**, we cracked open the "Black Box" of the XGBoost model to extract the true, numerical drivers of attrition:

| Rank | Feature | Impact Score | Business Interpretation |
| :--- | :--- | :--- | :--- |
| 1 | **OverTime** | 0.59 | **Burnout.** The single largest predictor of flight risk. |
| 2 | **StockOptionLevel** | 0.37 | **The Golden Handcuffs.** Lack of equity severely drives early exits. |
| 3 | **JobRole** | 0.34 | **Market Friction.** Certain departments are highly prone to headhunting. |
| 4 | **Age** | 0.32 | **Life Stage.** Younger talent exhibits significantly higher market mobility. |
| 5 | **MonthlyIncome** | 0.30 | **Compensation.** Important, but numerically ranks lower than OverTime. |

---

### **Technical Stack & Methodology**
* **Predictive Engine:** XGBoost Classifier
* **Explainability:** SHAP (Global Feature Importance & Local Swarm Plots)
* **Feature Engineering:** Log-Normal transformations (`np.log1p`) to normalize right-skewed salary distributions.
* **Validation:** Stratified Train-Test splitting to rigorously maintain the 84/16 class ratio in unseen data.

---

### **Roadmap: Phase 2 (BI Dashboarding)**
The outputs of this predictive engine (Probabilities and SHAP values) are currently being prepped for integration into **Tableau/Looker**. The upcoming HR Dashboard will allow stakeholders to:
1. Filter "At-Risk" employees by Department and Job Role.
2. View individual "Risk Factors" (Exactly *why* the model flagged a specific employee).
3. Simulate strategic "What-If" retention scenarios.

---

### **How to Run the Pipeline**
1. Clone the repository.
2. Ensure dependencies are installed: `pip install pandas numpy matplotlib seaborn xgboost shap scikit-learn`
3. Open `turnover_prediction.ipynb` in VS Code or Jupyter Notebook to view the full EDA, model training, and SHAP extraction process.