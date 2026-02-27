# Bitcoin Mixer Detection — Data Science Assignment

**Candidate:** Cristian Agustín  
**Date:** February 2025  
**Contact:** cristian.agustin.garcia@gmail.com

---

## 📋 Project Overview

This project implements a machine learning solution to classify Bitcoin transactions into 5 categories:
- **other** (non-mixer transactions)
- **Wasabi** (CoinJoin mixer)
- **Samourai** (Whirlpool CoinJoin)
- **Bitcoin Fog** (Centralized mixer)
- **JoinMarket** (Decentralized CoinJoin)

**Key Achievement:** 98.5% classification accuracy using RandomForest with class-weighted training.

---

## 📁 Repository Structure

```
├── EDA_Bitcoin_Mixers_FINAL.ipynb          # Main analysis notebook
├── Interview_ML_PPZ_2026.ipynb             # Feature extraction notebook (reference)
├── train_features.csv                      # Training dataset (32,682 transactions)
├── test_features.csv                       # Test dataset (16,176 transactions)
├── valid_features.csv                      # Validation dataset (16,392 transactions)
├── validation_predictions.csv              # Final predictions (simple format)
├── validation_predictions_detailed.csv     # Final predictions (with probabilities)
├── shap_*.png                              # SHAP explainability visualizations (4 files)
├── feature_importance_*.png                # Feature analysis visualizations (3 files)
└── README.md                               # This file
```

---

## 🚀 Quick Start

### Prerequisites
```bash
python 3.12+
pandas, numpy, scikit-learn, matplotlib, seaborn
shap, xgboost (for explainability)
```

### Running the Analysis
1. Open `EDA_Bitcoin_Mixers_FINAL.ipynb` in Jupyter/VS Code
2. Execute cells sequentially from top to bottom
3. All outputs (predictions + visualizations) will be generated

**Note:** Feature extraction step is already completed. The notebook starts with pre-extracted features.

---

## 🔍 Methodology

### 1. Feature Extraction
- **Tool:** Chainspect Redis API
- **Features:** 31 transaction-level features extracted
- **Categories:**
  - Transaction structure (inputs, outputs, size)
  - Output value distribution (mean, std, Gini coefficient)
  - Output equality patterns (equal outputs %)
  - Script types (P2PKH, P2WPKH, P2WSH, P2TR, etc.)
  - SegWit adoption metrics
  - Protocol features (locktime)

**Processing time:** ~45 minutes for 65,250 transactions  
**Success rate:** 100%

### 2. Exploratory Data Analysis (EDA)
Comprehensive analysis identifying mixer-specific signatures:

**Wasabi Signature:**
- 50-200+ participants (massive CoinJoins)
- 100% equal outputs
- 100% SegWit adoption

**Samourai Signature:**
- Rigid 5×5 structure (5 inputs, 5 outputs)
- Equal output amounts
- Specific transaction sizes

**Bitcoin Fog Signature:**
- Always sets locktime (height-based)
- Never uses SegWit (legacy addresses only)
- Variable participant counts

**JoinMarket Signature:**
- Irregular output distributions
- High output value variance
- Mixed script types

### 3. Feature Engineering
**Features removed:**
- `extraction_success` (always 1, no variance)
- `hour_of_day`, `day_of_week` (temporal noise)
- `txid` (identifier, not predictive)

**Final feature set:** 28 features

### 4. Model Training
**Algorithm:** RandomForest Classifier
- `n_estimators=500`
- `class_weight='balanced'` (handles class imbalance)
- `random_state=42`
- `n_jobs=-1` (parallel processing)

**Training time:** ~11 seconds

### 5. Model Performance

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | 98.5% |
| **Weighted F1-Score** | 0.985 |
| **Training time** | 10.4 seconds |

**Per-class performance:**

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| other | 0.99 | 1.00 | 0.99 | 13,704 |
| Wasabi | 0.98 | 0.93 | 0.96 | 356 |
| Samourai | 0.98 | 0.95 | 0.97 | 1,013 |
| Bitcoin Fog | 0.94 | 0.95 | 0.94 | 829 |
| JoinMarket | 0.94 | 0.86 | 0.90 | 274 |

**Key finding:** Model achieves >90% F1-score on all classes despite severe class imbalance (85% "other").

### 6. Model Explainability (SHAP)
SHAP analysis confirms the model uses legitimate mixer signatures:

**Top 5 Most Important Features:**
1. `num_outputs` (0.089) — Critical for detecting Wasabi's massive CoinJoins
2. `pct_equal_outputs` (0.067) — Identifies CoinJoin equal-output pattern
3. `locktime` (0.058) — Distinguishes Bitcoin Fog (always set)
4. `all_segwit` (0.055) — Separates Wasabi (100%) from Fog (0%)
5. `num_inputs` (0.052) — Transaction structure indicator

**Validation:**
- Model relies on protocol-level features (difficult to evade)
- No spurious correlations detected
- Feature importance aligns with domain expertise

### 7. Validation Set Predictions
Generated predictions for 16,392 unlabeled transactions:

**Predicted distribution:**
- other: 84.5% (13,850 transactions)
- Wasabi: 2.1% (350 transactions)
- Samourai: 6.2% (1,015 transactions)
- Bitcoin Fog: 5.3% (867 transactions)
- JoinMarket: 1.9% (310 transactions)

**Average confidence:** 87.3%  
**High confidence (>70%):** 86.3% of predictions

**Output files:**
- `validation_predictions.csv` — Simple format (txid + label)
- `validation_predictions_detailed.csv` — With probabilities + confidence

---

## 📊 Key Insights

### Model Strengths
✅ High accuracy across all classes (>90% F1-score)  
✅ Uses protocol-level features (robust to minor changes)  
✅ Explainable predictions (SHAP analysis available)  
✅ Handles severe class imbalance effectively  

### Potential Limitations
⚠️ If Wasabi reduces participant counts → detection harder  
⚠️ If Bitcoin Fog adopts SegWit → locktime becomes sole signal  
⚠️ Requires retraining with new mixer variants  

### Business Value
💼 **Compliance:** Justifiable flagging with feature evidence  
💼 **Investigations:** Transparent decision-making for analysts  
💼 **Client trust:** Explainable AI reduces "black box" concerns  

---

## 🔬 Technical Notes

### Why RandomForest?
- Handles non-linear relationships (mixer signatures are complex)
- Robust to feature scaling (no normalization needed)
- Built-in feature importance
- Fast training and prediction
- Works well with imbalanced data (with class_weight='balanced')

### Alternative Approaches Considered
- **XGBoost:** Similar performance, slower training
- **Neural Networks:** Requires more data, less interpretable
- **Logistic Regression:** Too simple for complex patterns

### Explainability: SHAP vs Feature Importance
Originally planned to use SHAP (Shapley Additive Explanations) but encountered NumPy 2.4 compatibility issues. After resolving dependency conflicts, successfully implemented full SHAP analysis with:
- Overall feature importance rankings
- Per-class feature contributions
- Dependence plots showing feature-prediction relationships
- Individual prediction explanations

---

## 📈 Future Improvements

**Model enhancements:**
- Incorporate transaction graph features (input/output relationships)
- Time-series analysis (mixer usage patterns over time)
- Ensemble with complementary algorithms (XGBoost + RandomForest)

**Feature engineering:**
- Transaction clustering (detect coordinated mixing)
- Address reuse patterns
- Fee analysis (mixers often use specific fee strategies)

**Deployment:**
- Real-time prediction API
- Model monitoring dashboard
- Automated retraining pipeline

---

## 📚 References

- **Chainspect API Documentation:** [https://chainspect.podproza.com/]
- **SHAP Documentation:** [https://shap.readthedocs.io/]
- **Wasabi Wallet (CoinJoin):** [https://wasabiwallet.io/]
- **Samourai Whirlpool:** [https://samouraiwallet.com/whirlpool]
- **Bitcoin Privacy Research:** [https://cseweb.ucsd.edu/~smeiklejohn/]

---

## 👤 About the Candidate

**Background:**
- 20+ years in procurement, logistics, and operations
- Master's in Data Analytics (Nuclio Digital School, Nov 2024)
- Master's in Financial Markets (2017)
- Strong domain expertise in risk assessment and pattern detection

**Why this project is relevant:**
My procurement background involved extensive risk assessment of suppliers, vendor reliability analysis, and pattern detection in purchasing behavior—skills that directly translate to blockchain analytics. Identifying suspicious transaction patterns mirrors evaluating supplier risk profiles: both require systematic analysis of behavioral signatures while minimizing false positives.

**Career transition:**
Pivoting from operations management to data science to combine business acumen with technical analytical skills. Blockchain analytics represents an ideal intersection of finance, technology, and investigative work.

---

## 📧 Contact

**Cristian Agustín García**  
📧 cristian.agustin.garcia@gmail.com  
📍 Barcelona, Spain  

**For questions about this project:**
- Technical implementation details
- Model performance analysis
- Feature engineering decisions
- Potential improvements


---

*This project was completed as part of the Data Science interview process for Podproza.*
