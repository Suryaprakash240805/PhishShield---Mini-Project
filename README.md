# PhishShield

**An Intelligent Machine Learning-Based Phishing Website Detection and Risk Assessment System** (B.Tech CSE — AI & ML Mini-Project).

PhishShield analyzes URL text **strictly offline** using lexical features, a tuned XGBoost classifier, 0–100 risk scoring, and SHAP (`TreeExplainer`) explainability inside a custom WebGL-enhanced Streamlit web application.

> **Important Safety Notice:** PhishShield is a detection aid based solely on lexical URL patterns. A `"Legitimate"` prediction or Low risk score is **never** a guarantee that a website is safe.

---

## Key Features

- **Offline Lexical Feature Extraction (`src/feature_extraction.py`):** Single source of truth used identically across training, evaluation, unit tests, and live Streamlit predictions—zero network calls, zero DNS/WHOIS queries, and zero URL fetching.
- **16 Extended Lexical Features:** Combines the 9 baseline dataset features (`length_url`, `length_hostname`, `ip`, `nb_dots`, `nb_hyphens`, `nb_at`, `nb_qm`, `nb_and`, `nb_or`) with 7 offline lexical features (`has_https`, `nb_subdomains` via offline `tldextract`, `suspicious_keyword_count`, `is_shortener`, `digit_count`, `has_double_slash_in_path`, `path_length`).
- **Tuned XGBoost Classifier (`extended_16`, threshold `0.40`):** Selected empirically from 5-fold stratified cross-validation (`tuned_val_auc = 0.9231`, lowest overfitting gap among top tree models) and held-out test comparison across Logistic Regression, Decision Tree, Random Forest, and XGBoost on both 9-feature and 16-feature suites.
- **Explainable AI (`src/explainability.py`):** Uses `shap.TreeExplainer` for global importance plots and per-URL plain-English risk attribution.
- **Interactive Streamlit Web App (`app/streamlit_app.py`):** Includes a WebGL opening splash (`WarpText` -> `ShinyText` + `SpecularButton`), `FlowingMenu` module selector, **Dashboard**, **URL Scanner** (with `Text Morph` input), **Model Performance** (with 3D `DepthCarousel` charts), **Model Explainability**, and **Scan History** (`GlassSurface` + `SwipeRow` tables) over a `Velaris` WebGL shader backdrop.

---

## Held-Out Test Results (`2,286` Unseen URLs)

### Selected Final Model: XGBoost (`extended_16`, `n_estimators=150`, `max_depth=6`, `learning_rate=0.1`, `subsample=0.9`, `colsample_bytree=0.9`)

| Operating Threshold | Accuracy | Precision | Phishing Recall | F1-Score | ROC-AUC | TN | FP | FN | TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0.40` (Selected)** | **0.8443** | **0.8443** | **0.8443** | **0.8443** | **0.9257** | 965 | 178 | 178 | 965 |
| `0.50` (Default) | 0.8491 | 0.8786 | 0.8101 | 0.8430 | 0.9257 | 1015 | 128 | 217 | 926 |

Operating at threshold `0.40` raises phishing recall from `0.8101` to `0.8443` and reduces false negatives (missed phishing URLs) from `217` to `178`, while keeping balanced precision (`0.8443`).

---

## Project Structure

```text
PhishShield/
|-- .streamlit/config.toml           # Dark theme configuration
|-- app/
|   |-- components/                  # Custom Streamlit WebGL/UI components
|   |-- streamlit_app.py             # Multi-page Streamlit web application
|-- dataset/
|   |-- dataset_phishing.csv         # Raw dataset (11,430 rows, 89 columns)
|   |-- cleaned.csv                  # Cleaned & deduplicated (11,429 rows)
|   |-- train.csv / test.csv         # Stratified 80/20 split (9,143 / 2,286)
|-- models/
|   |-- phishshield_model.joblib     # Serialized full scikit-learn Pipeline
|   |-- feature_order.json           # Saved feature list, threshold, label map
|   |-- metrics.json                 # Real CV & held-out test metrics
|-- reports/figures/                 # EDA, evaluation, and SHAP figures
|-- src/
|   |-- config.py                    # Central paths, columns, random seed (42)
|   |-- eda.py                       # Phase 2 verification & EDA plots
|   |-- preprocessing.py             # Cleaning, label encoding, stratified split
|   |-- feature_extraction.py        # Single source of truth for URL features
|   |-- train_model.py               # 5-fold CV + GridSearchCV across 4 models
|   |-- evaluate_model.py            # Held-out test evaluation & threshold sweep
|   |-- serialize_model.py           # Joblib + JSON export & reload check
|   |-- predict.py                   # Offline validation, probability & risk score
|   |-- explainability.py            # SHAP TreeExplainer & plain-English reasons
|-- tests/
|   |-- test_feature_extraction.py   # Unit tests + CSV parity verification
|-- requirements.txt
|-- README.md
```

---

## Setup & Run Instructions

1. **Create and activate a virtual environment (Windows PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Launch the Streamlit web app directly (using the pre-trained model in `models/`):**
   ```powershell
   streamlit run app/streamlit_app.py
   ```

3. **Optional — Re-run the full ML pipeline & unit tests from scratch:**
   ```powershell
   python src/eda.py
   python src/preprocessing.py
   python -m unittest tests/test_feature_extraction.py -v
   python src/train_model.py
   python src/evaluate_model.py
   python src/serialize_model.py
   python src/predict.py
   python src/explainability.py
   ```

---

## Limitations & What This Model Cannot See

- **URL-text-only analysis:** Inspects only lexical patterns in the URL string; it does not fetch HTML, check JavaScript behavior, inspect SSL certificates, or query live WHOIS/DNS records.
- **Compromised legitimate domains & modern HTTPS phishing:** Phishing hosted on hijacked reputable domains or free HTTPS/cloud subdomains can appear lexically normal.
- **Dataset bias & age:** Trained on a 50/50 balanced historical dataset (`5,715` legitimate vs `5,714` phishing after deduplication); real-world traffic has far fewer phishing URLs and evolving attack patterns.
- **False positives & false negatives:** At threshold `0.40` on the held-out test set, `259` legitimate URLs were flagged (false positives) and `130` phishing URLs were missed (false negatives).
