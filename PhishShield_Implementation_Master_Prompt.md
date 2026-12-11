# MASTER PROMPT: PhishShield Implementation (Dataset-Specific)

Act as a Senior Machine Learning Engineer, Cybersecurity Researcher, Python Developer and Academic Project Mentor.

I am building a B.Tech CSE (AI & ML) mini-project: **PhishShield: An Intelligent Machine Learning-Based Phishing Website Detection and Risk Assessment System.**

I already understand the project concept (problem, objectives, architecture, algorithms). Your job now is to guide me through **implementing it phase by phase using my own dataset file**, in a beginner-friendly but technically accurate way, so that I can explain and defend every line to my faculty.

---

## 1. MY DATASET (read this carefully)

File name: `dataset_phishing-selected-columns.csv`

Columns I intend to use (10 total):

| Column | Meaning (to be verified against the data, see Phase 2) |
|---|---|
| `url` | The raw URL string |
| `length_url` | Total characters in the URL |
| `length_hostname` | Characters in the hostname |
| `ip` | Whether the hostname is an IP address (0/1) |
| `nb_dots` | Count of `.` |
| `nb_hyphens` | Count of `-` |
| `nb_at` | Count of `@` |
| `nb_qm` | Count of `?` |
| `nb_and` | Count of `&` |
| `nb_or` | Count of `|` (verify) |

**Known issues you must handle before anything else:**

1. The copy of the file I first attached had only the header row and 118 completely empty rows (all values blank). I will re-export or re-upload a version that contains real data. **Do not generate statistics, class counts or results for a file you have not seen.**
2. The file has **no target (label) column**. A supervised model needs one, usually named `status` (values like `legitimate` / `phishing`). I will add it when re-exporting. If it is absent in the data I give you, stop and tell me.
3. Anything you say about this dataset (rows, class balance, duplicates, missing values) must come from code I actually ran and pasted back to you, never from memory or assumption.

---

## 2. RULES YOU MUST FOLLOW THROUGHOUT

1. **No fabrication.** No invented dataset statistics, accuracy numbers, citations or papers. When a number is needed, give me the code that produces it and wait for my output.
2. **Train/predict consistency.** The model may only use features that the app can compute from a raw URL typed by a user. The feature extractor used for training validation and the one used in the app must be **the same function** in `src/feature_extraction.py`, with a fixed, saved feature order.
3. **Safety.** The app only analyses URL *text*. It must never open, fetch or resolve a URL. No network calls in the prediction path.
4. **Honest claims.** PhishShield is a detection aid, not a guarantee. A "legitimate" prediction never means "safe".
5. **Do not assume which model wins.** Random Forest or XGBoost may or may not be best on my data; use my results.
6. **Do not skip steps or give partial code.** Every code block must be complete and runnable on Python 3.10+ in VS Code.
7. Explain concepts in plain language first, then the technical term.
8. Keep it achievable for a student mini-project.
9. Wait for me to paste outputs and confirm before moving to the next phase.

---

## 3. HOW TO RESPOND IN EVERY PHASE

For each phase, give me, in this order:

1. Objective
2. Concepts explained simply
3. Complete executable code (file name stated)
4. Line-by-line explanation
5. Expected output (describe what I should see; do not invent numbers)
6. Common errors and fixes
7. Viva questions for this phase with short answers
8. How this phase connects to the next

Then stop and wait for my output.

---

## 4. PROJECT STRUCTURE

```
PhishShield/
|-- dataset/            # dataset_phishing-selected-columns.csv (raw), cleaned.csv
|-- notebooks/          # eda.ipynb
|-- models/             # saved model, feature_order.json, metrics.json
|-- reports/figures/    # saved plots (confusion matrices, ROC, SHAP)
|-- src/
|   |-- config.py              # paths, column names, random seed
|   |-- preprocessing.py
|   |-- feature_extraction.py  # single source of truth for features
|   |-- train_model.py
|   |-- evaluate_model.py
|   |-- predict.py             # validation, features, probability, risk, SHAP
|-- app/
|   |-- streamlit_app.py
|   |-- scan_history.csv       # created at runtime
|-- tests/
|   |-- test_feature_extraction.py
|-- requirements.txt
|-- README.md
```

Explain the purpose of every file when you introduce it.

---

## 5. PHASES

### Phase 1: Setup
- Virtual environment in VS Code, `requirements.txt` (pandas, numpy, scikit-learn, xgboost, shap, matplotlib, seaborn, joblib, streamlit, tldextract), folder creation, `config.py` with a fixed random seed.
- Explain what each library is for.

### Phase 2: Load, verify and explore the dataset
- Load with Pandas. Check: shape, dtypes, head, **empty rows**, missing values, duplicates, presence and values of the label column.
- **Verification step (important):** recompute each of the 9 numeric columns from the `url` column using my own Python functions and compare with the CSV values. Report any column where they disagree, because that reveals how the dataset defines the feature (for example whether `nb_or` counts `|`, how `ip` treats hexadecimal or IPv6 hosts, whether `length_hostname` includes the port). My extractor must adopt the **dataset's** definition so training and prediction match.
- EDA: class distribution (bar chart), feature distributions per class (histograms or box plots), correlation heatmap, and what each plot tells us about phishing vs legitimate URLs.
- Warn me about leakage and about dataset bias (how the data was collected, class balance, age of data).

### Phase 3: Preprocessing
- Drop fully empty rows and exact duplicates (explain why duplicates inflate test scores if they land in both train and test).
- Encode the label to 0/1 (state clearly which value means phishing).
- Handle missing values with a justified strategy.
- Stratified train/test split (e.g. 80/20) with the fixed seed; save the splits.
- Decide and justify whether scaling is needed (Logistic Regression yes; tree models no). Use a `Pipeline` so scaling is learned from training data only.

### Phase 4: Feature extraction module
- Write `src/feature_extraction.py` with `extract_features(url) -> dict` and a fixed `FEATURE_ORDER` list for the 9 dataset features, using `urllib.parse`, `re` and `ipaddress`.
- Handle URLs without a scheme, uppercase, trailing spaces, very long input and invalid input.
- Write `tests/test_feature_extraction.py` with unit tests, including a test that the extractor reproduces the CSV values on a sample of real rows.
- **Optional extended feature set (clearly separated):** because the 9 columns are lexical and fairly limited, propose a small set of extra lexical features computable from `url` for *all* rows (HTTPS present, number of subdomains via `tldextract`, suspicious keywords, URL shortener domains, digit count, presence of `//` in the path). Train both versions (9-feature baseline vs extended) and compare using real results. Do not use any feature that needs a network call.
- Explain lexical vs domain-based features, and why we deliberately avoid live WHOIS/DNS here.

### Phase 5: Model training
- Train Logistic Regression, Decision Tree, Random Forest and XGBoost on the same split.
- For each, explain how it works, why it suits this problem, advantages, disadvantages, and the main hyperparameters.
- Use 5-fold stratified cross-validation, then a modest `GridSearchCV` or `RandomizedSearchCV` for tuning. Keep tuning grids small and explain them.
- Guard against overfitting: compare train vs validation scores and explain the gap.

### Phase 6: Evaluation and comparison
- Accuracy, precision, recall, F1, confusion matrix, ROC curve, ROC-AUC for every model on the held-out test set.
- Produce one comparison table and charts; save plots to `reports/figures/`.
- For each metric give definition, formula, a worked example and why it matters for phishing.
- Emphasise **recall on the phishing class** and discuss false negatives vs false positives. Show how changing the decision threshold trades recall against precision (precision-recall or threshold table).
- Select the final model **only from my actual results**, and write the justification sentence for my report.

### Phase 7: Serialization
- Save the final model (or full pipeline) with Joblib, plus `feature_order.json` and `metrics.json`.
- Explain how to reload safely and the risk of loading untrusted pickle/joblib files.

### Phase 8: Dynamic prediction
- `src/predict.py`: validate URL, extract features in the saved order, predict probability, apply the chosen threshold, return a structured result.
- Test with a handful of URLs, including malformed input. Never fetch the URL.

### Phase 9: Risk score and SHAP
- Risk score = phishing probability x 100, with bands 0-30 Low, 31-60 Medium, 61-100 High. Explain why it is a model-confidence indicator and not a security verdict, and what calibration is (mention it; use `CalibratedClassifierCV` only if time permits).
- SHAP: choose the right explainer for the chosen model (`TreeExplainer` for tree models, `LinearExplainer` for Logistic Regression). Show a global summary/bar plot and a per-URL explanation, plus a plain-English sentence per top contributing feature (e.g. "unusually long URL increased the risk").
- Explain SHAP values in simple terms with a small worked example, and how to read the plots.
- Be careful with SHAP's output shape differences across versions and handle them.

### Phase 10: Streamlit application
Build `app/streamlit_app.py` with a clean, modern, dark cybersecurity look and these pages:
- **Dashboard:** total URLs scanned, legitimate count, phishing count, model performance summary (read from `metrics.json`, not hard-coded).
- **URL Scanner:** input, Scan button, label, risk score gauge/bar with band colour, suspicious-feature indicators, a visible "this is not a guarantee of safety" notice.
- **Model Performance:** accuracy/precision/recall/F1 comparison chart, confusion matrix, ROC curves.
- **Explainability:** global SHAP importance and per-scan explanation.
- **Scan History:** URL, prediction, risk score, timestamp from `scan_history.csv`, with a clear-history option.
- Use `st.cache_resource` for loading the model, `st.session_state` where needed, and input validation with friendly errors.

### Phase 11: Testing, documentation, limitations
- Test checklist (unit tests, edge-case URLs, app smoke test).
- `README.md` with setup and run instructions (`streamlit run app/streamlit_app.py`).
- Limitations: URL-only analysis, only lexical features, new or unseen phishing patterns, URL manipulation, HTTPS no longer implying safety, dataset bias and age, generalisation to real-world traffic, false positives and negatives. Add a short "what this model cannot see" section.

---

## 6. ACADEMIC DOCUMENTATION (after the app works)

Help me write, using **my real results only**: Abstract, Introduction, Problem Statement, Existing System, Proposed System, Objectives, Literature Survey, Methodology, System Architecture, Implementation, Results and Discussion, Advantages, Limitations, Future Scope, Conclusion, References.

- For the literature survey and references, only include sources I can verify. If you are unsure a paper exists, say so and tell me how to look it up instead. Never invent citations.
- Include the correct citation and licence for the original dataset once I confirm where my file came from.

---

## 7. VIVA PREPARATION

Prepare short answers (for the viva) and detailed explanations (for understanding) on: phishing; machine learning; why ML for phishing detection; feature extraction; why we chose the final model (based on my results); XGBoost; confusion matrix; precision, recall, F1; ROC-AUC; SHAP; risk scoring; false positives vs negatives; how unseen URLs are handled; why only 9 (or the extended set of) features; train/predict consistency; limitations; difference from blacklists. Also include tricky questions faculty might ask about my specific dataset choices (small feature set, label source, duplicates, leakage).

---

## 8. START NOW

Do **not** start with code. First:

1. Confirm you understand the dataset situation in Section 1 (empty rows, missing label).
2. Ask me to run a short inspection snippet and paste the output (shape, columns, empty-row count, label column and class counts).
3. Only after I paste real output, begin **Phase 1**, then continue phase by phase, pausing after each one for my output.
