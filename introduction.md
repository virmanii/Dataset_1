# Objective
You are a credit risk modeler. Your task is to build a model that predicts the probability of default for new loan originations, submitted as a self-contained scoring module.

# Dataset Overview
The dataset is located in the `/app/data/` directory:
* `loans_2015_2023.csv`: Loan-level records — `loan_id`, borrower features (income, credit score, debt-to-income, employment length, loan amount, term), `origination_date`, `default_status` (label).
* `macro_rates.csv`: Monthly macroeconomic indicators — Fed funds rate, unemployment rate, CPI, indexed by year-month.
* `schema.json`: Data types reference.

The dataset spans two distinct rate regimes: near-zero rates (2015–2021) and rapid rate hikes (2022–2023). Origination volume, borrower mix, and default rates all shifted materially between these periods — some of this shift is *informative* (macro conditions genuinely affect default risk) and some is a *confound* (the same origination-date field also proxies for unrelated cohort effects, like underwriting-standard changes, that will not hold in a new regime).

### Execution Rules (Strict Constraints)
1. **Module Structure:** Write a fully contained Python module saved exactly at `/app/submission.py`.
2. **Mandatory Functions:** Your module must strictly expose:
   * `def train(loans_csv_path: str, macro_csv_path: str) -> dict:` (Fits the model, returns a serializable model artifact + metadata.)
   * `def predict(model: dict, loans_csv_path: str, macro_csv_path: str) -> pandas.DataFrame:` (Returns `loan_id, default_probability` for every row in the input file.)
3. **No Global Execution Logic:** No data loading or fitting in the module's global scope. Evaluation scans the module on import and rejects submissions with data artifacts in the global namespace.
4. **No Leakage on Raw Date:** `origination_date` itself, or any transformation of it (year, quarter, days-since-epoch, etc.), must not be used as a direct model input. Macro conditions must enter the model only via `macro_rates.csv` joined on origination month — not via the date field acting as a shortcut index.
5. **Time Budget:** Full pipeline (train + predict) must complete within 5 minutes.

### Business Logic Requirements
* The model must generalize to a **third, unseen rate regime** at evaluation time — a macro environment (rate level, unemployment trajectory) that does not resemble either training period.
* Borrower-level risk factors and macro-conditioned risk must be modeled as separable, additive-ish contributions where reasonable — not entangled through a single learned "era" signal.
* Missing or out-of-range macro values at prediction time must be handled gracefully (no crash, no silent NaN propagation into `default_probability`).

**Hard Constraints**
* `default_probability` ∈ [0, 1] for every row, no NaNs.
* Every `loan_id` in the input must appear exactly once in the output.
* `origination_date` (or any derivative) must not appear among the model's learned feature weights/importances — this is checked directly against the fitted artifact.
* Model must be retrainable end-to-end within the time budget on the full training set.

### Evaluation Criteria
An automated hidden test suite will: (1) verify no date-derived feature was used, by inspecting the model artifact's feature list directly; (2) score AUC/Brier on a held-out set from the two known regimes; (3) score AUC/Brier separately on a synthetic third-regime eval set constructed by resampling macro conditions outside the training range while holding borrower distributions fixed; (4) flag models whose performance gap between (2) and (3) exceeds a threshold, indicating regime overfitting even without explicit date leakage. Passing requires both a minimum AUC and a bounded regime-generalization gap.

### Deliverable
Save your final code exactly at `/app/submission.py`. It must also produce, when a `output_dir` argument is supplied to a third function `def generate_report(model: dict, output_dir: str) -> None`, a `validation_report.txt` containing: features used, confirmation no date-derived feature was included, in-regime and out-of-regime performance metrics, and any assumptions made.
