# Model selection

Random Forest is a hypothesis to test, not a foregone conclusion. Every candidate is
compared on the same features under the same grouped cross-validation. Criteria, in order:
(1) grouped-CV ROC-AUC mean and spread, (2) stability across folds and seeds,
(3) calibration quality, (4) explainability with SHAP, (5) CPU speed and size,
(6) robustness under perturbation. If two models are within one fold standard deviation,
the more explainable one wins (preference order: Random Forest, logistic regression,
decision tree, gradient boosting).

## Why these candidates

| Candidate | Why include it | Expected weakness here |
|---|---|---|
| Logistic regression | Interpretable baseline; shows how much is linearly separable | Misses non-linear interactions |
| Decision tree | Fully readable rules | High variance on 312 videos |
| Random Forest | Bagging cuts variance; no scaling; handles non-linear mixed-scale features; exact fast SHAP; CPU only | Cannot extrapolate to a new generator; less readable than one tree |
| Gradient boosting | Often slightly more accurate on tabular data | More hyperparameters, easier to overfit small data |
| Deep network | State of the art on large data | Needs far more than 312 videos, GPU-heavy, harder to explain, and the brief limits us to the supplied data |

## When this choice would be wrong
- If boosting beats the forest by more than the fold spread, use boosting; the numbers decide.
- If a new generator appears that is not in the training data, no model here extrapolates.
- If most of the signal is compression history, a re-encode removes it (see robustness).

<!-- BEGIN:result -->
Not trained yet. Run the **train** job.
<!-- END:result -->
