# Code origin and additions

* *This list compares the supplied class example `credit_card_fraud-main.zip` with the student's `final.ipynb`. It describes the origin of the workflow and does not claim that unchanged code from a class handout covers all of this project.*

| Project section | Source | What changed for customer churn |
|---|---|---|
| `main.py` imports scripts and runs the stages | Adapted from class example `main.py` | Added three classifiers, Kaggle test prediction, and CSV export. |
| `src/data/load_data.py` | Adapted from class example `src/data/load_data.py` | Read two Kaggle files and check required columns and IDs. |
| `src/data/split_data.py` | Adapted from class example `src/data/split_data.py` | Use 70/30 stratified labeled data because Kaggle test labels are withheld. |
| `src/visualization/eda.py` | Adapted from class example `src/visualization/eda.py` | Use churn counts, Age, Contract Length, and date gap. |
| `src/models/knn_model.py` | `KNeighborsClassifier` pattern from class example `src/models/knn_model.py` | **Project-specific:** missing-value imputation, scaling, one-hot encoding, stratified sampling, and search over k. |
| `src/visualization/performance.py` and `src/models/evaluate_model.py` | Confusion matrix, accuracy, precision, recall, F1, and ROC pattern from class example `src/visualization/performance.py` and `src/models/train_model.py` | **Project-specific:** evaluate three models together, compute specificity, and save figures. |
| Baseline model | Earlier student experiments used Support Calls groups | **Project-specific:** write a classifier that emits those group probabilities. The class example's `DummyClassifier` instead predicts one constant class. |
| `src/data/preprocess.py` and `src/features/build_features.py` | Adapted from the student's `final.ipynb` data preprocessing cells | **Project-specific:** convert Support Calls and derive Days After Due; drop columns whose train/test roles differ. |
| `src/models/tree_model.py` | Adapted from the student's `final.ipynb` manual Decision Tree search function | **Project-specific:** the class example did not include a Decision Tree search; select the best validation ROC AUC. |
| `src/models/export_submission.py` | Adapted from the student's `final.ipynb` Decision Tree submission cell | **Project-specific:** refit and export three probability CSVs, read each back, and verify the rows. |
| `notebooks/customer_churn_final.ipynb` | Based on the student's `final.ipynb` | Original narrative translated literally; additional explanations are italic Markdown bullets beginning with `*`. |

* *A code section labeled "project-specific" was written or adapted for this dataset. The table does not imply that its exact implementation appeared in class.*
