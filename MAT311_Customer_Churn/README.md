# MAT 311 Final Project: Customer Churn Prediction

Juyoung Jung · MAT 311

This repository uses the provided customer churn CSV files to compare a baseline, k-NN, and Decision Tree. The project generates predictions for the "Customer Churn Prediction Kaggle competition" (https://www.kaggle.com/competitions/customer-churn-prediction5/overview). 

## Directory structure

```text
mat311_customer_churn_juyoung_jung/
├── main.py
├── requirements.txt
├── README.md
├── CODE_ORIGIN.md
├── data/
│   ├── raw/train.csv
│   ├── raw/test.csv
│   └── processed/README.md
├── notebooks/customer_churn_final.ipynb
├── src/
│   ├── data/load_data.py, preprocess.py, split_data.py
│   ├── features/build_features.py
│   ├── models/baseline_model.py, knn_model.py, tree_model.py
│   ├── models/train_model.py, evaluate_model.py, export_submission.py
│   └── visualization/eda.py, performance.py
├── figures/
└── submissions/     # Generated when the project runs
```


## How to Run

1. After extracting the ZIP file, open the `mat311_customer_churn_juyoung_jung` folder in Terminal or VS Code.

2. Set up your Python environment and install the package:

   ```PowerShell
   conda create -n mat311_churn python=3.11 -y
   conda activate mat311_churn
   python -m pip install -r requirements.텍스트
   ```

3. The provided `train.csv` and `test.csv` files are located in the `data/raw/` folder. Keep this name and location when replacing with the new Kaggle download.
4. Run the entire workflow from the project folder:

   ```PowerShell
   Python main.Pie
   ```

5. To check each experiment cell individually, open `notebooks/customer_churn_final.ipynb`, select the above environment as the kernel, and run all the cells. IPYNB works when the VS Code working directory is the project folder or the `notebooks` folder. For reproducible workflows in the repository, please visit `main.py .

6. Find the graphs in the `figures/` folder and the three prediction files in the `submissions/` folder. If you need public scores, upload the CSV file directly to Kaggle.



## Data Preparation and Model Comparison

Remove the customer from the original IPYNBModel inputs include ID, customer status, payment delay, two date strings, and churn data. Change 'Support Calls = none' to 0 and add 'Days After Due = Last Payment Date - Last Due Date'. Since the date only includes the month and day, the same year is used for subtraction. The characteristic matrix has 10 columns.

The training CSV has 303,124 rows, and the provided test CSV has 133,776 rows. In the learning file, the customer state matches the dropout exactly, and all test states are enabled. Payment delays were omitted in the training row at 29.14%, and not at all in the test row. This mismatch explains why the regional score was high but the Kaggle score was low when payment delays occurred.

All three models use the same 70/30 training/validation split (`random_state=42`). The baseline uses the dropout rate by support call group. After preprocessing, the k-NN model compares `k=5, 15, 38` and uses 12,000 fixed-layer samples for practical experimental purposes. The decision tree uses the `criterion=gini` option to search with depths of 10, 12, 14, 16, and 18 and minimum leaf sizes of 100, 150, and 200. Respecify the selected tree to all labeled rows in the submission CSV.

The output table contains each model's ROC, AUC, accuracy, precision, recall, specificity, and F1 score. Each model includes a confusion matrix, and the figure compares the ROC curves with the validation metrics. The three CSV files contain customer informationIn the original test row order, predict the ID and dropout probability (= 1).

## Regional Result Reproduction

These results were obtained by placing the CSV file inside this ZIP folder and running it with the default settings. These scores are not Kaggle public scores, but those in the reserved validation row.

| Model | Validation ROC AUC | Selected Settings |
|---|---:|---|
| Reference Line | 0.74765 | 5 at Support Close |
| k-NN | 0.91498 | k = 38, number of sampled training iterations = 12,000 |
| Decesion Tree | 0.94676 | max_depth = 14, min_samples_leaf = 200, gini |

## What I learned and reflection

My original experiment with Payment Delay gave a local ROC AUC near 0.99, but the Kaggle score was near 0.49. I compared train.csv and test.csv and decided to remove this column. I also learned that a local validation score and a Kaggle public score can be different.
