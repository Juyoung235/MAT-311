# MAT 311 Final Project: Customer Churn Prediction

Juyoung Jung · MAT 311

This repository uses the provided customer churn CSV files to compare a baseline, k-NN, and Decision Tree. The project generates predictions for the "Customer Churn Prediction Kaggle competition" (https://www.kaggle.com/competitions/customer-churn-prediction5/overview). 

## Directory structure

```text
MAT311_Customer_Churn/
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

1. After downloading and extracting the repository ZIP, open the
MAT311_Customer_Churn folder in Terminal or VS Code.

2. Set up your Python environment and install the package:

   ```
   PowerShell
   conda create -n mat311_churn python=3.11 -y
   conda activate mat311_churn
   python -m pip install -r requirements.txt
   ```

3. The provided `train.csv` and `test.csv` files are located in the `data/raw/` folder. Keep this name and location when replacing with the new Kaggle download.
4. Run the entire workflow from the project folder:

   ```
   PowerShell
   python main.py
   ```

5. To check each experiment cell individually, open `notebooks/customer_churn_final.ipynb`, select the above environment as the kernel, and run all the cells. ipynb works when the VS Code working directory is the project folder or the `notebooks` folder. For reproducible workflows in the repository, please visit `main.py`.

6. Find the graphs in the `figures/` folder and the three prediction files in the `submissions/` folder. If you need public scores, upload the CSV file directly to Kaggle.



## Data Preparation and Model Comparison

I removed CustomerID, Customer Status, Payment Delay, Last Due Date,
Last Payment Date, and Churn from the model inputs. I changed "none"
in Support Calls to 0 and added Days After Due by subtracting
Last Due Date from Last Payment Date. The final dataset has 10 features.

The training CSV has 303,124 rows, and the test CSV has 133,776 rows.
In the training data, Customer Status matches Churn exactly, but all
customers in the test data are active. Payment Delay is missing in
29.14% of the training rows, but has no missing values in the test data.
This difference may explain why the local score was high while the
Kaggle score was low when I used Payment Delay.

All three models use the same validation rows from a 70/30 split
(random_state=42). The baseline uses the churn rate of each support
call group. The k-NN model compares k=5, 15, and 38 using a stratified
sample of 12,000 training rows to reduce runtime. The Decision Tree
compares depths of 10, 12, 14, 16, and 18 and minimum leaf sizes of
100, 150, and 200 with criterion="gini". The selected tree is trained
again on all labeled rows before predicting the Kaggle test data.

The output table contains each model's ROC, AUC, accuracy, precision, recall, specificity, and F1 score. Each model includes a confusion matrix, and the figure compares the ROC curves with the validation metrics. Each submission file contains CustomerID and the predicted probability of Churn = 1, in the original test.csv row order.

## Local Validation Results

These results were obtained by placing the CSV file inside this ZIP folder and running it with the default settings. 

| Model | Validation ROC AUC | Selected Settings |
|---|---:|---|
| Baseline | 0.74765 | Support Calls cutoff = 5 |
| k-NN | 0.91498 | k = 38, training sample size = 12,000 |
| Decision Tree | 0.94676 | max_depth = 14, min_samples_leaf = 200, gini |

## What I learned and reflection

My original experiment with Payment Delay gave a local ROC AUC near 0.99, but the Kaggle score was near 0.49. I compared train.csv and test.csv and decided to remove this column. I also learned that a local validation score and a Kaggle public score can be different.
