# Product Success Prediction

An end-to-end machine learning project that predicts whether an e-commerce product is likely to be labelled **Success** or **Failure** using product category, promotion, colour and star rating.

## Demo

Run the Streamlit app locally using the commands in section 7. Choose a category, promotion and colour, enter a star rating, and click **Predict product**. The app displays Success or Failure.

An app screenshot or deployed URL can be added here when available.

## 1. Problem Statement and Impact

Online retailers need a way to explore which products resemble historically successful listings. This project provides a classification demo for merchandising teams, marketing analysts and students. It can help prioritize products for further review and compare input combinations.

TOP and FLOP are the labels in the dataset's `success_indicator` column. They do not establish actual profit or guarantee future sales. The dataset does not document how those labels were assigned.

## 2. Dataset

- Local file — `DATA/Product_Top_Flop_Dataset.csv`
- Size — 8,000 rows and 6 columns
- Features — `category`, `main_promotion`, `color`, `stars`
- Target — `success_indicator` with `top` and `flop` labels
- Identifier — `item_no`, excluded from training
- Class distribution — 5,185 TOP and 2,815 FLOP

The original external source and licence are not documented in the project files.

## 3. Approach

1. Load the CSV in `ML_PROJECT.ipynb` and inspect missing values, duplicates and distributions.
2. Remove the item identifier and mark ratings outside 1–5 as missing.
3. Split data into 80% training and 20% testing with random state 42.
4. Fill missing training and test ratings using the training mean.
5. One-hot encode categorical inputs, label-encode the target and standardize stars.
6. Apply SMOTE to the training data and train classification models.
7. Save the SVC, scaler and target encoder with Joblib.
8. In Streamlit, transform the selected inputs to match the model features and display the predicted label.

## 4. Results

Accuracy values below are from the saved notebook outputs. Accuracy is the fraction of test examples classified correctly.

| Model | Test accuracy |
| --- | ---: |
| Logistic Regression | 79.06% |
| Decision Tree | 80.50% |
| Random Forest | 85%
| Support Vector Classifier (SVC) | 85.06% |
| XGBoost Random Forest | 83.06% |
| Voting Classifier | 83.94% |

The Random Forest evaluation cell uses the Decision Tree predictions. Its reported accuracy needs to be recalculated. The app loads the saved SVC model.

## 5. Key Insights and Findings

- SVC has the highest recorded test accuracy among the verified results in this notebook.
- All four input features are supplied to the model. Their influence can differ, and changing one input may leave the predicted class unchanged.
- A prediction reflects patterns in historical labelled data. It cannot establish that a promotion or colour causes success.
- A star rating may be unavailable for a new product, which limits pre-launch use.

## 6. Challenges Faced

- Invalid ratings — ratings outside 1–5 are marked missing and filled using the training mean.
- Categorical inputs — one-hot encoding converts text categories to numeric features.
- Class imbalance — SMOTE is applied to the training set.
- Consistent inference — the app uses the saved scaler and encoder and aligns inputs to the model's feature names.
- Evaluation — the Random Forest score needs correction because its evaluation cell reuses another model's predictions.

## 7. How to Run Locally

Project files

```text
ML PROJECT/
  DATA/Product_Top_Flop_Dataset.csv
  ML_PROJECT.ipynb
  app.py
  project_model.pkl
  project_scaler.pkl
  project_enocoder.pkl
  requirments.txt
  README.md
```

Open PowerShell in the project folder or run the following commands, adjusting the path if needed.

```powershell
cd "C:\Users\FARIS\OneDrive\Desktop\ML PROJECT"
python -m pip install -r requirments.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Keep the three PKL files in the project folder and run the command from that folder. Load only trusted model files. For notebook work, install Jupyter and open `ML_PROJECT.ipynb`. Notebook training also uses matplotlib, imbalanced-learn and xgboost.

## 8. Limitations and Future Improvements

- Evaluate precision, recall, F1 and a confusion matrix alongside accuracy.
- Use a consistent fitted categorical encoder for training and inference. The notebook currently applies dummy encoding separately to training and test data.
- Review SMOTE for categorical features and use cross-validation on training folds.
- Verify label definitions and dataset provenance, and test on newer independent product data.
- Add more relevant information such as price, sales history and inventory if available.
- Add explainability tools to inspect feature contributions and validate their interpretation.

## 9. Tech Stack and Contact

- Python, pandas, NumPy
- scikit-learn, imbalanced-learn, XGBoost
- Jupyter Notebook, Streamlit, Joblib, matplotlib
- muhammed-faris-m-s-b8518b451, muhammedfaris1983@gmail.com, 7306830585