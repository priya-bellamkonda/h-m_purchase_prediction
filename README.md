# Predicting Clothing Purchase Behaviour in Online Fashion Retail (XGBoost vs TabNet)

MSc Artificial Intelligence dissertation project, National College of Ireland.

This project predicts whether a customer will buy a specific fashion item, using transaction, product and customer data from the **H&M Personalized Fashion Recommendation Dataset** (Kaggle). It compares a fast tree-based model (**XGBoost**) with a deep learning model for tabular data (**TabNet**), and looks at accuracy, training cost, interpretability, fairness across customer groups and an assumption-based business value estimate.

**Live demo:** [Hugging Face Space](https://huggingface.co/spaces/AIINFASHION/hm-purchase-prediction)
(The Space sleeps when not in use. If you see a "Restart" button, click it and wait about a minute.)

## Key Results

| Metric | XGBoost | TabNet |
|---|---|---|
| Accuracy | 76.65% | **77.74%** |
| Precision | 73.69% | **75.48%** |
| Recall | **82.90%** | 82.17% |
| F1-score | 0.7802 | **0.7869** |
| ROC-AUC | 0.8455 | **0.8584** |
| Training time | **51 seconds** | 11,095 seconds (about 3.1 hours, GPU) |

- TabNet is about 1.09 percentage points more accurate, at about 218 times the training time.
- XGBoost is the practical choice when fast, frequent retraining matters. TabNet is worth considering when offline batch training is acceptable and interpretability (attention masks) is useful.

## Data and Method

- **Dataset:** H&M Personalized Fashion Recommendation (Kaggle), more than 31 million transactions, about 100,000 products and 1.3 million customers (Sept 2018 to Sept 2020).
- **Balanced sample:** 4 million records, made of 2 million real purchases and 2 million realistic synthetic non-purchases. Non-purchases are random (customer, article) pairs that do not appear in the transaction log, with realistic price and sales channel values added to avoid data leakage.
- **Preprocessing:** merged transactions, articles and customers; median/mode imputation; label encoding; 12 encoded input features.
- **Split:** 80:20 stratified (3.2 million train, 800,000 test).
- **TabNet settings:** batch size 1024, Adam optimizer, learning rate 0.02, 10 epochs with early stopping, trained on GPU.
- **Environment:** Python 3.10, Google Colab Pro+ GPU, random seed 42.

## Customer Segmentation and Fairness

K-means (k = 5) on age, club membership and fashion-news frequency split the 800,000 test customers into five groups. TabNet beat XGBoost in every group, by **0.79 to 1.34 percentage points**, and XGBoost was not significantly better in any group. No sign of demographic bias was found.

## Business Value (Assumption-Based Estimate)

The report estimates the value of TabNet's 1.09 point improvement for a retailer at H&M's scale. This is an illustrative scenario, not a measured result. It assumes 1.3 million customers, 10 personalised recommendations per customer per month, an average purchase of EUR 50, a 15% conversion rate and a 40% profit margin (about EUR 3 profit per correct recommendation). Under these assumptions the estimate is about **EUR 5.1 million extra profit per year**. Real results would depend on how a retailer actually uses the predictions.

## Limitations

- No time information (purchase sequences, seasonality, recency) is used.
- No user-level embeddings or collaborative filtering signals.
- TabNet tuning was conservative (10 epochs) to limit compute cost.
- No temporal hold-out test (testing on a future time period).
- The business value figures depend on industry-standard assumptions.

## How to Run

1. Download the dataset from Kaggle: https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations
2. Place `transactions_train.csv`, `articles.csv` and `customers.csv` in your working directory. They are not included here because of their size and Kaggle's licence.
3. Install the packages:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost pytorch-tabnet
   ```
4. Open `hm_purchase_prediction.ipynb` (Google Colab with a GPU is recommended for TabNet) and run all cells.

## Repository Contents

- `hm_purchase_prediction.ipynb`: preprocessing, training, evaluation and charts
- Project report (PDF): full methodology and results
- Configuration manual (PDF): how to set up and reproduce the work
- `LICENSE`: MIT

## Author

**Priyanka Bellamkonda**, MSc Artificial Intelligence, National College of Ireland
GitHub: [priya-bellamkonda](https://github.com/priya-bellamkonda) · LinkedIn: [priyanka-bellamkonda](https://www.linkedin.com/in/priyanka-bellamkonda-014675246/)
