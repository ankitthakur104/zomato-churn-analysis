import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib
import os

# -----------------------------
# Configurable constants
# -----------------------------
CHURN_THRESHOLD_DAYS_LIST = [30, 60, 90, 120]  # candidate churn definitions
MIN_CLASS_RATIO = 0.2  # at least 20% of smaller class required
DATA_FILE = "zomato_customers.csv"

# -----------------------------
# Step 1: Load dataset
# -----------------------------
if os.path.exists(DATA_FILE):
    df = pd.read_csv(DATA_FILE)
    print(f"[INFO] Loaded dataset from {DATA_FILE}, shape = {df.shape}")
else:
    print("[WARN] No dataset found, generating synthetic data...")
    np.random.seed(42)
    df = pd.DataFrame({
        'CustomerID': range(1, 501),
        'OrderFrequency': np.random.poisson(lam=3, size=500),
        'LastOrder': np.random.randint(1, 200, size=500),
        'Rating': np.random.randint(1, 6, size=500),
        'Complaints': np.random.binomial(1, 0.2, size=500)
    })

# -----------------------------
# Step 2: Feature Engineering
# -----------------------------
df['avg_order_gap'] = np.where(df['OrderFrequency'] > 0, df['LastOrder'] / df['OrderFrequency'], df['LastOrder'])
df['days_since_last_order'] = df['LastOrder']

# -----------------------------
# Step 3: Define churn dynamically
# -----------------------------
def define_churn_dynamic(df):
    for threshold in CHURN_THRESHOLD_DAYS_LIST:
        df['churn'] = (df['days_since_last_order'] > threshold).astype(int)
        counts = df['churn'].value_counts(normalize=True)
        if counts.min() >= MIN_CLASS_RATIO:
            print(f"[INFO] Using threshold {threshold} days -> class balance {counts.to_dict()}")
            return df, threshold
    print(f"[WARN] No balanced threshold found, defaulting to {CHURN_THRESHOLD_DAYS_LIST[-1]} days")
    df['churn'] = (df['days_since_last_order'] > CHURN_THRESHOLD_DAYS_LIST[-1]).astype(int)
    return df, CHURN_THRESHOLD_DAYS_LIST[-1]

df, chosen_threshold = define_churn_dynamic(df)

# -----------------------------
# Step 4: Train/Test Split
# -----------------------------
X = df[['OrderFrequency', 'Rating', 'Complaints', 'avg_order_gap']]
y = df['churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -----------------------------
# Step 5: Build & Train Model
# -----------------------------
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LogisticRegression(max_iter=1000))
])
pipeline.fit(X_train, y_train)

# -----------------------------
# Step 6: Evaluation
# -----------------------------
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:, 1]

print("\n[RESULTS] Classification Report:\n", classification_report(y_test, y_pred))
print("[RESULTS] ROC-AUC Score:", roc_auc_score(y_test, y_prob))

fpr, tpr, _ = roc_curve(y_test, y_prob)
plt.plot(fpr, tpr, label=f'LogReg (AUC={roc_auc_score(y_test, y_prob):.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Customer Churn')
plt.legend()
plt.show()

# -----------------------------
# Step 7: Recommend Actions
# -----------------------------
df['churn_prob'] = pipeline.predict_proba(X)[:, 1]
high_risk = df[df['churn_prob'] > 0.6]

def recommend_offer(row):
    if row['Complaints'] > 0:
        return "Resolve complaints + 20% discount"
    elif row['Rating'] <= 3:
        return "Offer cashback + personalized meal"
    else:
        return "Loyalty reward program"

high_risk['Retention_Offer'] = high_risk.apply(recommend_offer, axis=1)
print(f"\n[INFO] High-risk customers identified: {high_risk.shape[0]}")
print(high_risk[['CustomerID', 'churn_prob', 'Retention_Offer']].head())

# Save results
high_risk[['CustomerID', 'churn_prob', 'Retention_Offer']].to_csv("top_risk_customers.csv", index=False)
joblib.dump(pipeline, "churn_model_pipeline.joblib")
print("\n[SAVED] top_risk_customers.csv and churn_model_pipeline.joblib")
