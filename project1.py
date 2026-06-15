import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("Dataset for Data Analytics - Sheet1.csv")

print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFirst 5 Rows:")
print(df.head())

# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

print("\nDate Range:")
print(df["Date"].min())
print(df["Date"].max())

# Missing value report
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100

missing_df = pd.DataFrame({
    "Missing Count": missing,
    "Missing %": missing_percent
}).sort_values("Missing %", ascending=False)

print("\nMissing Value Report:")
print(missing_df[missing_df["Missing Count"] > 0])

from sklearn.impute import KNNImputer

# ── PHASE 1: MISSING VALUE TREATMENT ──────────────────────────

print("\nStarting Missing Value Treatment...")


# Save original coupon usage BEFORE imputation
original_coupon_missing = df["CouponCode"].isnull()
# CouponCode has >20% missing values
# Convert to category codes for KNN imputation

coupon_mapping = dict(
    enumerate(df["CouponCode"].astype("category").cat.categories)
)

df["CouponCode"] = (
    df["CouponCode"]
    .astype("category")
    .cat.codes
    .replace(-1, np.nan)
    .astype(float)
)

# KNN Imputation
knn = KNNImputer(n_neighbors=5)

df[["CouponCode"]] = knn.fit_transform(df[["CouponCode"]])

# Convert back to original labels
df["CouponCode"] = (
    df["CouponCode"]
    .round()
    .astype(int)
    .map(coupon_mapping)
)

print("Missing values after imputation:")
print(df.isnull().sum())

print("\nTotal Missing Values Remaining:")
print(df.isnull().sum().sum())

# ── PHASE 1: OUTLIER TREATMENT (IQR) ──────────────────────────

print("\nStarting Outlier Treatment...")

numeric_cols = [
    "Quantity",
    "UnitPrice",
    "ItemsInCart",
    "TotalPrice"
]

numeric_df = df[numeric_cols]

Q1 = numeric_df.quantile(0.25)
Q3 = numeric_df.quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

# Count outliers
outliers_count = ((numeric_df < lower) | (numeric_df > upper)).sum()

outlier_summary = pd.DataFrame({
    "Outliers Found": outliers_count,
    "Lower Bound": lower.round(2),
    "Upper Bound": upper.round(2)
})

print("\nOutlier Summary:")
print(outlier_summary[outlier_summary["Outliers Found"] > 0])

# Winsorization using numpy.clip
df[numeric_cols] = numeric_df.clip(
    lower=lower,
    upper=upper,
    axis=1
)

print("\nOutlier treatment completed.")
print("Dataset shape:", df.shape)

# ── PHASE 2: FEATURE ENGINEERING ──────────────────────────────

print("\nStarting Feature Engineering...")

# Ensure Date is datetime
df["Date"] = pd.to_datetime(df["Date"])

# Feature 1: Month of Order
df["OrderMonth"] = df["Date"].dt.month

# Feature 2: Whether Coupon Was Originally Present
df["UsedCoupon"] = (~original_coupon_missing).astype(int)

# Feature 3: Average Value Per Item
df["AverageItemValue"] = df["TotalPrice"] / df["Quantity"]

# Feature 4: Cart Efficiency
df["CartEfficiency"] = df["Quantity"] / df["ItemsInCart"]

print("\nNew Features Added:")
print(
    df[
        [
            "OrderMonth",
            "UsedCoupon",
            "AverageItemValue",
            "CartEfficiency"
        ]
    ].head()
)

print("\nShape After Feature Engineering:")
print(df.shape)

# ── PHASE 2: ONE-HOT ENCODING ─────────────────────────────────

print("\nStarting One-Hot Encoding...")

# Target variable
target = df["TotalPrice"]

# Columns not useful for modeling
df = df.drop(
    columns=[
        "OrderID",
        "CustomerID",
        "TrackingNumber",
        "ShippingAddress",
        "Date",
        "TotalPrice"
    ]
)

# One-Hot Encode categorical columns
df = pd.get_dummies(df, drop_first=True)

# Add target back
df["TotalPrice"] = target

print("\nShape After Encoding:")
print(df.shape)

print("\nSample Columns:")
print(df.columns[:20].tolist())

# ── PHASE 2: MULTICOLLINEARITY CHECK ──────────────────────────

print("\nChecking Multicollinearity...")

features = df.drop(columns=["TotalPrice"])

corr_matrix = features.corr().abs()

upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

high_corr_df = (
    upper.stack()
    .reset_index()
    .rename(
        columns={
            "level_0": "Feature A",
            "level_1": "Feature B",
            0: "Correlation"
        }
    )
    .query("Correlation > 0.80")
    .sort_values("Correlation", ascending=False)
    .reset_index(drop=True)
)

high_corr_df["Correlation"] = high_corr_df["Correlation"].round(3)

print("\nHighly Correlated Pairs:")
print(high_corr_df)


# ── PHASE 2: DROP COLLINEAR FEATURES ──────────────────────────

target_corr = df.corr()["TotalPrice"].abs()

drop_a = high_corr_df[
    high_corr_df.apply(
        lambda r:
        target_corr.get(r["Feature A"], 0)
        <
        target_corr.get(r["Feature B"], 0),
        axis=1
    )
]["Feature A"]

drop_b = high_corr_df[
    high_corr_df.apply(
        lambda r:
        target_corr.get(r["Feature A"], 0)
        >=
        target_corr.get(r["Feature B"], 0),
        axis=1
    )
]["Feature B"]

cols_to_drop = set(drop_a).union(set(drop_b))

df.drop(columns=list(cols_to_drop), inplace=True)

print(f"\nDropped {len(cols_to_drop)} collinear features")
print("Shape After Cleanup:", df.shape)


# ── PHASE 3: PANDERA VALIDATION ───────────────────────────────

import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema, Check

schema = DataFrameSchema(
    {
        "Quantity": Column(int, Check.greater_than(0)),
        "UnitPrice": Column(float, Check.greater_than(0)),
        "ItemsInCart": Column(int, Check.greater_than(0)),
        "CartEfficiency": Column(float, Check.greater_than(0)),
        "TotalPrice": Column(float, Check.greater_than(0))
    }
)

try:
    schema.validate(df, lazy=True)
    print("\nPandera Validation PASSED")
except pa.errors.SchemaErrors as e:
    print("\nPandera Validation FAILED")
    print(e.failure_cases)


# ── SAVE CLEAN DATASET ────────────────────────────────────────

df.to_csv("cleaned_decodelabs_dataset.csv", index=False)

print("\nDataset saved successfully.")
print("Final Shape:", df.shape)


