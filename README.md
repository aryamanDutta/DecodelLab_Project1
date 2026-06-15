# Decode Labs - Project 1

## Advanced EDA & Feature Engineering

### Project Overview

This project was completed as part of the Decode Labs Data Science Industrial Training Program.

The objective was to transform a raw dataset into a clean, machine-learning-ready dataset through statistical preprocessing, feature engineering, and validation techniques.

---

## Dataset

Dataset: E-commerce Order Analytics Dataset

Original Shape:

* Rows: 1200
* Columns: 14

Target Variable:

* TotalPrice

---

## Phase 1 - Data Cleaning

### Missing Value Treatment

The dataset contained missing values in the `CouponCode` column.

| Column     | Missing % |
| ---------- | --------- |
| CouponCode | 25.75%    |

KNN Imputation was applied using Scikit-Learn's `KNNImputer` to estimate and fill missing coupon values.

Result:

* Missing Values Before: 309
* Missing Values After: 0

### Outlier Treatment

Outliers were identified using the Interquartile Range (IQR) method.

Numeric columns analyzed:

* Quantity
* UnitPrice
* ItemsInCart
* TotalPrice

Outliers were capped using Winsorization (`numpy.clip`) to preserve all observations while reducing the influence of extreme values.

---

## Phase 2 - Feature Engineering

New features created:

### OrderMonth

Extracted month information from the order date.

### UsedCoupon

Indicates whether a coupon was originally present.

### AverageItemValue

Calculated as:

AverageItemValue = TotalPrice / Quantity

### CartEfficiency

Calculated as:

CartEfficiency = Quantity / ItemsInCart

---

## Encoding

Categorical variables were transformed using One-Hot Encoding.

Encoded columns included:

* Product
* PaymentMethod
* OrderStatus
* CouponCode
* ReferralSource

---

## Multicollinearity Analysis

A Pearson Correlation Matrix was constructed.

Highly correlated features (Correlation > 0.80) were identified.

The weaker feature (based on correlation with the target variable) was removed.

Result:

* 1 highly correlated feature removed

---

## Data Validation

Pandera was used to enforce data quality contracts.

Validation checks included:

* Quantity > 0
* UnitPrice > 0
* ItemsInCart > 0
* CartEfficiency > 0
* TotalPrice > 0

Result:

* Validation Passed

---

## Final Output

Final Dataset Shape:

* 1200 Rows
* 27 Columns

Output File:

`cleaned_decodelabs_dataset.csv`

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Pandera

---

## Author

Aryaman Dutta

Decode Labs Data Science Program - 2026
