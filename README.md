**Personalized Healthcare Recommendations**
# Blood Transfusion Service Center Analysis

## Project Overview
This project analyzes the **Blood Transfusion Service Center Data Set** to understand donor behavior and predict the likelihood of future donations. The goal is to provide actionable "Personalized Healthcare Recommendations" (in the form of donor retention strategies) based on historical donation patterns.

## Dataset
The dataset (`blood.csv`) contains 748 instances with the following attributes:
- **Recency (months)**: Months since last donation.
- **Frequency (times)**: Total number of donations.
- **Monetary (c.c. blood)**: Total blood donated in c.c. (Correlation = 1.0 with Frequency).
- **Time (months)**: Months since first donation.
- **Target (Class)**: 1 if the donor donated in March 2007, 0 otherwise.

## Analysis Workflow
1.  **Data Inspection**: Confirmed data quality and structure.
2.  **Exploratory Data Analysis (EDA)**:
    -   Generated correlation matrix to understand feature relationships.
    -   Identified strong multicollinearity between `Frequency` and `Monetary`.
3.  **Modeling**:
    -   Applied **Logistic Regression** and **Random Forest Classifier** to predict the `Target`.
    -   Used `StandardScaler` for Logistic Regression.
    -   Split data into Training (80%) and Testing (20%) sets.

## Key Findings & Insights
-   **Feature Importance**: `Recency` is typically the most significant predictor. Donors who have donated recently are much more likely to donate again. `Frequency` and `Time` also contribute but to a lesser extent.
-   **Model Performance**: The Random Forest model generally captures non-linear relationships better, providing robust predictions for donor targeting.

## Visualizations
-   **Correlation Matrix**: Saved as `correlation_matrix.png`.
-   **Feature Importance**: Saved as `feature_importance.png`.

## Recommendations
To improve blood donation rates (Personalized Healthcare Recommendation):
-   **Target Recent Donors**: Focus campaigns on donors with low `Recency` values (e.g., donated in the last 3-6 months).
-   **Re-engage Frequent Donors**: acknowledge and reward high-frequency donors to maintain their habit.
-   **Win-back Strategy**: For donors with high `Time` but low `Frequency` (churned), personalized outreach highlighting the critical need for blood may be effective.

## How to Run
1.  Ensure `blood.csv` is in the directory.
2.  Run the analysis script:
    ```bash
    python analyze_blood.py
    ```
3.  View the generated PNG files for visualizations.

