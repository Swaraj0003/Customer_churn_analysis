# Telco Customer Churn Analysis & Prediction

An end-to-end customer churn analytics and machine learning project
using the IBM Telco Customer Churn dataset. The project combines data
cleaning, exploratory data analysis (EDA), feature engineering, model
comparison, hyperparameter tuning, and churn-risk threshold optimisation
to identify customers who are more likely to leave a telecom service.

> **Project objective:** Turn customer data into actionable retention
> insights and build a classification model that prioritises the
> identification of potential churners.

## Project Overview

Customer churn directly affects recurring revenue and long-term business
growth. This project explores customer demographics, service
subscriptions, contract details, billing patterns, and customer tenure
to understand churn behaviour.

The machine learning workflow compares multiple classification
algorithms and selects a tuned Gradient Boosting model. The
classification threshold is adjusted to favour churn detection,
reflecting a retention-focused use case where missing a potential
churner may be costly.

## Dataset

**Dataset:** IBM Telco Customer Churn

The dataset contains customer-level information, including:

-   Customer profile: gender, senior-citizen indicator, partner, and
    dependents
-   Services: phone, internet, security, backup, device protection,
    technical support, and streaming
-   Account information: contract type, paperless billing, and payment
    method
-   Billing: monthly charges and total charges
-   Customer tenure
-   Target variable: `Churn` (`Yes` / `No`)

The cleaned working dataset used for analysis contains **7,032 customer
records and 24 columns**.

## Tools & Technologies

-   **Python** --- data analysis and model development
-   **Pandas, NumPy** --- data manipulation and numerical operations
-   **Matplotlib, Seaborn** --- exploratory data visualisation
-   **Scikit-learn** --- preprocessing, model training, evaluation, and
    tuning
-   **Joblib** --- model artifact persistence
-   **Power BI Service** --- interactive business reporting (dashboard
    development)
-   **FastAPI** --- planned model-serving layer

## Project Workflow

1.  **Data cleaning**
    -   Checked data types, missing values, duplicates, and inconsistent
        text values.
    -   Converted `TotalCharges` to a numeric field.
    -   Handled blank total-charge values associated with zero-tenure
        customers.
    -   Prepared a clean dataset for analysis and modelling.
2.  **Exploratory data analysis**
    -   Analysed churn distribution and customer characteristics.
    -   Compared churn across contract types, tenure groups, internet
        services, payment methods, and technical-support subscriptions.
    -   Identified customer segments associated with elevated churn.
3.  **Feature engineering**
    -   Created `CustomerLifecycle` from customer tenure.
    -   Created `IsNewCustomer` to identify customers with tenure of six
        months or less.
    -   Created `HasInternetService` to distinguish customers with and
        without internet service.
    -   Created `TotalAddOnServices` to count selected subscribed add-on
        services.
4.  **Machine learning**
    -   Encoded the target variable (`No` = 0, `Yes` = 1).
    -   Used a stratified train-test split.
    -   Applied numerical and categorical preprocessing through a
        Scikit-learn pipeline.
    -   Compared Logistic Regression, Gradient Boosting,
        HistGradientBoosting, Random Forest, Extra Trees, and Decision
        Tree models.
    -   Tuned selected models using cross-validation and PR-AUC.
5.  **Threshold optimisation**
    -   Selected a classification threshold using out-of-fold
        predictions and the F2 score.
    -   Used a threshold of **0.14** to increase churn recall.
    -   This threshold is intentionally more recall-oriented and
        produces more false positives than the default 0.50 threshold.
6.  **Model persistence and deployment preparation**
    -   Saved the trained model, selected threshold, feature-column
        list, model parameters, and metadata in a Joblib artifact.
    -   Prepared a FastAPI serving approach. API validation and
        deployment remain separate implementation steps.

## Model Performance

The tuned Gradient Boosting model was selected based on cross-validation
PR-AUC.

  -------------------------------------------------------------------------------
  Model          Accuracy   Precision     Recall   F1-score    ROC-AUC     PR-AUC
  ------------ ---------- ----------- ---------- ---------- ---------- ----------
  Logistic         0.8034      0.6621     0.5324     0.5899     0.8486     0.6646
  Regression                                                           

  Gradient         0.8043      0.6664     0.5278     0.5888     0.8477     0.6638
  Boosting                                                             

  Hist             0.7877      0.6232     0.5110     0.5607     0.8369     0.6449
  Gradient                                                             
  Boosting                                                             

  Random           0.7940      0.6458     0.4997     0.5630     0.8292     0.6316
  Forest                                                               

  Extra Trees      0.7799      0.6051     0.4943     0.5438     0.8020     0.5812

  Decision         0.7289      0.4910     0.5064     0.4984     0.6583     0.3810
  Tree                                                                 
  -------------------------------------------------------------------------------

### Tuned model and selected threshold

-   Tuned Gradient Boosting cross-validation PR-AUC: **0.6696**
-   Selected decision threshold: **0.14**
-   Test-set churn recall at the selected threshold: **0.91**
-   Test-set churn precision at the selected threshold: **0.43**

At this threshold, the model identifies a larger proportion of actual
churners, but a substantial number of customers flagged as high risk may
not churn. The threshold should be selected in a real business setting
using the cost of retention campaigns, the cost of missed churners, and
available intervention capacity.

## Key Business Insights

The exploratory analysis indicated several churn patterns:

-   **Contract type:** Month-to-month customers showed substantially
    higher churn than customers on one- or two-year contracts.
-   **Tenure:** Customers in the early stages of their relationship with
    the provider showed higher churn.
-   **Internet service:** Fiber-optic customers had higher observed
    churn than DSL and customers without internet service.
-   **Payment method:** Electronic-check customers showed higher
    observed churn than customers using automatic payment methods.
-   **Technical support:** Customers without a technical-support
    subscription showed higher observed churn than customers with the
    service.

These are observed associations in the dataset, not proof that any
single factor causes churn. They can help guide further investigation
and targeted retention experiments.

## Repository Structure

A suggested repository layout:

``` text
telco-customer-churn/
│
├── data/
│└── README.md                 # Dataset source and download instructions
│
│└── telco_churn_analysis.ipynb
│
│└── customer_churn_model.joblib
│
├── reports/
│   └── power_bi_dashboard/       # Dashboard screenshots or report notes
│
├── app/                          # FastAPI implementation (in progress)
│
├── requirements.txt
└── README.md
```

Update the filenames and folders to match the actual repository before
publishing. Do not commit private, licensed, or very large data files
unless the dataset licence permits it.

## How to Run the Analysis

1.  Clone the repository:

    ``` bash
    git clone <your-repository-url>
    cd telco-customer-churn
    ```

2.  Create and activate a virtual environment:

    ``` bash
    python -m venv venv
    ```

    Windows:

    ``` bash
    venv\Scripts\activate
    ```

    macOS/Linux:

    ``` bash
    source venv/bin/activate
    ```

3.  Install the required libraries:

    ``` bash
    pip install -r requirements.txt
    ```

4.  Open the analysis notebook:

    ``` bash
    jupyter notebook
    ```

    Run the notebook cells in sequence. Update the dataset path in the
    notebook to the location of your local CSV file.

## Model Input and Feature Engineering

The model was trained using the following 23 features:

-   `gender`, `SeniorCitizen`, `Partner`, `Dependents`, `tenure`
-   `PhoneService`, `MultipleLines`, `InternetService`
-   `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`
-   `StreamingTV`, `StreamingMovies`, `Contract`, `PaperlessBilling`
-   `PaymentMethod`, `MonthlyCharges`, `TotalCharges`
-   `IsNewCustomer`, `HasInternetService`, `CustomerLifecycle`,
    `TotalAddOnServices`

The final four fields are engineered from the original customer
attributes. Any prediction service must reproduce the notebook's feature
engineering and column order exactly.

## Limitations

-   The analysis uses a historical, publicly available dataset and may
    not represent current telecom customer behaviour.
-   The model estimates patterns in the available data; it does not
    establish causal relationships.
-   The selected 0.14 threshold is based on an F2-oriented evaluation
    and has not been validated against a real retention campaign's
    financial costs.
-   Model performance can change when applied to new customers,
    different providers, or data collected under different conditions.
-   The FastAPI deployment and production monitoring should be treated
    as separate steps until implemented and tested.

## Future Improvements

-   Complete and test the FastAPI prediction service.
-   Add automated tests to verify that API predictions match notebook
    predictions.
-   Build and publish the Power BI report with interactive churn KPIs
    and segment analysis.
-   Add explainability using SHAP or permutation importance.
-   Evaluate threshold selection using business cost and
    campaign-capacity assumptions.
-   Add model monitoring and a retraining workflow.

<img width="2606" height="1472" alt="Telco_Churn_Dashboard" src="https://github.com/user-attachments/assets/8570378e-d892-4e22-818a-562dad47083d" />

## Author

**Swaraj Soman**

GitHub:(https://github.com/Swaraj0003)

------------------------------------------------------------------------

*This project was developed for practical learning and portfolio
demonstration in data analytics and machine learning.*
