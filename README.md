# BiteRoute — Delivery Time Estimator

**Machine Learning project · Group 6 · Department of Information Technology · Babcock University**

BiteRoute is an academic machine-learning prototype that estimates the **remaining delivery time after an order has been picked up**. It uses rider, route, order and delivery-condition information with a trained Random Forest regression pipeline.

> **Important:** This model was trained on an India-based Zomato food-delivery dataset. It has not been validated for Nigerian delivery operations and should not be treated as a locally calibrated or guaranteed arrival-time service.

## Live application

Open the deployed Streamlit application: **https://t3shmamkt.streamlit.app/**

## What the application does

- Presents an overview of the project and its model results.
- Accepts rider, route, order, weather, traffic and vehicle details.
- Uses the saved Random Forest pipeline to estimate remaining delivery time in minutes.
- Compares Linear Regression, Decision Tree and Random Forest test-set results.
- Explains the dataset, preprocessing, modelling approach and project limitations.
- Provides Light and Dark appearance options.

## Model performance

The following results were measured on the held-out test set. MAE and RMSE are in minutes; R² is unitless.

| Model | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---:|---:|---:|
| Linear Regression | 5.714 | 7.102 | 0.484 |
| Decision Tree | 6.216 | 7.788 | 0.379 |
| **Random Forest** | **4.666** | **5.764** | **0.660** |

Random Forest was selected because it achieved the lowest MAE and RMSE and the highest R² among the three evaluated models.

**How to interpret the MAE:** an MAE of about 4.67 minutes means the model's predictions differed from the actual remaining time by an average of about 4.67 minutes across the test examples. It does not mean every individual prediction will be within 4.67 minutes.

## Dataset and preparation

The project used the Zomato food-delivery dataset, which originally contained **45,584 records**. After data preparation and target construction, **34,441 records** were retained for modelling.

The target was derived as:

`Remaining delivery time = Time_taken (min) − Preparation time`

Preparation time was calculated from the order and pickup timestamps. Records with unavailable timing information or a negative derived remaining-time target were excluded.

Key preparation steps included:
- Checking missing values and handling predictor gaps in the modelling pipeline.
- Identifying invalid restaurant coordinates.
- Calculating restaurant-to-delivery distance in kilometres using the Haversine formula.
- Preparing numerical and categorical predictors for the model.

The model uses 11 predictors:

**Numerical:** rider age, rider rating, calculated delivery distance, vehicle condition and number of multiple deliveries.

**Categorical:** weather conditions, road traffic density, order type, vehicle type, festival indicator and city category.

The prepared data was split into **27,552 training records (80%)** and **6,889 test records (20%)**.

## Feature findings

The project's feature-importance analysis identified weather conditions, road traffic density and delivery distance as leading contributors to the Random Forest predictions. Feature importance describes how the model used information; it does not establish that a feature causes a delivery to take longer.

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/Lekan888/Delivery_Time_Estimator.git
cd Delivery_Time_Estimator
```

### 2. Create and activate a virtual environment

**Windows (Command Prompt):**

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the application

```bash
streamlit run app.py
```

The application expects `delivery_time_random_forest.pkl` to be in the same directory as `app.py`. The model file is stored with Git Large File Storage (Git LFS), so Git LFS must be installed before cloning if you need to retrieve the full model artifact.

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | Streamlit application and prediction interface |
| `delivery_time_random_forest.pkl` | Saved Random Forest preprocessing-and-prediction pipeline |
| `requirements.txt` | Python dependencies |
| `Delivery_Time_Estimator_Group_6_Documentation.pdf` | Group project documentation |
| `.gitattributes` | Git LFS tracking configuration |

The source dataset is not included in this repository. The deployed application uses the saved model artifact and does not require the original CSV at runtime.

## Limitations and future work

- **Geographic coverage:** the source data represents deliveries in India. Local Nigerian data is needed to evaluate and calibrate the model for Nigerian operations.
- **Target construction:** the remaining-time target depends on the source order, pickup and delivery timestamps being accurate and correctly interpreted.
- **No live integrations:** the prototype does not connect to live GPS, traffic feeds, restaurant systems or rider-tracking services.
- **Prediction uncertainty:** the displayed test-set MAE is an average across examples; individual predictions may have larger errors.

Possible future work includes collecting and evaluating a Nigerian delivery dataset, testing on newer unseen deliveries, estimating prediction intervals and integrating reliable live route or traffic data.

## Academic project details

- **Project:** Delivery Time Estimator Using Machine Learning
- **Group:** Group 6
- **Department:** Information Technology
- **Institution:** Babcock University
- **Course:** Machine Learning
- **Course code:** BU-CSC325
- **Model:** Random Forest Regressor
- **Scikit-learn version:** 1.6.1

---

*BiteRoute is an academic demonstration and should not be used as the sole basis for delivery, dispatch or customer-arrival decisions.*
