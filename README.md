# California House Price Prediction API

## Project Overview

An end-to-end Machine Learning project that predicts median house values using the California Housing dataset.

The project uses a Random Forest Regressor trained with Scikit-learn and exposes predictions through a REST API built using FastAPI.

It includes data preprocessing, exploratory data analysis, model training, hyperparameter tuning, input validation, automated testing, and API development.

> **Note:** The trained model file (`best_house_price_model.pkl`) is not included in this repository because of its large size. The API requires this file in the project root to run.

## Project Highlights

- Evaluated multiple regression algorithms.
- Used cross-validation for model comparison.
- Applied GridSearchCV for hyperparameter tuning.
- Achieved an R² score of approximately 0.806.
- Integrated the trained ML pipeline with FastAPI.
- Implemented input validation and automated tests.

## Tech Stack

- Python
- NumPy and Pandas
- Matplotlib and Seaborn
- Scikit-learn
- FastAPI
- Pydantic
- Uvicorn
- Pytest
- Joblib

## Machine Learning Model

**Algorithm:** Random Forest Regressor

**Best Hyperparameters:**
- n_estimators: 200
- max_depth: 20
- min_samples_split: 2
- min_samples_leaf: 1

## Exploratory Data Analysis (EDA)

### 1. Feature Distributions
Visualizes the distribution of numerical features in the California Housing dataset.

![Feature Distributions](images/hist.png)

### 2. Correlation Heatmap
Shows the correlation between numerical features and helps identify relationships between variables.

![Correlation Heatmap](images/heatmap.png)

### 3. Outlier Analysis
Uses boxplots to visualize the spread of numerical features and identify potential outliers.

![Outlier Analysis](images/boxplot.png)

## Model Performance

| Metric | Test Result |
|---|---:|
| MAE | 0.3271 (~$32,710) |
| RMSE | 0.5046 (~$50,460) |
| R² Score | 0.8057 |

The target variable is measured in units of $100,000. The API converts predictions into USD.

**Note:** Predictions represent estimated median house values for California census block groups, not exact individual property sale prices.

## Project Structure


```text
House-Price-Prediction/
|
|-- images/
|   |-- boxplot.png
|   |-- heatmap.png
|   |-- hist.png
|
|-- src/
|   |-- data_loader.py
|   |-- eda.py
|   |-- preprocessing.py
|   |-- model_training.py
|   |-- test_saved_model.py
|
|-- main.py
|-- create_project_structure.py
|-- verify_environment.py
|-- test_pydantic.py
|-- requirements.txt
|-- scatter.png
|-- README.md
|-- .gitignore

```


## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd House-Price-Prediction
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the API

```bash
python -m uvicorn main:app --reload
```

API base URL:

```text
http://127.0.0.1:8000
```

Swagger documentation:

```text
http://127.0.0.1:8000/docs
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Health check |
| POST | `/predict` | Predict house value |

## Prediction Example

### Request

```json
{
  "MedInc": 8.5,
  "HouseAge": 25.0,
  "AveRooms": 6.2,
  "AveBedrms": 1.1,
  "Population": 1200.0,
  "AveOccup": 3.0,
  "Latitude": 37.5,
  "Longitude": -122.0
}
```

### Response

```json
{
  "predicted_price": 434342.26,
  "currency": "USD"
}
```

## Testing

Run automated tests:

```bash
python -m pytest -v
```

## Key Features

- Exploratory Data Analysis
- Data preprocessing and ML pipelines
- Random Forest model training
- Hyperparameter optimization
- Model evaluation
- FastAPI REST API
- Pydantic input validation
- Automated testing
- Health-check endpoint

## Future Improvements

- Deploy the API to a cloud platform
- Add comprehensive API tests
- Implement structured logging
- Add prediction monitoring
- Integrate Docker
- Implement CI/CD using GitHub Actions

## Author

Jayaraj Potala

GitHub: https://github.com/imjay0711-dotcom

LinkedIn: https://www.linkedin.com/in/jayaraj-potala/
