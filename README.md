# Vehicle Price Prediction System

## Objective
Build a system that predicts vehicle prices using vehicle specifications and related information from the dataset.

## Dataset Description
The dataset contains vehicle details with the following columns:
- `name`, `description`, `make`, `model`, `year`, `price` (target), `engine`, `cylinders`, `fuel`, `mileage`, `transmission`, `trim`, `body`, `doors`, `exterior_color`, `interior_color`, `drivetrain`.

## Preprocessing Steps
- **Missing Value Imputation**:
  - Numerical columns are filled using the median value.
  - Categorical columns are filled using the most frequent value.
- **Feature Encoding**:
  - Categorical columns are encoded using scikit-learn's `OneHotEncoder`.
- **Feature Selection**:
  - All columns except `price` are used as input features.
  - `price` is used as the target variable.

## Models Used
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

## Evaluation Metrics
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- R² Score

## How to Train
Install the requirements and run:
```bash
python src/train.py
```

## How to Run Prediction
Run the prediction script using:
```bash
python src/predict.py
```
