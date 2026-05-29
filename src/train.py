import os
import pickle
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess import get_preprocessor

def train_model():
    print("Loading vehicle dataset...")
    dataset_path = os.path.join("dataset", "vehicle_dataset.csv")
    
    # Load dataset
    df = pd.read_csv(dataset_path)
    
    # Print dataset shape
    print(f"Dataset shape: {df.shape}")
    
    # Clean missing target values if any exist
    df = df.dropna(subset=["price"])
    
    # Separate input features and target
    X = df.drop(columns=["price"])
    y = df["price"]
    
    # Identify numerical and categorical columns
    numerical_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    
    print(f"Numerical columns: {numerical_cols}")
    print(f"Categorical columns: {categorical_cols}")
    
    # Split the dataset
    print("Splitting dataset into train and test sets (test_size=0.2, random_state=42)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Get preprocessing pipeline
    preprocessor = get_preprocessor(numerical_cols, categorical_cols)
    print("Preprocessing pipeline initialized successfully.")
    
    # Define regression models to train
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(random_state=42),
        "Gradient Boosting Regressor": GradientBoostingRegressor(random_state=42)
    }
    
    best_r2 = -float("inf")
    best_pipeline = None
    best_model_name = ""
    results = {}
    
    print("\nStarting model training progress...")
    for name, model in models.items():
        print(f"Training {name}...")
        # Create a pipeline combining preprocessor and regressor
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", model)
        ])
        
        # Train model
        pipeline.fit(X_train, y_train)
        
        # Predict on test set
        y_pred = pipeline.predict(X_test)
        
        # Evaluate model
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {"MAE": mae, "MSE": mse, "R2": r2, "pipeline": pipeline}
        
        print(f"--- {name} Evaluation ---")
        print(f"Mean Absolute Error (MAE): {mae:.2f}")
        print(f"Mean Squared Error (MSE): {mse:.2f}")
        print(f"R² Score: {r2:.4f}\n")
        
        # Track the best model based on R2 Score
        if r2 > best_r2:
            best_r2 = r2
            best_pipeline = pipeline
            best_model_name = name
            
    print(f"Best model selected: {best_model_name} with R² score of {best_r2:.4f}")
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    # Save the best model
    model_save_path = os.path.join("models", "vehicle_price_model.pkl")
    with open(model_save_path, "wb") as f:
        pickle.dump(best_pipeline, f)
        
    print(f"Model saved message: Best model successfully saved to {model_save_path}")

if __name__ == "__main__":
    train_model()
