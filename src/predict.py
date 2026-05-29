import os
import pickle
import pandas as pd

def predict_sample():
    model_path = os.path.join("models", "vehicle_price_model.pkl")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}. Please run train.py first.")
        return
        
    print(f"Loading saved model from {model_path}...")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
        
    # Hardcoded sample input matching the dataset features (excluding price)
    sample_data = {
        "name": ["2024 Jeep Wagoneer Series II"],
        "description": ["Heated Leather Seats, Nav System, Moonroof, Third Row Seat, 4x4, Turbo Charged Engine, Hitch, ENGINE: 3.0L I6 HURRICANE SO TWIN TUR... Quad Bucket Seats. Series II Carbide trim, Bright White Clearcoat exterior and Global Black interior KEY FEATURES INCLUDELeather Seats, Navigation, 4x4, Power Liftgate, Rear Air OPTION PACKAGESQUICK ORDER PACKAGE 25F CARBIDE Engine: 3.0L I6 Hurricane SO Twin Turbo ESS, Transmission: 8-Speed Automatic (8HP75)"],
        "make": ["Jeep"],
        "model": ["Wagoneer"],
        "year": [2024],
        "engine": ["24V GDI DOHC Twin Turbo"],
        "cylinders": [6],
        "fuel": ["Gasoline"],
        "mileage": [10],
        "transmission": ["8-Speed Automatic"],
        "trim": ["Series II"],
        "body": ["SUV"],
        "doors": [4],
        "exterior_color": ["White"],
        "interior_color": ["Global Black"],
        "drivetrain": ["Four-wheel Drive"]
    }
    
    sample_df = pd.DataFrame(sample_data)
    
    print("\n--- Sample Vehicle Input ---")
    for col, val in sample_data.items():
        print(f"{col}: {val[0]}")
        
    # Run prediction
    prediction = model.predict(sample_df)
    
    print("\n--- Prediction Output ---")
    print(f"Predicted Price: ${prediction[0]:,.2f}")

if __name__ == "__main__":
    predict_sample()
