import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

# Load the trained model and preprocessors
try:
    model = joblib.load('plant_health_model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoders = joblib.load('encoders.pkl')
    
    # Load dataset
    df = pd.read_csv('Expanded_Plant_Dataset.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Health score distribution:\n{df['Health_Score'].value_counts().sort_index()}")
    
    # Check for missing values
    print(f"\nMissing values per column:")
    print(df.isnull().sum())
    
    # Quick feature engineering (simplified)
    df['Watering_Per_Day'] = df['Watering_Amount_ml'] / df['Watering_Frequency_days']
    df['Growth_Rate'] = df['New_Growth_Count'] / (df['Height_cm'] + 1)
    
    # Basic preprocessing without NaN issues
    features = ['Height_cm', 'Leaf_Count', 'New_Growth_Count', 'Watering_Amount_ml', 
               'Watering_Frequency_days', 'Room_Temperature_C', 'Humidity_%', 
               'Fertilizer_Amount_ml', 'Soil_Moisture_%']
    
    X = df[features].fillna(df[features].mean())  # Handle NaN
    y = df['Health_Score']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Test with existing model if possible
    print(f"\nModel type: {type(model)}")
    print(f"Model feature count expected: {model.n_features_in_ if hasattr(model, 'n_features_in_') else 'Unknown'}")
    
except Exception as e:
    print(f"Error loading model: {e}")
    print("Model files may need to be retrained")