import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def train_and_evaluate():
    # Load dataset
    df = pd.read_csv('Expanded_Plant_Dataset.csv')
    print(f"Dataset shape: {df.shape}")
    
    # Handle missing values
    df['Fertilizer_Type'].fillna('None', inplace=True)
    df['Pest_Presence'].fillna('None', inplace=True) 
    df['Pest_Severity'].fillna('None', inplace=True)
    
    # Feature engineering
    df['Watering_Per_Day'] = df['Watering_Amount_ml'] / df['Watering_Frequency_days']
    df['Growth_Rate'] = df['New_Growth_Count'] / (df['Height_cm'] + 1)
    df['Plant_Health_Index'] = (
        (df['New_Growth_Count'] / (df['Height_cm'] + 1)) * 10 +
        ((df['Soil_Moisture_%'] >= 30) & (df['Soil_Moisture_%'] <= 60)).astype(int) * 2 +
        ((df['Room_Temperature_C'] >= 18) & (df['Room_Temperature_C'] <= 28)).astype(int) * 2 +
        ((df['Humidity_%'] >= 40) & (df['Humidity_%'] <= 70)).astype(int) * 2
    )
    
    # Encode categorical variables
    le_plant = LabelEncoder()
    le_sunlight = LabelEncoder()
    le_fertilizer = LabelEncoder()
    le_pest = LabelEncoder()
    le_soil = LabelEncoder()
    
    df['Plant_ID_encoded'] = le_plant.fit_transform(df['Plant_ID'])
    df['Sunlight_Exposure_encoded'] = le_sunlight.fit_transform(df['Sunlight_Exposure'])
    df['Fertilizer_Type_encoded'] = le_fertilizer.fit_transform(df['Fertilizer_Type'])
    df['Pest_Presence_encoded'] = le_pest.fit_transform(df['Pest_Presence'])
    df['Soil_Type_encoded'] = le_soil.fit_transform(df['Soil_Type'])
    
    pest_severity_map = {'None': 0, 'Low': 1, 'Moderate': 2, 'High': 3}
    df['Pest_Severity_encoded'] = df['Pest_Severity'].map(pest_severity_map)
    
    # Features
    features = [
        'Height_cm', 'Leaf_Count', 'New_Growth_Count', 'Watering_Amount_ml',
        'Watering_Frequency_days', 'Room_Temperature_C', 'Humidity_%',
        'Fertilizer_Amount_ml', 'Soil_Moisture_%', 'Plant_ID_encoded',
        'Sunlight_Exposure_encoded', 'Fertilizer_Type_encoded',
        'Pest_Presence_encoded', 'Soil_Type_encoded', 'Pest_Severity_encoded',
        'Watering_Per_Day', 'Growth_Rate', 'Plant_Health_Index'
    ]
    
    X = df[features]
    y = df['Health_Score']
    
    # Check for any remaining NaN values
    print(f"NaN values in features: {X.isnull().sum().sum()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_train_pred = model.predict(X_train_scaled)
    
    # Calculate accuracies
    test_accuracy = accuracy_score(y_test, y_pred)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    
    print(f"\n=== MODEL PERFORMANCE ===")
    print(f"Training Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print(f"Total plants supported: {df['Plant_ID'].nunique()}")
    print(f"Total samples: {len(df)}")
    
    print(f"\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred))
    
    print(f"\n=== CONFUSION MATRIX ===")
    print(confusion_matrix(y_test, y_pred))
    
    return test_accuracy, train_accuracy

if __name__ == "__main__":
    test_acc, train_acc = train_and_evaluate()