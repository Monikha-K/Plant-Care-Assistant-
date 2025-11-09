import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_100_plants_model():
    # Load expanded dataset
    df = pd.read_csv('Expanded_Plant_Dataset.csv')
    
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
    
    # Train model
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"100-Plant Model Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Total plants supported: {df['Plant_ID'].nunique()}")
    
    # Save model
    joblib.dump(model, 'plant_health_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    
    # Save encoders
    encoders = {
        'plant': le_plant,
        'sunlight': le_sunlight,
        'fertilizer': le_fertilizer,
        'pest': le_pest,
        'soil': le_soil,
        'pest_severity_map': pest_severity_map
    }
    joblib.dump(encoders, 'encoders.pkl')
    
    # Get plant list for HTML
    plant_list = sorted(df['Plant_ID'].unique())
    return plant_list, accuracy

if __name__ == "__main__":
    plants, acc = train_100_plants_model()
    print(f"\nFirst 10 plants: {plants[:10]}")
    print(f"Total plants: {len(plants)}")