import joblib
import numpy as np

def safe_encode(encoder, value, default=0):
    try:
        return encoder.transform([value])[0]
    except ValueError:
        return default

def predict_plant_health(plant_data):
    model = joblib.load('plant_health_model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoders = joblib.load('encoders.pkl')
    
    # Encode categorical features
    plant_encoded = safe_encode(encoders['plant'], plant_data['plant_type'], 0)
    sunlight_encoded = safe_encode(encoders['sunlight'], plant_data['sunlight'], 0)
    fertilizer_encoded = safe_encode(encoders['fertilizer'], plant_data['fertilizer'], 0)
    pest_encoded = safe_encode(encoders['pest'], plant_data['pest'], 0)
    soil_encoded = safe_encode(encoders['soil'], plant_data['soil'], 0)
    pest_severity_encoded = encoders['pest_severity_map'].get(plant_data['pest_severity'], 0)
    
    # Calculate derived features
    plant_health_index = (
        (plant_data['new_growth'] / (plant_data['height'] + 1)) * 10 +
        (1 if 30 <= plant_data['soil_moisture'] <= 60 else 0) * 2 +
        (1 if 18 <= plant_data['temperature'] <= 28 else 0) * 2 +
        (1 if 40 <= plant_data['humidity'] <= 70 else 0) * 2
    )
    
    stress_score = (
        (3 if plant_data['pest_severity'] == 'High' else 
         2 if plant_data['pest_severity'] == 'Moderate' else 
         1 if plant_data['pest_severity'] == 'Low' else 0) +
        (2 if plant_data['soil_moisture'] < 20 or plant_data['soil_moisture'] > 70 else 0) +
        (2 if plant_data['temperature'] < 15 or plant_data['temperature'] > 32 else 0)
    )
    
    care_quality = (
        (1 if plant_data['fertilizer'] != 'None' else 0) +
        (1 if plant_data['watering_amount'] / plant_data['watering_frequency'] > 20 else 0) +
        (1 if plant_data['sunlight'] in ['6h full sun', '3h direct morning sun'] else 0)
    )
    
    # Create feature array
    features = np.array([[
        plant_data['height'], plant_data['leaf_count'], plant_data['new_growth'],
        plant_data['watering_amount'], plant_data['watering_frequency'],
        plant_data['temperature'], plant_data['humidity'], plant_data['fertilizer_amount'],
        plant_data['soil_moisture'], plant_encoded, sunlight_encoded, fertilizer_encoded,
        pest_encoded, soil_encoded, pest_severity_encoded, plant_health_index,
        stress_score, care_quality
    ]])
    
    # Scale and predict
    features_scaled = scaler.transform(features)
    prediction = model.predict(features_scaled)[0]
    probability = model.predict_proba(features_scaled)[0]
    
    return prediction, probability

def get_care_recommendations(plant_data, health_score):
    recommendations = []
    
    if plant_data['soil_moisture'] < 30:
        recommendations.append("Increase watering - soil moisture is low")
    elif plant_data['soil_moisture'] > 60:
        recommendations.append("Reduce watering - soil is too wet")
    
    if plant_data['humidity'] < 40:
        recommendations.append("Increase humidity around the plant")
    elif plant_data['humidity'] > 80:
        recommendations.append("Improve air circulation - humidity too high")
    
    if plant_data['temperature'] < 18:
        recommendations.append("Move to warmer location")
    elif plant_data['temperature'] > 30:
        recommendations.append("Move to cooler location")
    
    if plant_data['pest'] != 'None':
        recommendations.append("Treat for pests immediately")
    
    if health_score <= 2:
        recommendations.append("Plant needs immediate attention!")
    elif health_score == 3:
        recommendations.append("Monitor plant closely")
    else:
        recommendations.append("Plant is healthy!")
    
    return recommendations