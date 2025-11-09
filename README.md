# 🌱 Plant Care Assistant

An AI-powered plant health analysis and care recommendation system built with Machine Learning and a modern web interface.

## Features

- **AI-Powered Health Analysis**: Uses Random Forest machine learning model to predict plant health scores (1-5)
- **Comprehensive Plant Data Input**: Supports multiple plant types, environmental conditions, and care parameters
- **Smart Recommendations**: Provides personalized care recommendations based on plant conditions
- **Modern Web Interface**: Beautiful, responsive HTML/CSS frontend with real-time predictions
- **Robust Error Handling**: Includes fallback rule-based predictions when ML model fails

## Supported Plant Types

- Aloe vera
- Ficus lyrata (Fiddle Leaf Fig)
- Monstera deliciosa
- Sansevieria cylindrica (Snake Plant)
- Spathiphyllum wallisii (Peace Lily)
- Epipremnum aureum (Golden Pothos)
- Philodendron hederaceum
- Zamioculcas zamiifolia (ZZ Plant)

## Installation

1. **Clone or download the project files**

2. **Install required Python packages:**
   ```bash
   pip install pandas numpy scikit-learn flask joblib
   ```

3. **Train the ML model:**
   ```bash
   python final_plant_care_ml.py
   ```

4. **Run the web application:**
   ```bash
   python app.py
   ```

5. **Open your browser and go to:**
   ```
   http://localhost:5000
   ```

## Usage

### Web Interface

1. Fill out the plant information form with:
   - Plant type and physical characteristics
   - Watering schedule and amounts
   - Environmental conditions (temperature, humidity, light)
   - Soil and fertilizer information
   - Pest presence and severity

2. Click "Analyze Plant Health" to get:
   - Health score (1-5 scale)
   - Health status (Poor to Excellent)
   - Confidence percentage
   - Personalized care recommendations

### Command Line Demo

Run the demo script to see sample predictions:
```bash
python demo.py
```

## Model Performance

- **Algorithm**: Random Forest Classifier with 500 trees
- **Features**: 21 engineered features including environmental conditions, care parameters, and health indicators
- **Training Data**: 421 plant health records
- **Current Accuracy**: ~28% (Note: This reflects the complexity and variability in plant health prediction)

## Model Features

The ML model considers:

### Input Features
- Plant physical characteristics (height, leaf count, new growth)
- Watering patterns (amount, frequency)
- Environmental conditions (temperature, humidity, light exposure)
- Soil conditions (moisture, type)
- Fertilizer usage (type, amount)
- Pest presence and severity

### Engineered Features
- Watering per day ratio
- Growth rate relative to plant size
- Leaf density
- Optimal condition indicators

### Health Score Scale
- **1**: Poor - Immediate attention needed
- **2**: Fair - Requires monitoring and care adjustments
- **3**: Good - Generally healthy with minor issues
- **4**: Very Good - Thriving with optimal care
- **5**: Excellent - Perfect health condition

## File Structure

```
plant-care-assistant/
├── Indoor_Plant_Health_and_Growth_Factors.csv  # Training dataset
├── final_plant_care_ml.py                      # Main ML model
├── app.py                                      # Flask web application
├── demo.py                                     # Demo script
├── requirements.txt                            # Python dependencies
├── templates/
│   └── index.html                             # Web interface
├── plant_health_model.pkl                     # Trained model (generated)
├── scaler.pkl                                 # Feature scaler (generated)
├── encoders.pkl                               # Label encoders (generated)
└── README.md                                  # This file
```

## API Usage

The Flask app provides a REST API endpoint:

**POST /predict**
```json
{
  "plant_type": "Aloe vera",
  "height": 25.0,
  "leaf_count": 30,
  "new_growth": 5,
  "watering_amount": 200.0,
  "watering_frequency": 7,
  "sunlight": "3h direct morning sun",
  "temperature": 22.0,
  "humidity": 45.0,
  "fertilizer": "Organic",
  "fertilizer_amount": 50.0,
  "pest": "None",
  "pest_severity": "None",
  "soil_moisture": 45.0,
  "soil": "Sandy"
}
```

**Response:**
```json
{
  "health_score": 4,
  "health_status": "Very Good",
  "confidence": 85.2,
  "recommendations": [
    "Plant is healthy!"
  ]
}
```

## Troubleshooting

### Common Issues

1. **Model files not found**: Run `python final_plant_care_ml.py` to train the model first
2. **Import errors**: Install required packages with `pip install -r requirements.txt`
3. **Encoding errors**: The system handles Unicode issues automatically with fallback text

### Fallback System

If the ML model fails, the system uses rule-based predictions based on:
- Pest presence and severity
- Soil moisture levels
- Temperature ranges
- Humidity levels
- Growth indicators

## Future Improvements

- Collect more diverse training data to improve model accuracy
- Add image recognition for visual plant health assessment
- Implement time-series analysis for tracking plant health over time
- Add more plant species support
- Include seasonal care recommendations

## Contributing

Feel free to contribute by:
- Adding more plant species data
- Improving the ML model accuracy
- Enhancing the web interface
- Adding new features

## License

This project is open source and available under the MIT License.