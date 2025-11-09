import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
from sklearn.preprocessing import label_binarize
from itertools import cycle

def create_plots():
    # Load and preprocess data
    df = pd.read_csv('Expanded_Plant_Dataset.csv')
    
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
    
    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = RandomForestClassifier(n_estimators=300, max_depth=15, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)
    
    # Create plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                xticklabels=['Poor(1)', 'Fair(2)', 'Good(3)', 'Very Good(4)', 'Excellent(5)'],
                yticklabels=['Poor(1)', 'Fair(2)', 'Good(3)', 'Very Good(4)', 'Excellent(5)'])
    ax1.set_title('Confusion Matrix\nPlant Health Prediction', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Predicted Health Score', fontweight='bold')
    ax1.set_ylabel('Actual Health Score', fontweight='bold')
    
    # 2. ROC Curve (Multi-class)
    y_test_bin = label_binarize(y_test, classes=[1, 2, 3, 4, 5])
    n_classes = y_test_bin.shape[1]
    
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])
    
    colors = cycle(['blue', 'red', 'green', 'orange', 'purple'])
    health_labels = ['Poor(1)', 'Fair(2)', 'Good(3)', 'Very Good(4)', 'Excellent(5)']
    
    for i, color, label in zip(range(n_classes), colors, health_labels):
        ax2.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{label} (AUC = {roc_auc[i]:.2f})')
    
    ax2.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    ax2.set_xlim([0.0, 1.0])
    ax2.set_ylim([0.0, 1.05])
    ax2.set_xlabel('False Positive Rate', fontweight='bold')
    ax2.set_ylabel('True Positive Rate', fontweight='bold')
    ax2.set_title('ROC Curves\nMulti-class Plant Health Prediction', fontsize=14, fontweight='bold')
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('plant_health_metrics.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Plots saved as 'plant_health_metrics.png'")
    print(f"Test Accuracy: {(y_pred == y_test).mean():.4f}")

if __name__ == "__main__":
    create_plots()