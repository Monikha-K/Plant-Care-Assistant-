from predict import predict_plant_health, get_care_recommendations
import json

def demo_prediction():
    # Sample plant data for demonstration
    sample_plants = [
        {
            'name': 'Healthy Aloe Vera',
            'data': {
                'plant_type': 'Aloe vera',
                'height': 25.0,
                'leaf_count': 30,
                'new_growth': 5,
                'watering_amount': 200.0,
                'watering_frequency': 7,
                'sunlight': '3h direct morning sun',
                'temperature': 22.0,
                'humidity': 45.0,
                'fertilizer': 'Organic',
                'fertilizer_amount': 50.0,
                'pest': 'None',
                'pest_severity': 'None',
                'soil_moisture': 45.0,
                'soil': 'Sandy'
            }
        },
        {
            'name': 'Stressed Monstera',
            'data': {
                'plant_type': 'Monstera deliciosa',
                'height': 15.0,
                'leaf_count': 8,
                'new_growth': 1,
                'watering_amount': 100.0,
                'watering_frequency': 10,
                'sunlight': 'Low light corner',
                'temperature': 16.0,
                'humidity': 30.0,
                'fertilizer': 'None',
                'fertilizer_amount': 0.0,
                'pest': 'Spider mites',
                'pest_severity': 'High',
                'soil_moisture': 20.0,
                'soil': 'Clay'
            }
        }
    ]
    
    print("Plant Care Assistant - Demo Predictions")
    print("=" * 50)
    
    for plant in sample_plants:
        print(f"\n{plant['name']}:")
        print("-" * 30)
        
        try:
            health_score, probability = predict_plant_health(plant['data'])
            recommendations = get_care_recommendations(plant['data'], health_score)
            
            health_status = {1: "Poor", 2: "Fair", 3: "Good", 4: "Very Good", 5: "Excellent"}
            
            print(f"Health Score: {health_score}/5 ({health_status[health_score]})")
            print(f"Confidence: {max(probability)*100:.1f}%")
            print("Recommendations:")
            for i, rec in enumerate(recommendations, 1):
                print(f"  {i}. {rec}")
                
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    demo_prediction()