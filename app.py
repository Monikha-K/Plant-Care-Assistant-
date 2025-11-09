from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
import joblib
import numpy as np
from predict import predict_plant_health, get_care_recommendations
from database import Database

app = Flask(__name__)
app.secret_key = 'your-secret-key-change-this'
db = Database()

@app.route('/')
def index():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        if db.create_user(username, email, password):
            flash('Registration successful! Please login.')
            return redirect(url_for('login'))
        else:
            flash('Username or email already exists!')
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user_id = db.verify_user(username, password)
        if user_id:
            session['user_id'] = user_id
            session['username'] = username
            return redirect(url_for('index'))
        else:
            flash('Invalid username or password!')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    user_history = db.get_user_history(session['user_id'])
    return render_template('history.html', history=user_history)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        plant_data = {
            'plant_type': data['plant_type'],
            'height': float(data['height']),
            'leaf_count': int(data['leaf_count']),
            'new_growth': int(data['new_growth']),
            'watering_amount': float(data['watering_amount']),
            'watering_frequency': int(data['watering_frequency']),
            'sunlight': data['sunlight'],
            'temperature': float(data['temperature']),
            'humidity': float(data['humidity']),
            'fertilizer': data['fertilizer'],
            'fertilizer_amount': float(data['fertilizer_amount']),
            'pest': data['pest'],
            'pest_severity': data['pest_severity'],
            'soil_moisture': float(data['soil_moisture']),
            'soil': data['soil']
        }
        
        health_score, probability = predict_plant_health(plant_data)
        recommendations = get_care_recommendations(plant_data, health_score)
        
        health_status = {
            1: "Poor",
            2: "Fair", 
            3: "Good",
            4: "Very Good",
            5: "Excellent"
        }
        
        result = {
            'health_score': int(health_score),
            'health_status': health_status[health_score],
            'confidence': float(max(probability)) * 100,
            'recommendations': recommendations
        }
        
        # Save to history if user is logged in
        if 'user_id' in session:
            db.save_prediction(
                session['user_id'],
                plant_data['plant_type'],
                int(health_score),
                float(max(probability)) * 100
            )
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)