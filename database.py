import mysql.connector
from datetime import datetime
import hashlib

class Database:
    def __init__(self):
        self.config = {
            'host': 'localhost',
            'user': 'root',
            'password': 'Akshu1105@Moni1807',
            'database': 'plant_care'
        }
        self.init_db()
    
    def get_connection(self):
        return mysql.connector.connect(**self.config)
    
    def init_db(self):
        try:
            # Create database if not exists
            conn = mysql.connector.connect(
                host=self.config['host'],
                user=self.config['user'],
                password=self.config['password']
            )
            cursor = conn.cursor()
            cursor.execute("CREATE DATABASE IF NOT EXISTS plant_care")
            cursor.close()
            conn.close()
            
            # Create tables
            conn = self.get_connection()
            cursor = conn.cursor()
            
            # Users table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(50) UNIQUE NOT NULL,
                    email VARCHAR(100) UNIQUE NOT NULL,
                    password_hash VARCHAR(64) NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Predictions history table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    user_id INT,
                    plant_type VARCHAR(100),
                    health_score INT,
                    confidence FLOAT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users(id)
                )
            """)
            
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            print(f"Database init error: {e}")
    
    def hash_password(self, password):
        return hashlib.sha256(password.encode()).hexdigest()
    
    def create_user(self, username, email, password):
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            password_hash = self.hash_password(password)
            cursor.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)",
                (username, email, password_hash)
            )
            conn.commit()
            cursor.close()
            conn.close()
            return True
        except:
            return False
    
    def verify_user(self, username, password):
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            password_hash = self.hash_password(password)
            cursor.execute(
                "SELECT id FROM users WHERE username = %s AND password_hash = %s",
                (username, password_hash)
            )
            result = cursor.fetchone()
            cursor.close()
            conn.close()
            return result[0] if result else None
        except:
            return None
    
    def save_prediction(self, user_id, plant_type, health_score, confidence):
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO predictions (user_id, plant_type, health_score, confidence) VALUES (%s, %s, %s, %s)",
                (user_id, plant_type, health_score, confidence)
            )
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            print(f"Save prediction error: {e}")
    
    def get_user_history(self, user_id):
        try:
            conn = self.get_connection()
            cursor = conn.cursor()
            cursor.execute(
                "SELECT plant_type, health_score, confidence, created_at FROM predictions WHERE user_id = %s ORDER BY created_at DESC",
                (user_id,)
            )
            results = cursor.fetchall()
            cursor.close()
            conn.close()
            return results
        except:
            return []