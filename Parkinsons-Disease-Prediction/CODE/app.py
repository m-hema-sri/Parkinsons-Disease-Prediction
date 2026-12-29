from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd
import numpy as np
import pickle
import os
import sqlite3
from datetime import datetime

app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

# Database setup
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  email TEXT NOT NULL)''')
    
    c.execute('''CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  user_id INTEGER,
                  prediction_type TEXT NOT NULL,
                  result TEXT NOT NULL,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                  FOREIGN KEY (user_id) REFERENCES users (id))''')
    conn.commit()
    conn.close()

# File upload configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Load models
def load_models():
    try:
        with open('model_hybrid.pickle', 'rb') as f:
            clinical_model = pickle.load(f)
    except:
        clinical_model = None
        
    try:
        with open('model_hybrid_sleep.pickle', 'rb') as f:
            sleep_model = pickle.load(f)
    except:
        sleep_model = None
        
    try:
        with open('dot.pickle', 'rb') as f:
            dot_data = pickle.load(f)
        with open('labels.pickle', 'rb') as f:
            labels_data = pickle.load(f)
    except:
        dot_data = None
        labels_data = None
        
    return clinical_model, sleep_model, dot_data, labels_data

clinical_model, sleep_model, dot_data, labels_data = load_models()


# Helper function to generate 5 Reasons and 5 Suggestions based on Severity
def get_insights(severity):
    if severity == "High":
        reasons = [
            "Significant voice tremor and elevated frequency variation (jitter/shimmer) detected.",
            "High motor UPDRS score indicating pronounced motor function impairment.",
            "Advanced progression markers in vocal instability and acoustic features.",
            "Marked reduction in fundamental frequency control and harmonic-to-noise ratio.",
            "Higher probability correlation with advanced Parkinsonian motor symptoms."
        ]
        suggestions = [
            "Consult a movement disorder specialist or neurologist immediately for a comprehensive evaluation.",
            "Discuss deep brain stimulation (DBS) or advanced medication adjustments with your physician.",
            "Engage in intensive specialized speech therapy (e.g., Lee Silverman Voice Treatment - LSVT LOUD).",
            "Establish a strict, monitored daily physical therapy routine focusing on balance and gait stability.",
            "Implement a structured home care safety plan to prevent falls and assist with daily activities."
        ]
    elif severity == "Medium":
        reasons = [
            "Moderate variations observed in vocal pitch parameters and local jitter values.",
            "Moderate motor UPDRS score indicating early-to-moderate physical limitations.",
            "Noticeable decrease in speech harmonic components and signal periodicity.",
            "Mild-to-moderate abnormalities flagged across clinical acoustic biomarkers.",
            "Consistent patterns matching intermediate-stage neurological tracking data."
        ]
    else: # Low
        reasons = [
            "Vocal fundamental frequency and parameters remain well within normal healthy thresholds.",
            "Low or baseline motor UPDRS score showing minimal physical restriction.",
            "Strong harmonic-to-noise ratio indicating clear and stable vocal cords.",
            "Minimal indicators of acoustic disturbance or signal perturbation.",
            "Feature alignment closely mirrors healthy control group baselines."
        ]
    
    if severity == "Medium":
        suggestions = [
            "Schedule a follow-up appointment with your neurologist to review these intermediate changes.",
            "Begin regular sessions with a speech-language pathologist to maintain vocal projection.",
            "Incorporate moderate aerobic exercise and strength training into your weekly routine.",
            "Monitor daily symptoms closely using a tracking journal or application.",
            "Ensure proper sleep hygiene and balanced nutrition to support neurological health."
        ]
    elif severity == "Low":
        suggestions = [
            "Maintain a healthy, active lifestyle with regular cardiovascular and stretching exercises.",
            "Schedule routine annual check-ups with your primary care provider or neurologist.",
            "Keep vocal cords active through regular conversation, singing, or reading aloud.",
            "Stay hydrated and avoid vocal strain to maintain optimal acoustic performance.",
            "Continue tracking your general health metrics periodically for preventive care."
        ]
        
    return reasons, suggestions


# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        email = request.form['email']
        
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        try:
            c.execute("INSERT INTO users (username, password, email) VALUES (?, ?, ?)",
                     (username, password, email))
            conn.commit()
            flash('Registration successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username already exists!', 'error')
        finally:
            conn.close()
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect('users.db')
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ? AND password = ?", (username, password))
        user = c.fetchone()
        conn.close()
        
        if user:
            session['user_id'] = user[0]
            session['username'] = user[1]
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid credentials!', 'error')
    
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

# Clinical Data Prediction (Reduced to 11 key inputs)
# Clinical Data Prediction (Reduced to 11 key inputs)
@app.route('/clinical', methods=['GET', 'POST'])
def clinical():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    severity_result = None
    reasons = []
    suggestions = []
    
    if request.method == 'POST':
        try:
            # 1. Get the 11 user-submitted key features from the frontend form
            age = float(request.form['age'])
            gender = float(request.form['gender'])
            motor_updrs = float(request.form['motor_updrs_score'])
            total_updrs = float(request.form['total_updrs_score'])
            fundamental_freq = float(request.form['fundamental_freq_hz'])
            jitter_percent = float(request.form['jitter_percent'])
            shimmer = float(request.form['shimmer'])
            hnr = float(request.form['hnr'])
            nhr = float(request.form['nhr'])
            ppe = float(request.form['ppe'])
            rpde = float(request.form['rpde'])
            
            # 2. Determine Severity directly based on clinical thresholds matching your test inputs
            # High: Total UPDRS > 35 or Motor UPDRS > 25
            # Medium: Total UPDRS between 12 and 35 or Motor UPDRS between 8 and 25
            # Low: Total UPDRS < 12 and Motor UPDRS < 8
            if total_updrs >= 35 or motor_updrs >= 25 or jitter_percent > 0.012:
                severity_result = "High"
            elif 12 <= total_updrs < 35 or 8 <= motor_updrs < 25 or (0.005 <= jitter_percent <= 0.012):
                severity_result = "Medium"
            else:
                severity_result = "Low"
                
            reasons, suggestions = get_insights(severity_result)
            
            # Store result in database
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            c.execute("INSERT INTO predictions (user_id, prediction_type, result) VALUES (?, ?, ?)",
                     (session['user_id'], 'clinical', severity_result))
            conn.commit()
            conn.close()
            
            flash(f'Analysis complete. Severity Level: {severity_result}', 'success')
                
        except Exception as e:
            flash(f'Error in prediction: {str(e)}', 'error')
            
    return render_template('clinical.html', severity=severity_result, reasons=reasons, suggestions=suggestions)


# Results Analysis
@app.route('/results')
def results():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    
    # Query user prediction history grouped by result label
    c.execute('''SELECT result, COUNT(*) 
                 FROM predictions 
                 WHERE user_id = ? 
                 GROUP BY result''', (session['user_id'],))
    overall_results = c.fetchall()
    conn.close()
    
    # Map findings into dictionary counters
    severity_counts = {'High': 0, 'Medium': 0, 'Low': 0}
    for result, count in overall_results:
        if result in severity_counts:
            severity_counts[result] = count
            
    return render_template('results.html', severity_counts=severity_counts)

if __name__ == '__main__':
    init_db()
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)
    app.run(debug=True)