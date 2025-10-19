from flask import Flask, render_template, request, redirect, url_for
import pickle
import numpy as np
import os

app = Flask(__name__)
app.secret_key = os.environ.get('SESSION_SECRET', 'dev-secret-key-change-in-production')

model_data = None

def load_model():
    """Load the trained model"""
    global model_data
    try:
        with open('schirmer_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        print("Model loaded successfully!")
    except FileNotFoundError:
        print("Model file not found. Please run train_model.py first.")
        model_data = None

@app.route('/')
def home():
    """Render the home page with the form"""
    return render_template('miniproject.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Process form data and make predictions"""
    if model_data is None:
        return "Model not loaded. Please train the model first.", 500
    
    try:
        age = int(request.form.get('age', 35))
        gender = int(request.form.get('gender', 0))
        digital_device_hours = float(request.form.get('digital_device_hours', 8))
        screen_time_continuous = float(request.form.get('screen_time_continuous', 2))
        breaks_frequency = int(request.form.get('breaks_frequency', 1))
        distance_from_screen = float(request.form.get('distance_from_screen', 50))
        lighting_condition = int(request.form.get('lighting_condition', 1))
        blink_rate = float(request.form.get('blink_rate', 12))
        eye_strain = int(request.form.get('eye_strain', 0))
        redness = int(request.form.get('redness', 0))
        burning_sensation = int(request.form.get('burning_sensation', 0))
        itching = int(request.form.get('itching', 0))
        watery_eyes = int(request.form.get('watery_eyes', 0))
        blurred_vision = int(request.form.get('blurred_vision', 0))
        light_sensitivity = int(request.form.get('light_sensitivity', 0))
        contact_lens_use = int(request.form.get('contact_lens_use', 0))
        medication_use = int(request.form.get('medication_use', 0))
        air_conditioning_exposure = int(request.form.get('air_conditioning_exposure', 1))
        outdoor_activity = float(request.form.get('outdoor_activity', 1))
        smoking = int(request.form.get('smoking', 0))
        caffeine_intake = float(request.form.get('caffeine_intake', 2))
        sleep_hours = float(request.form.get('sleep_hours', 7))
        hydration_level = float(request.form.get('hydration_level', 2))
        
        input_data = np.array([[
            age, gender, digital_device_hours, screen_time_continuous,
            breaks_frequency, distance_from_screen, lighting_condition,
            blink_rate, eye_strain, redness, burning_sensation, itching,
            watery_eyes, blurred_vision, light_sensitivity, contact_lens_use,
            medication_use, air_conditioning_exposure, outdoor_activity,
            smoking, caffeine_intake, sleep_hours, hydration_level
        ]])
        
        predictions = model_data['model'].predict(input_data)[0]
        
        result = {
            'schirmer_test1_left': round(predictions[0], 2),
            'schirmer_test1_right': round(predictions[1], 2),
            'schirmer_test2_left': round(predictions[2], 2),
            'schirmer_test2_right': round(predictions[3], 2)
        }
        
        avg_value = np.mean(predictions)
        if avg_value >= 10:
            result['status'] = 'healthy'
            result['message'] = "Hurray! You are not prone to dry eye syndrome. But please take care."
        else:
            result['status'] = 'warning'
            result['message'] = "Warning! Your eyes may be prone to dryness. Please consult an ophthalmologist."
        
        return render_template('result.html', result=result)
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return f"Error processing your request: {str(e)}", 500

@app.route('/cancel', methods=['POST'])
def cancel():
    """Handle cancel button"""
    return redirect(url_for('home'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Handle user login"""
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        return redirect(url_for('profile'))
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Handle user signup"""
    if request.method == 'POST':
        fullname = request.form.get('fullname')
        email = request.form.get('email')
        phone = request.form.get('phone')
        return redirect(url_for('profile'))
    return render_template('signup.html')

@app.route('/profile')
def profile():
    """Display user profile"""
    return render_template('profile.html')

@app.route('/about')
def about():
    """Display about us page"""
    return render_template('about.html')

@app.route('/contact', methods=['GET', 'POST'])
def contact():
    """Handle contact form"""
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        message = request.form.get('message')
        return redirect(url_for('home'))
    return render_template('contact.html')

if __name__ == '__main__':
    load_model()
    app.run(host='0.0.0.0', port=5000, debug=True)
