# Schirmer's Test Predictor - Medical Web Application

## Overview

This is a Flask-based web application that predicts Schirmer's test results for dry eye syndrome using machine learning. The application allows users to input 23 different parameters related to their digital device usage, lifestyle habits, and eye symptoms. A Random Forest Regressor model then predicts tear production levels for both eyes across two Schirmer's tests (4 total predictions). The application is designed for Geethanjali Eye Institute and features a professional medical interface with detailed branding and navigation.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Technology Stack**: HTML5 templates with Jinja2 templating, custom CSS styling
- **Design Pattern**: Template-based server-side rendering with Flask
- **Rationale**: Simple, maintainable approach suitable for a form-heavy application without complex client-side interactivity requirements
- **Styling Approach**: Custom CSS with gradient backgrounds, rounded corners, shadows, and responsive design elements. Uses Pacifico font for headings and Arial for body text to match medical institute branding
- **User Flow**: Two-page application - home page with 23-question form → submission → results page with predictions

### Backend Architecture

**Framework**: Flask (Python web framework)
- **Application Structure**: Single `app.py` file with route handlers
- **Key Routes**:
  - `/` (GET): Renders home page with prediction form
  - `/predict` (POST): Processes form data and returns prediction results
- **Session Management**: Flask session with configurable secret key via environment variable
- **Error Handling**: Basic error handling for missing model files and invalid inputs with 500 status codes

### Machine Learning Pipeline

**Model Architecture**: RandomForestRegressor with MultiOutputRegressor wrapper
- **Problem Addressed**: Predicting 4 continuous output values (Schirmer's test results for left/right eyes across 2 tests) from 23 input features
- **Solution**: Multi-output regression using Random Forest algorithm
- **Training Process**: 
  - Synthetic data generation in `train_model.py` (300 samples)
  - Features include demographics, digital device usage, symptoms, and lifestyle factors
  - Model serialized using pickle for persistence
- **Rationale**: Random Forest chosen for robustness with small datasets and ability to handle non-linear relationships between eye health factors
- **Model Loading**: Lazy loading pattern - model loaded into global variable at application startup

**Feature Engineering**: 23 input parameters covering:
- Demographics (age, gender)
- Digital device usage patterns (hours, continuous screen time, breaks, distance)
- Environmental factors (lighting, air conditioning, outdoor activity)
- Physiological factors (blink rate, contact lens use)
- Symptoms (eye strain, redness, burning, itching, watery eyes, blurred vision, light sensitivity)
- Lifestyle (medication, smoking, caffeine, sleep, hydration)

### Data Storage

**Model Persistence**: Pickle-based serialization
- **Storage Location**: `schirmer_model.pkl` file in application root directory
- **Contents**: Trained RandomForestRegressor model object
- **Rationale**: Simple file-based storage suitable for small, static ML models without need for versioning or concurrent access
- **Alternative Considered**: joblib for better performance with numpy arrays, but pickle chosen for broader Python compatibility

**No Database**: Application is stateless with no user data persistence
- **Rationale**: Prediction tool doesn't require storing user inputs or historical predictions
- **Trade-off**: Cannot track usage patterns or provide personalized recommendations, but reduces complexity and privacy concerns

### Static Asset Management

**Structure**: Flask's built-in static file serving
- **CSS**: `/static/css/styles.css` - comprehensive styling for medical institute branding
- **Images**: `/static/images/` directory for logo and visual assets
- **Rationale**: Standard Flask convention, no need for CDN or advanced asset pipeline for this application scale

### Application Configuration

**Environment Variables**:
- `SESSION_SECRET`: Flask session encryption key (defaults to development key)
- **Security Note**: Development secret key hardcoded as fallback; production deployment requires environment variable override

**Replit Deployment Considerations**:
- Application designed to run directly with `python app.py` command
- Dependencies manageable through Replit's package manager
- Model training separate from application runtime (run `train_model.py` once before starting app)

## External Dependencies

### Python Libraries

**Core Framework**:
- `flask`: Web application framework for routing, templating, and request handling

**Machine Learning Stack**:
- `scikit-learn`: Provides RandomForestRegressor and MultiOutputRegressor for prediction model
- `numpy`: Numerical computing for array operations and synthetic data generation
- `pandas`: Data manipulation for training dataset creation (used in `train_model.py`)

**Serialization**:
- `pickle`: Standard library for model persistence (no external dependency)

**No External APIs or Services**: Application is fully self-contained with no third-party API integrations, authentication services, or external data sources. All predictions run locally using the pre-trained model.

### Asset Dependencies

**Fonts**: Google Fonts API
- Pacifico font for decorative headings
- Arial fallback for body text (system font)

**Image Assets** (Expected but not provided in repository):
- `static/images/logo.png`: Geethanjali Eye Institute logo
- `static/images/mini-canva.jpg`: Visual asset for home page carousel section
- **Note**: Application expects these assets but includes placeholder references; actual files need to be added

### Deployment Platform

**Target Environment**: Replit
- Python 3.12 or compatible version
- No database server required
- No containerization needed - runs directly in Replit's Python environment
- Model file must be generated before first run by executing `train_model.py`