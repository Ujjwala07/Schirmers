import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
import pickle

def generate_synthetic_data(n_samples=300):
    """Generate synthetic dataset for Schirmer's test prediction"""
    np.random.seed(42)
    
    data = {}
    
    data['age'] = np.random.randint(18, 80, n_samples)
    data['gender'] = np.random.choice([0, 1], n_samples)
    data['digital_device_hours'] = np.random.uniform(0, 16, n_samples)
    data['screen_time_continuous'] = np.random.uniform(0, 8, n_samples)
    data['breaks_frequency'] = np.random.choice([0, 1, 2, 3], n_samples)
    data['distance_from_screen'] = np.random.uniform(20, 80, n_samples)
    data['lighting_condition'] = np.random.choice([0, 1, 2], n_samples)
    data['blink_rate'] = np.random.uniform(5, 20, n_samples)
    data['eye_strain'] = np.random.choice([0, 1], n_samples)
    data['redness'] = np.random.choice([0, 1], n_samples)
    data['burning_sensation'] = np.random.choice([0, 1], n_samples)
    data['itching'] = np.random.choice([0, 1], n_samples)
    data['watery_eyes'] = np.random.choice([0, 1], n_samples)
    data['blurred_vision'] = np.random.choice([0, 1], n_samples)
    data['light_sensitivity'] = np.random.choice([0, 1], n_samples)
    data['contact_lens_use'] = np.random.choice([0, 1], n_samples)
    data['medication_use'] = np.random.choice([0, 1], n_samples)
    data['air_conditioning_exposure'] = np.random.choice([0, 1, 2], n_samples)
    data['outdoor_activity'] = np.random.uniform(0, 5, n_samples)
    data['smoking'] = np.random.choice([0, 1], n_samples)
    data['caffeine_intake'] = np.random.uniform(0, 6, n_samples)
    data['sleep_hours'] = np.random.uniform(4, 10, n_samples)
    data['hydration_level'] = np.random.uniform(1, 4, n_samples)
    
    df = pd.DataFrame(data)
    
    schirmer_test1_left = (
        15 + 
        df['age'] * -0.1 +
        df['digital_device_hours'] * -0.8 +
        df['screen_time_continuous'] * -0.5 +
        df['breaks_frequency'] * 1.2 +
        df['eye_strain'] * -3 +
        df['redness'] * -2 +
        df['burning_sensation'] * -2.5 +
        df['sleep_hours'] * 0.8 +
        df['hydration_level'] * 1.5 +
        np.random.normal(0, 2, n_samples)
    )
    
    schirmer_test1_right = schirmer_test1_left + np.random.normal(0, 1.5, n_samples)
    
    schirmer_test2_left = schirmer_test1_left * 0.9 + np.random.normal(0, 1.5, n_samples)
    schirmer_test2_right = schirmer_test1_right * 0.9 + np.random.normal(0, 1.5, n_samples)
    
    schirmer_test1_left = np.clip(schirmer_test1_left, 0, 35)
    schirmer_test1_right = np.clip(schirmer_test1_right, 0, 35)
    schirmer_test2_left = np.clip(schirmer_test2_left, 0, 35)
    schirmer_test2_right = np.clip(schirmer_test2_right, 0, 35)
    
    df['schirmer_test1_left'] = schirmer_test1_left
    df['schirmer_test1_right'] = schirmer_test1_right
    df['schirmer_test2_left'] = schirmer_test2_left
    df['schirmer_test2_right'] = schirmer_test2_right
    
    return df

def train_model():
    """Train Random Forest model for Schirmer's test prediction"""
    print("Generating synthetic dataset...")
    df = generate_synthetic_data(300)
    
    feature_columns = [col for col in df.columns if not col.startswith('schirmer')]
    target_columns = ['schirmer_test1_left', 'schirmer_test1_right', 
                     'schirmer_test2_left', 'schirmer_test2_right']
    
    X = df[feature_columns]
    y = df[target_columns]
    
    print("Training Random Forest model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    multi_output_model = MultiOutputRegressor(rf_model)
    multi_output_model.fit(X_train, y_train)
    
    train_score = multi_output_model.score(X_train, y_train)
    test_score = multi_output_model.score(X_test, y_test)
    
    print(f"Training Score: {train_score:.4f}")
    print(f"Testing Score: {test_score:.4f}")
    
    model_data = {
        'model': multi_output_model,
        'feature_columns': feature_columns,
        'target_columns': target_columns
    }
    
    with open('schirmer_model.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("Model saved successfully as 'schirmer_model.pkl'")
    return multi_output_model, feature_columns

if __name__ == "__main__":
    train_model()
