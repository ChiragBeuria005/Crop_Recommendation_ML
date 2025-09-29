import pandas as pd
import numpy as np
import requests
import re
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# --- CONSTANTS ---
WEATHER_API_KEY = "392b902b80c8ee13c1f26b26b1fd4dcc"
WEATHER_API_URL = "http://api.openweathermap.org/data/2.5/weather"

# Mapping of broad soil types to estimated nutrient levels (N, P, K in kg/ha)
# These are representative values and can be adjusted.
SOIL_NUTRIENT_MAPPING = {
    "LOAMY ALFISOLS": {"N": 80, "P": 40, "K": 40},
    "USTALF/USTOLLS": {"N": 90, "P": 45, "K": 45},
    "LOAMY ALFISOL": {"N": 80, "P": 40, "K": 40}, # Variant
    "VERTISOLS": {"N": 100, "P": 50, "K": 50},
    "VERTIC SOILS": {"N": 95, "P": 48, "K": 48},
    "INCEPTISOLS": {"N": 70, "P": 35, "K": 35},
    "UDUPTS/UDALFS": {"N": 75, "P": 38, "K": 38},
    "ORTHIDS": {"N": 60, "P": 30, "K": 30},
    "ALFISOLS": {"N": 85, "P": 42, "K": 42},
    # Added general types that might appear
    "LOAMY": {"N": 80, "P": 40, "K": 40},
    "SANDY": {"N": 50, "P": 25, "K": 25},
    "CLAY": {"N": 110, "P": 55, "K": 55},
    "BLACK": {"N": 105, "P": 52, "K": 52},
    "RED": {"N": 75, "P": 37, "K": 37},
}

# Ideal nutrient ratios for different crops (example values)
CROP_NUTRIENT_REQUIREMENTS = {
    'rice': {'N': 80, 'P': 40, 'K': 40},
    'maize': {'N': 120, 'P': 60, 'K': 60},
    'chickpea': {'N': 20, 'P': 60, 'K': 20},
    'kidneybeans': {'N': 40, 'P': 60, 'K': 40},
    'pigeonpeas': {'N': 20, 'P': 60, 'K': 20},
    'mothbeans': {'N': 20, 'P': 40, 'K': 20},
    'mungbean': {'N': 20, 'P': 40, 'K': 20},
    'blackgram': {'N': 20, 'P': 40, 'K': 20},
    'lentil': {'N': 20, 'P': 60, 'K': 20},
    'pomegranate': {'N': 100, 'P': 50, 'K': 50},
    'banana': {'N': 120, 'P': 60, 'K': 120},
    'mango': {'N': 80, 'P': 40, 'K': 80},
    'grapes': {'N': 60, 'P': 80, 'K': 100},
    'watermelon': {'N': 100, 'P': 50, 'K': 50},
    'muskmelon': {'N': 100, 'P': 50, 'K': 50},
    'apple': {'N': 60, 'P': 80, 'K': 100},
    'orange': {'N': 100, 'P': 50, 'K': 80},
    'papaya': {'N': 100, 'P': 50, 'K': 100},
    'coconut': {'N': 100, 'P': 50, 'K': 120},
    'cotton': {'N': 120, 'P': 60, 'K': 60},
    'jute': {'N': 80, 'P': 40, 'K': 40},
    'coffee': {'N': 100, 'P': 50, 'K': 80},
}


# ==================================================
#                  PART 1: DATA HANDLING
# ==================================================

def load_and_preprocess_soil_data(filepath="ICRISAT-District Level Data.csv"):
    """Loads and cleans the ICRISAT soil dataset."""
    try:
        # Read the CSV file, specifying UTF-8 encoding
        df = pd.read_csv(filepath, encoding='utf-8')
        # Clean column names by stripping whitespace
        df.columns = df.columns.str.strip()
        
        # Strip whitespace from the data in relevant string columns for reliable matching
        if "Dist Name" in df.columns:
            df["Dist Name"] = df["Dist Name"].str.strip()
        if "State Name" in df.columns:
            df["State Name"] = df["State Name"].str.strip()

        # Handle potential empty strings or NaNs in soil type column
        if "SOIL TYPE PERCENT (Percent)" in df.columns:
            df["SOIL TYPE PERCENT (Percent)"] = df["SOIL TYPE PERCENT (Percent)"].fillna("UNKNOWN")
        return df
    except FileNotFoundError:
        print(f"Error: The file {filepath} was not found.")
        return None
    except Exception as e:
        print(f"An error occurred while loading soil data: {e}")
        return None

def get_soil_nutrients(district, state, soil_data_df):
    """
    Fetches and calculates weighted average soil nutrient data for a given district and state.
    """
    try:
        # Find the row for the specified district and state (case-insensitive)
        soil_info = soil_data_df[
            (soil_data_df["Dist Name"].str.lower() == district.lower()) &
            (soil_data_df["State Name"].str.lower() == state.lower())
        ]

        if soil_info.empty:
            return None

        soil_type_str = soil_info["SOIL TYPE PERCENT (Percent)"].iloc[0]

        total_n, total_p, total_k, total_weight = 0, 0, 0, 0

        # Parse soil types like "LOAMY ALFISOLS - 60% ; USTALF/USTOLLS - 40%"
        soil_components = [s.strip() for s in soil_type_str.split(';')]

        for component in soil_components:
            parts = component.split('-')
            if len(parts) < 2:
                soil_name_part = parts[0].strip()
                percentage = 100 # Assume 100% if not specified
            else:
                soil_name_part = '-'.join(parts[:-1]).strip()
                percentage_str = parts[-1].strip()
                # Use regex to find all digits for percentage
                percentage_match = re.findall(r'\d+', percentage_str)
                if percentage_match:
                    percentage = int(percentage_match[0])
                else:
                    continue # Skip if no percentage is found

            matched_soil = None
            for soil_key in SOIL_NUTRIENT_MAPPING.keys():
                if soil_key.lower() in soil_name_part.lower():
                    matched_soil = soil_key
                    break
            
            if matched_soil:
                nutrients = SOIL_NUTRIENT_MAPPING[matched_soil]
                weight = percentage / 100.0
                total_n += nutrients["N"] * weight
                total_p += nutrients["P"] * weight
                total_k += nutrients["K"] * weight
                total_weight += weight
            else:
                print(f"Warning: Soil component '{soil_name_part}' not found in nutrient mapping. It will be ignored.")

        if total_weight == 0:
            return None # Could not find any known soil types

        # Return weighted average of nutrients
        return {"N": total_n / total_weight, "P": total_p / total_weight, "K": total_k / total_weight}

    except Exception as e:
        print(f"An error occurred while processing soil data: {e}")
        return None

def get_weather_data(city_name):
    """Fetches current temperature and humidity for a city."""
    params = {
        'q': city_name,
        'appid': WEATHER_API_KEY,
        'units': 'metric'
    }
    try:
        response = requests.get(WEATHER_API_URL, params=params)
        response.raise_for_status()  # Raise an exception for bad status codes
        data = response.json()
        if data.get("main"):
            return {
                "temperature": data["main"]["temp"],
                "humidity": data["main"]["humidity"]
            }
    except requests.exceptions.RequestException as e:
        print(f"Error fetching weather data: {e}")
    return None


# ==================================================
#           PART 2: ML MODEL TRAINING
# ==================================================

def train_crop_prediction_model(filepath="Crop_recommendation.csv"):
    """Trains a RandomForestClassifier model to predict crops."""
    try:
        crop_data = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"Error: The file {filepath} was not found.")
        return None, 0.0

    X = crop_data[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']]
    y = crop_data['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return model, accuracy


# ==================================================
#         PART 3: FERTILIZER RECOMMENDATION
# ==================================================

def recommend_fertilizer(predicted_crop, soil_nutrients):
    """Recommends fertilizer based on crop and soil nutrients."""
    if predicted_crop not in CROP_NUTRIENT_REQUIREMENTS:
        return "Fertilizer requirements for this crop are not available."

    ideal_nutrients = CROP_NUTRIENT_REQUIREMENTS[predicted_crop]
    recommendations = []

    # Nitrogen (N)
    n_diff = ideal_nutrients['N'] - soil_nutrients['N']
    if n_diff > 10:
        recommendations.append("Nitrogen deficiency detected. Consider using Urea or Ammonium Sulphate.")
    
    # Phosphorus (P)
    p_diff = ideal_nutrients['P'] - soil_nutrients['P']
    if p_diff > 10:
        recommendations.append("Phosphorus deficiency detected. Consider using DAP (Di-Ammonium Phosphate) or Single Super Phosphate.")

    # Potassium (K)
    k_diff = ideal_nutrients['K'] - soil_nutrients['K']
    if k_diff > 10:
        recommendations.append("Potassium deficiency detected. Consider using Muriate of Potash (Potassium Chloride).")

    if not recommendations:
        return "Soil nutrient levels seem balanced for this crop. No specific fertilizer recommendation."
    
    return " ".join(recommendations)


# ==================================================
#           PART 4: PREDICTION PIPELINE
# ==================================================

def run_prediction_pipeline(district, state, city, ph, rainfall):
    """
    Executes the full pipeline: data fetching, prediction, and recommendation.
    """
    print(f"\n==================================================")
    print(f"  Analyzing land details for: {city}, {state}")
    print(f"==================================================")

    # Step 1: Get Soil Nutrients
    print(f"Fetching soil data for District: {district}, State: {state}...")
    soil_nutrients = get_soil_nutrients(district, state, soil_data_df)

    if soil_nutrients is None:
        print(f"Error: Could not determine nutrient levels from soil data for District: {district}, State: {state}.")
        print("-" * 50)
        return

    print(f"Estimated Soil Nutrients (N, P, K): {soil_nutrients['N']:.2f}, {soil_nutrients['P']:.2f}, {soil_nutrients['K']:.2f}")

    # Step 2: Get Weather Data
    print(f"Fetching current weather for {city}...")
    weather_data = get_weather_data(city)
    if weather_data is None:
        print("Error: Could not fetch weather data. Aborting.")
        print("-" * 50)
        return
        
    print(f"Current Temperature: {weather_data['temperature']:.2f}°C, Humidity: {weather_data['humidity']:.2f}%")

    # Step 3: Predict Crop
    input_features = pd.DataFrame([[
        soil_nutrients['N'],
        soil_nutrients['P'],
        soil_nutrients['K'],
        weather_data['temperature'],
        weather_data['humidity'],
        ph,
        rainfall
    ]], columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])

    predicted_crop = crop_model.predict(input_features)[0]
    print(f"\n>>> Best Crop to Plant: {predicted_crop.title()}")

    # Step 4: Recommend Fertilizer
    fertilizer_recommendation = recommend_fertilizer(predicted_crop, soil_nutrients)
    print(f">>> Fertilizer Recommendation: {fertilizer_recommendation}")
    print("-" * 50)


# ==================================================
#                  MAIN EXECUTION
# ==================================================

if __name__ == "__main__":
    print("==================================================")
    print("     Crop and Fertilizer Recommendation System")
    print("==================================================")
    
    # Load data and train model once at the start
    print("Loading soil data...")
    soil_data_df = load_and_preprocess_soil_data()
    
    print("Training crop prediction model...")
    crop_model, model_accuracy = train_crop_prediction_model()

    if soil_data_df is None or crop_model is None:
        print("\nCould not initialize the system due to data loading or model training errors.")
    else:
        print(f"Crop prediction model trained with an accuracy of: {model_accuracy:.2%}")

        # --- RUN PREDICTIONS FOR DIFFERENT LOCATIONS ---
        
        # Example 1: Durg, Chhattisgarh
        run_prediction_pipeline(
            district="Durg",
            state="Chhattisgarh",
            city="Durg",
            ph=6.5,
            rainfall=210 
        )
        
        # Example 2: Patna, Bihar
        run_prediction_pipeline(
            district="Patna",
            state="Bihar",
            city="Patna",
            ph=7.2,
            rainfall=150
        )

        # Example 3: Madurai, Tamil Nadu (The one that was causing an error)
        run_prediction_pipeline(
            district="Madurai",
            state="Tamil Nadu",
            city="Madurai",
            ph=6.8,
            rainfall=90
        )

