Crop and Fertilizer Recommendation System
Overview
This project is a Python-based machine learning application that recommends the best crop to plant and appropriate fertilizers to use based on soil characteristics and real-time climatic conditions. It leverages a dataset of soil types across various Indian districts and a crop recommendation dataset to train a predictive model. The system integrates with the OpenWeatherMap API to fetch live weather data, providing dynamic and location-specific recommendations.

Features
Intelligent Crop Recommendation: Utilizes a RandomForestClassifier trained on agricultural data to predict the most suitable crop with high accuracy.

Soil Nutrient Analysis: Converts broad soil type descriptions from the ICRISAT dataset into estimated levels of Nitrogen (N), Phosphorus (P), and Potassium (K).

Live Weather Integration: Fetches current temperature and humidity for any specified city using the OpenWeatherMap API to provide up-to-date climatic inputs.

Automated Fertilizer Suggestions: Recommends specific types of fertilizers by comparing the soil's nutrient levels with the ideal requirements of the predicted crop.

Modular and Self-Contained: The entire pipeline, from data processing to prediction, is contained within a single, easy-to-run Python script.

How It Works
The system follows a four-step pipeline:

Data Loading and Preprocessing:

The ICRISAT-District Level Data.csv is loaded to create a lookup table for soil types based on a given district and state. The script then parses complex soil descriptions (e.g., "LOAMY ALFISOLS - 60% ; VERTISOLS - 40%") to calculate a weighted average of N, P, and K values.

The Crop_recommendation.csv dataset is used to train the machine learning model.

Model Training:

A Random Forest model is trained on the Crop_recommendation.csv data. The features include N, P, K levels, temperature, humidity, pH, and rainfall, while the target is the crop label.

Real-time Data Fetching:

For a given location, the script makes an API call to OpenWeatherMap to get the current temperature and humidity.

Prediction and Recommendation:

The estimated soil nutrients, live weather data, and user-provided pH and rainfall values are fed into the trained model to predict the optimal crop.

Based on the predicted crop, the system calculates nutrient deficiencies and suggests appropriate fertilizers.

Datasets Used
Crop_recommendation.csv: Contains ideal N, P, K, temperature, humidity, pH, and rainfall conditions for 22 different crops.

ICRISAT-District Level Data.csv: Provides dominant soil types for various districts across India.

Setup and Installation
Prerequisites:

Python 3.6 or higher.

The pip package installer.

Clone the Repository (if applicable):

git clone <your-repo-url>
cd <your-repo-directory>

Install Dependencies:
Place the pandas, numpy, requests, and scikit-learn libraries into a requirements.txt file and run the following command:

pip install -r requirements.txt

How to Run the Script
File Placement:
Ensure that the crop_recommender.py script and the two data files (Crop_recommendation.csv and ICRISAT-District Level Data.csv) are all in the same directory.

Execute from Terminal:
Open a terminal or command prompt, navigate to the project directory, and run the script:

python crop_recommender.py

Customize Predictions:
To get a recommendation for a different location, open the crop_recommender.py file and modify the parameters inside the run_prediction_pipeline() function calls within the if __name__ == "__main__": block at the bottom of the file.

# Example:
run_prediction_pipeline(
    district="YourDistrict",
    state="YourState",
    city="YourCity",
    ph=7.0,
    rainfall=100
)
