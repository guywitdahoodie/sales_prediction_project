"""
Flask Backend API for Sales Prediction
Provides REST API endpoint for predicting sales category.
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend

# Global variables for model and preprocessing objects
model = None
scaler = None
encoders = None
feature_names = None


def load_model_components():
    """
    Load trained model, scaler, encoders, and feature names.
    """
    global model, scaler, encoders, feature_names
    
    # Get absolute path to model directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    model_dir = os.path.join(project_dir, 'model')
    
    try:
        # Load model
        model_path = os.path.join(model_dir, 'trained_model.pkl')
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}. Please train the model first.")
        model = joblib.load(model_path)
        print(f"[OK] Model loaded from {model_path}")
        
        # Load scaler
        scaler_path = os.path.join(model_dir, 'scaler.pkl')
        scaler = joblib.load(scaler_path)
        print(f"[OK] Scaler loaded from {scaler_path}")
        
        # Load encoders
        encoders_path = os.path.join(model_dir, 'encoders.pkl')
        encoders = joblib.load(encoders_path)
        print(f"[OK] Encoders loaded from {encoders_path}")
        
        # Load feature names
        feature_names_path = os.path.join(model_dir, 'feature_names.json')
        with open(feature_names_path, 'r') as f:
            feature_names = json.load(f)
        print(f"[OK] Feature names loaded from {feature_names_path}")
        print(f"   Features: {feature_names}")
        
    except Exception as e:
        print(f"[ERROR] Error loading model components: {str(e)}")
        raise


def preprocess_input(input_data):
    """
    Preprocess input data for prediction.
    
    Args:
        input_data: Dictionary with input features
        
    Returns:
        numpy array: Preprocessed feature array
    """
    global scaler, encoders, feature_names
    
    # Create DataFrame from input
    df = pd.DataFrame([input_data])
    
    # Identify which columns are categorical (have encoders) vs numerical
    categorical_cols = list(encoders.keys()) if encoders else []
    numerical_cols = [col for col in feature_names if col not in categorical_cols]
    
    # Handle missing columns by filling with defaults
    for col in feature_names:
        if col not in df.columns:
            # Try to infer type from encoders
            if col in encoders:
                # Categorical - use first class
                df[col] = encoders[col].classes_[0]
            else:
                # Numerical - use 0
                df[col] = 0.0
    
    # Ensure correct order of columns
    df = df[feature_names]
    
    # Encode categorical features first
    for col in categorical_cols:
        if col in encoders and col in df.columns:
            # Handle unseen categories
            try:
                df[col] = encoders[col].transform(df[col].astype(str))
            except ValueError:
                # If category not seen during training, use first encoded value (0)
                df[col] = 0
    
    # Convert categorical columns to numeric after encoding
    for col in categorical_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # Scale numerical features
    df_scaled = df.copy()
    if len(numerical_cols) > 0:
        # Only scale columns that are actually numerical
        numerical_cols_to_scale = [col for col in numerical_cols if col in df_scaled.columns]
        if len(numerical_cols_to_scale) > 0:
            df_scaled[numerical_cols_to_scale] = scaler.transform(df[numerical_cols_to_scale])
    
    return df_scaled.values


@app.route('/')
def home():
    """Home endpoint."""
    return jsonify({
        "message": "Sales Prediction API",
        "endpoints": {
            "/predict": "POST - Predict sales category",
            "/health": "GET - Health check"
        }
    })


@app.route('/health')
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict sales category endpoint.
    
    Expected JSON input:
    {
        "price": 1200,
        "discount": 10,
        "advertising_spend": 5000,
        "season": "Summer",
        ...
    }
    
    Returns:
    {
        "predicted_sales_category": "High",
        "confidence": 0.85,
        "probabilities": {
            "Low": 0.10,
            "Medium": 0.05,
            "High": 0.85
        }
    }
    """
    if model is None:
        return jsonify({
            "error": "Model not loaded. Please train the model first."
        }), 500
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({
                "error": "No input data provided. Please send JSON data."
            }), 400
        
        # Validate required fields (flexible - will use defaults if missing)
        print(f"Received input: {data}")
        
        # Preprocess input
        processed_input = preprocess_input(data)
        
        # Make prediction
        prediction = model.predict(processed_input)[0]
        
        # Get prediction probabilities
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(processed_input)[0]
            classes = model.classes_
            prob_dict = {str(classes[i]): float(probabilities[i]) for i in range(len(classes))}
            confidence = float(max(probabilities))
        else:
            prob_dict = {}
            confidence = 1.0
        
        # Format response
        response = {
            "predicted_sales_category": str(prediction),
            "confidence": round(confidence, 4),
            "probabilities": prob_dict
        }
        
        print(f"[OK] Prediction: {response}")
        
        return jsonify(response)
        
    except KeyError as e:
        return jsonify({
            "error": f"Missing required field: {str(e)}"
        }), 400
    except Exception as e:
        return jsonify({
            "error": f"Prediction error: {str(e)}"
        }), 500


if __name__ == '__main__':
    print("=" * 60)
    print("Starting Sales Prediction API Server")
    print("=" * 60)
    
    # Load model components
    try:
        load_model_components()
    except Exception as e:
        print(f"[ERROR] Failed to load model: {str(e)}")
        print("Please run train_model.py first to train and save the model.")
        sys.exit(1)
    
    # Run Flask app
    print("\nServer starting on http://localhost:5000")
    print("   API endpoints:")
    print("   - GET  /health")
    print("   - POST /predict")
    print("\n" + "=" * 60)
    
    app.run(host='0.0.0.0', port=5000, debug=True)

