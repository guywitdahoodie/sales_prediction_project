"""
Sales Prediction ML Model Training Script
This script handles data loading, preprocessing, feature engineering, 
model training, evaluation, and saving.
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import joblib
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_dataset(data_path):
    """
    Load dataset from CSV file.
    
    Args:
        data_path: Path to the CSV file
        
    Returns:
        DataFrame: Loaded dataset
    """
    try:
        df = pd.read_csv(data_path)
        print(f"[OK] Dataset loaded successfully! Shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"[ERROR] Dataset not found at {data_path}")
        print("Please download the dataset and place it in the data/ folder.")
        sys.exit(1)
    except Exception as e:
        print(f"[ERROR] Error loading dataset: {str(e)}")
        sys.exit(1)


def create_sales_category(df, sales_column):
    """
    Create sales category using quantile-based binning.
    
    Mathematical Logic:
    - Low Sales: sales ≤ 33rd percentile
    - Medium Sales: 33rd < sales ≤ 66th percentile
    - High Sales: sales > 66th percentile
    
    Args:
        df: DataFrame with sales data
        sales_column: Name of the sales column
        
    Returns:
        DataFrame: DataFrame with Sales_Category column added
    """
    if sales_column not in df.columns:
        # Try to find sales column automatically
        possible_names = ['Sales', 'sales', 'Historical_Sales', 'historical_sales', 
                         'Total_Sales', 'total_sales', 'Revenue', 'revenue']
        sales_column = None
        for col in possible_names:
            if col in df.columns:
                sales_column = col
                break
        
        if sales_column is None:
            raise ValueError("Sales column not found. Please ensure dataset has a sales column.")
    
    # Calculate quantiles
    q33 = df[sales_column].quantile(0.33)
    q66 = df[sales_column].quantile(0.66)
    
    print(f"\nSales Category Thresholds:")
    print(f"   Low Sales: <= {q33:.2f}")
    print(f"   Medium Sales: {q33:.2f} < x <= {q66:.2f}")
    print(f"   High Sales: > {q66:.2f}")
    
    # Create categories using pd.qcut for equal-sized bins
    df['Sales_Category'] = pd.qcut(df[sales_column], 
                                    q=3, 
                                    labels=['Low', 'Medium', 'High'],
                                    duplicates='drop')
    
    # Count distribution
    category_counts = df['Sales_Category'].value_counts()
    print(f"\nSales Category Distribution:")
    for category, count in category_counts.items():
        print(f"   {category}: {count} ({count/len(df)*100:.1f}%)")
    
    return df


def preprocess_data(df, target_column='Sales_Category'):
    """
    Preprocess data: handle missing values, encode categorical features, scale numerical features.
    
    Args:
        df: Input DataFrame
        target_column: Name of target column
        
    Returns:
        tuple: (X_processed, y, feature_names, encoders_dict, scaler)
    """
    print("\nPreprocessing data...")
    
    # Create a copy to avoid modifying original
    df_processed = df.copy()
    
    # Separate features and target
    if target_column not in df_processed.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
    
    y = df_processed[target_column]
    X = df_processed.drop(columns=[target_column])
    
    # Identify numerical and categorical columns
    numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    print(f"   Numerical features: {len(numerical_cols)}")
    print(f"   Categorical features: {len(categorical_cols)}")
    
    # Handle missing values
    print("\n   Handling missing values...")
    for col in numerical_cols:
        if X[col].isnull().sum() > 0:
            X[col].fillna(X[col].median(), inplace=True)
            print(f"      Filled {col} with median")
    
    for col in categorical_cols:
        if X[col].isnull().sum() > 0:
            X[col].fillna(X[col].mode()[0] if len(X[col].mode()) > 0 else 'Unknown', inplace=True)
            print(f"      Filled {col} with mode")
    
    # Encode categorical features
    encoders = {}
    X_encoded = X.copy()
    
    print("\n   Encoding categorical features...")
    for col in categorical_cols:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
        print(f"      Encoded {col} ({len(le.classes_)} unique values)")
    
    # Scale numerical features
    print("\n   Scaling numerical features...")
    scaler = StandardScaler()
    X_scaled = X_encoded.copy()
    X_scaled[numerical_cols] = scaler.fit_transform(X_encoded[numerical_cols])
    print(f"      Scaled {len(numerical_cols)} numerical features")
    
    # Get feature names
    feature_names = X_scaled.columns.tolist()
    
    print(f"\n[OK] Preprocessing complete! Final feature count: {len(feature_names)}")
    
    return X_scaled, y, feature_names, encoders, scaler


def train_models(X_train, y_train, X_test, y_test):
    """
    Train multiple classification models and evaluate them.
    
    Models:
    1. Logistic Regression: Uses softmax for multi-class classification
    2. Decision Tree: Uses Gini Index for splitting
    3. Random Forest: Ensemble of decision trees
    
    Args:
        X_train: Training features
        y_train: Training target
        X_test: Test features
        y_test: Test target
        
    Returns:
        dict: Dictionary of trained models with their metrics
    """
    print("\nTraining ML models...")
    
    models = {
        'Logistic Regression': LogisticRegression(multi_class='multinomial', 
                                                   solver='lbfgs', 
                                                   max_iter=1000,
                                                   random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42, 
                                                max_depth=10,
                                                min_samples_split=5),
        'Random Forest': RandomForestClassifier(n_estimators=100, 
                                                random_state=42,
                                                max_depth=10,
                                                min_samples_split=5)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n   Training {name}...")
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'confusion_matrix': cm
        }
        
        print(f"      Accuracy: {accuracy:.4f}")
        print(f"      Precision: {precision:.4f}")
        print(f"      Recall: {recall:.4f}")
        print(f"      F1 Score: {f1:.4f}")
    
    return results


def select_best_model(results):
    """
    Select the best model based on F1 score.
    
    Args:
        results: Dictionary of model results
        
    Returns:
        tuple: (best_model_name, best_model_object, best_metrics)
    """
    print("\nSelecting best model...")
    
    best_name = None
    best_f1 = -1
    best_model = None
    best_metrics = None
    
    for name, result in results.items():
        if result['f1'] > best_f1:
            best_f1 = result['f1']
            best_name = name
            best_model = result['model']
            best_metrics = result
    
    print(f"   Best Model: {best_name}")
    print(f"   F1 Score: {best_f1:.4f}")
    print(f"   Accuracy: {best_metrics['accuracy']:.4f}")
    
    return best_name, best_model, best_metrics


def save_model(model, scaler, encoders, feature_names, model_dir='../model'):
    """
    Save trained model, scaler, encoders, and feature names.
    
    Args:
        model: Trained model object
        scaler: Fitted StandardScaler
        encoders: Dictionary of LabelEncoders
        feature_names: List of feature names
        model_dir: Directory to save model files (if None, uses project model directory)
    """
    print("\nSaving model and preprocessing objects...")
    
    if model_dir is None:
        # Use absolute path relative to script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_dir = os.path.dirname(script_dir)
        model_dir = os.path.join(project_dir, 'model')
    
    # Convert to absolute path and create model directory if it doesn't exist
    model_dir = os.path.abspath(model_dir)
    os.makedirs(model_dir, exist_ok=True)
    
    # Save model
    model_path = os.path.join(model_dir, 'trained_model.pkl')
    joblib.dump(model, model_path)
    print(f"   [OK] Model saved: {model_path}")
    
    # Save scaler
    scaler_path = os.path.join(model_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"   [OK] Scaler saved: {scaler_path}")
    
    # Save encoders
    encoders_path = os.path.join(model_dir, 'encoders.pkl')
    joblib.dump(encoders, encoders_path)
    print(f"   [OK] Encoders saved: {encoders_path}")
    
    # Save feature names
    import json
    feature_names_path = os.path.join(model_dir, 'feature_names.json')
    with open(feature_names_path, 'w') as f:
        json.dump(feature_names, f)
    print(f"   [OK] Feature names saved: {feature_names_path}")


def main():
    """
    Main training pipeline.
    """
    print("=" * 60)
    print("Sales Prediction ML Model Training")
    print("=" * 60)
    
    # Path to dataset (using os.path.join for cross-platform compatibility)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, 'data', 'sales_data.csv')
    
    # Load dataset
    df = load_dataset(data_path)
    
    # Display dataset info
    print(f"\nDataset Info:")
    print(f"   Columns: {list(df.columns)}")
    print(f"   Shape: {df.shape}")
    print(f"\n   First few rows:")
    print(df.head())
    
    # Find sales column automatically
    sales_col = None
    possible_names = ['Sales', 'sales', 'Historical_Sales', 'historical_sales', 
                     'Total_Sales', 'total_sales', 'Revenue', 'revenue', 
                     'Item_Outlet_Sales', 'Item_Outlet_Sales']
    for col in possible_names:
        if col in df.columns:
            sales_col = col
            break
    
    if sales_col is None:
        # Use first numerical column as sales
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            sales_col = numerical_cols[-1]  # Use last numerical column
            print(f"\n[WARNING] Sales column not found. Using '{sales_col}' as sales column.")
        else:
            raise ValueError("No numerical column found for sales.")
    
    # Create sales category
    df = create_sales_category(df, sales_col)
    
    # Preprocess data
    X, y, feature_names, encoders, scaler = preprocess_data(df)
    
    # Train-test split (80/20)
    print("\nSplitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    
    # Train models
    results = train_models(X_train, y_train, X_test, y_test)
    
    # Select best model
    best_name, best_model, best_metrics = select_best_model(results)
    
    # Print detailed classification report for best model
    print(f"\nDetailed Classification Report for {best_name}:")
    y_pred_best = best_model.predict(X_test)
    print(classification_report(y_test, y_pred_best))
    
    # Save model
    save_model(best_model, scaler, encoders, feature_names)
    
    print("\n" + "=" * 60)
    print("[OK] Training complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()

