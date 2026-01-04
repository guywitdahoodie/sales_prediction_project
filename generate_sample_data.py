"""
Sample Data Generator for Sales Prediction
Creates a synthetic dataset if you don't have a real dataset.
"""

import pandas as pd
import numpy as np
import os

def generate_sample_data(n_samples=1000, output_path=None):
    """
    Generate synthetic sales data for training.
    
    Args:
        n_samples: Number of samples to generate
        output_path: Path to save the CSV file (if None, uses script location)
    """
    if output_path is None:
        # Use absolute path relative to script location
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_path = os.path.join(script_dir, 'data', 'sales_data.csv')
    
    print("Generating sample sales data...")
    
    np.random.seed(42)
    
    # Generate synthetic data
    data = {
        'Product_ID': [f'P{i:04d}' for i in range(1, n_samples + 1)],
        'Store_ID': [f'S{np.random.randint(1, 11):02d}' for _ in range(n_samples)],
        'Price': np.random.normal(1000, 300, n_samples).clip(100, 5000),
        'Discount': np.random.uniform(0, 50, n_samples),
        'Advertising_Spend': np.random.exponential(2000, n_samples).clip(0, 10000),
        'Season': np.random.choice(['Spring', 'Summer', 'Fall', 'Winter'], n_samples),
    }
    
    # Create realistic sales based on features
    # Higher price + discount + advertising = higher sales (with some noise)
    base_sales = (
        data['Price'] * 0.5 +
        data['Discount'] * 20 +
        data['Advertising_Spend'] * 0.3
    )
    
    # Add seasonality effect
    season_multiplier = {
        'Spring': 1.0,
        'Summer': 1.3,  # Summer has higher sales
        'Fall': 1.1,
        'Winter': 0.9   # Winter has lower sales
    }
    
    for i, season in enumerate(data['Season']):
        base_sales[i] *= season_multiplier[season]
    
    # Add noise
    noise = np.random.normal(0, 200, n_samples)
    data['Historical_Sales'] = (base_sales + noise).clip(0, 10000)
    
    # Round values
    data['Price'] = np.round(data['Price'], 2)
    data['Discount'] = np.round(data['Discount'], 1)
    data['Advertising_Spend'] = np.round(data['Advertising_Spend'], 2)
    data['Historical_Sales'] = np.round(data['Historical_Sales'], 2)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    
    print(f"[OK] Sample data generated successfully!")
    print(f"   File: {output_path}")
    print(f"   Samples: {n_samples}")
    print(f"   Columns: {list(df.columns)}")
    print(f"\n   First few rows:")
    print(df.head())
    print(f"\n   Sales Statistics:")
    print(f"   Mean: ${df['Historical_Sales'].mean():.2f}")
    print(f"   Min: ${df['Historical_Sales'].min():.2f}")
    print(f"   Max: ${df['Historical_Sales'].max():.2f}")
    print(f"\n   You can now run: python backend/train_model.py")


if __name__ == '__main__':
    generate_sample_data(n_samples=1000)

