# 🎯 Sales Prediction ML System

A complete **machine learning classification system** that predicts product sales categories (Low, Medium, High) using historical sales data. This project includes data preprocessing, model training, evaluation, and a full-stack web application.

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Features](#features)
3. [Prerequisites](#prerequisites)
4. [Installation](#installation)
5. [Dataset Setup](#dataset-setup)
6. [Project Structure](#project-structure)
7. [Usage](#usage)
8. [ML Models Explained](#ml-models-explained)
9. [API Endpoints](#api-endpoints)
10. [Troubleshooting](#troubleshooting)

---

## 🎯 Project Overview

This system uses **classification algorithms** to predict sales categories based on product features such as:
- Price
- Discount
- Advertising Spend
- Season
- Store ID
- Product ID

The target variable is created using **quantile-based binning**:
- **Low Sales**: ≤ 33rd percentile
- **Medium Sales**: 33rd < x ≤ 66th percentile
- **High Sales**: > 66th percentile

---

## ✨ Features

- ✅ **Multiple ML Models**: Logistic Regression, Decision Tree, Random Forest
- ✅ **Automatic Model Selection**: Chooses best model based on F1 score
- ✅ **Complete Evaluation**: Accuracy, Precision, Recall, F1 Score, Confusion Matrix
- ✅ **REST API**: Flask backend with `/predict` endpoint
- ✅ **Modern Frontend**: Beautiful HTML/CSS/JavaScript UI
- ✅ **No Hardcoding**: Dynamic data loading and feature handling
- ✅ **Production Ready**: Model saving/loading, input validation

---

## 🔧 Prerequisites

### Software Requirements

- **Python 3.9+** ([Download](https://www.python.org/downloads/))
- **pip** (comes with Python)
- **Web Browser** (Chrome, Firefox, Edge, etc.)

### Optional
- **Node.js** (not required for this project)

---

## 📦 Installation

### Step 1: Clone or Download Project

Navigate to the project directory:
```bash
cd sales_prediction_project
```

### Step 2: Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `pandas` - Data manipulation
- `numpy` - Numerical computing
- `scikit-learn` - Machine learning
- `matplotlib` & `seaborn` - Visualization
- `joblib` - Model serialization
- `flask` & `flask-cors` - Web API
- `xgboost` - Advanced ML (optional)

---

## 📊 Dataset Setup

### Option 1: Use Public Dataset (Recommended)

#### Recommended Datasets:

1. **BigMart Sales Data** (Kaggle)
   - Download: [Kaggle - BigMart Sales Data](https://www.kaggle.com/datasets/brijbhushannanda1979/bigmart-sales-data)
   - Place file as: `data/sales_data.csv`

2. **Retail Sales Dataset** (Kaggle)
   - Download: [Kaggle - Retail Sales](https://www.kaggle.com/datasets/manjeetsingh/retaildataset)
   - Place file as: `data/sales_data.csv`

3. **Walmart Sales Forecasting** (Kaggle)
   - Download: [Kaggle - Walmart Sales](https://www.kaggle.com/datasets/varsharam/walmart-sales-forecasting)
   - Place file as: `data/sales_data.csv`

#### Steps:

1. Download dataset from Kaggle
2. Rename it to `sales_data.csv`
3. Place it in the `data/` folder:
   ```
   sales_prediction_project/
   └── data/
       └── sales_data.csv
   ```

### Option 2: Generate Sample Data

If you don't have a dataset, run the sample data generator:

```bash
python generate_sample_data.py
```

This will create a sample dataset in `data/sales_data.csv`.

---

## 📁 Project Structure

```
sales_prediction_project/
│
├── data/
│   └── sales_data.csv          # Dataset (you need to add this)
│
├── model/
│   ├── trained_model.pkl        # Trained ML model (generated)
│   ├── scaler.pkl               # Feature scaler (generated)
│   ├── encoders.pkl             # Label encoders (generated)
│   └── feature_names.json       # Feature names (generated)
│
├── backend/
│   ├── app.py                   # Flask API server
│   └── train_model.py           # ML training script
│
├── frontend/
│   ├── index.html               # Main HTML page
│   ├── style.css                # Styling
│   └── script.js                # JavaScript logic
│
├── requirements.txt             # Python dependencies
├── generate_sample_data.py      # Sample data generator (optional)
└── README.md                    # This file
```

---

## 🚀 Usage

### Step 1: Prepare Dataset

Ensure `data/sales_data.csv` exists (see [Dataset Setup](#dataset-setup)).

### Step 2: Train the Model

```bash
cd backend
python train_model.py
```

This will:
- Load and preprocess the dataset
- Create sales categories
- Train multiple ML models
- Evaluate and select the best model
- Save the model to `model/` folder

**Expected Output:**
```
🚀 Sales Prediction ML Model Training
============================================================
✅ Dataset loaded successfully! Shape: (1000, 7)
📊 Sales Category Thresholds:
   Low Sales: ≤ 1500.00
   Medium Sales: 1500.00 < x ≤ 3000.00
   High Sales: > 3000.00
🤖 Training ML models...
   Training Logistic Regression...
   Training Decision Tree...
   Training Random Forest...
🏆 Selecting best model...
   Best Model: Random Forest
   F1 Score: 0.9234
💾 Saving model and preprocessing objects...
✅ Training complete!
```

### Step 3: Start the Backend API

```bash
cd backend
python app.py
```

The server will start on `http://localhost:5000`

**Expected Output:**
```
🚀 Starting Sales Prediction API Server
============================================================
✅ Model loaded from ../model/trained_model.pkl
🌐 Server starting on http://localhost:5000
```

### Step 4: Open Frontend

1. Open `frontend/index.html` in your web browser
   - **Option A**: Double-click `index.html`
   - **Option B**: Right-click → Open with → Browser
   - **Option C**: Use a local server:
     ```bash
     # Python 3
     cd frontend
     python -m http.server 8000
     # Then open http://localhost:8000
     ```

2. Fill in the form with product details
3. Click "Predict Sales Category"
4. View the prediction result!

---

## 🧠 ML Models Explained

### 1. Logistic Regression
- **Algorithm**: Multi-class classification using softmax
- **Mathematical Basis**: 
  - Uses sigmoid/softmax function: `P(y=k|x) = exp(w_k·x) / Σexp(w_j·x)`
  - Maximizes log-likelihood
- **Pros**: Fast, interpretable, good baseline
- **Cons**: Assumes linear relationships

### 2. Decision Tree
- **Algorithm**: Recursive binary splitting
- **Mathematical Basis**:
  - Uses **Gini Index**: `Gini = 1 - Σ(p_i)²`
  - Splits to minimize Gini impurity
- **Pros**: Interpretable, handles non-linear relationships
- **Cons**: Prone to overfitting

### 3. Random Forest
- **Algorithm**: Ensemble of decision trees
- **Mathematical Basis**:
  - Trains multiple trees on bootstrapped samples
  - Final prediction = majority vote (classification)
- **Pros**: Reduces overfitting, high accuracy
- **Cons**: Less interpretable, slower

### Model Selection
The system automatically selects the best model based on **F1 Score** (harmonic mean of precision and recall).

---

## 🌐 API Endpoints

### 1. Health Check
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### 2. Predict Sales Category
```http
POST /predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "price": 1200,
  "discount": 10,
  "advertising_spend": 5000,
  "season": "Summer",
  "store_id": "S001",
  "product_id": "P123"
}
```

**Response:**
```json
{
  "predicted_sales_category": "High",
  "confidence": 0.9234,
  "probabilities": {
    "Low": 0.05,
    "Medium": 0.02,
    "High": 0.93
  }
}
```

### Testing with cURL

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "price": 1200,
    "discount": 10,
    "advertising_spend": 5000,
    "season": "Summer"
  }'
```

---

## 🔍 Troubleshooting

### Issue: "Dataset not found"
**Solution**: Ensure `data/sales_data.csv` exists. See [Dataset Setup](#dataset-setup).

### Issue: "Model not loaded"
**Solution**: Run `train_model.py` first to train and save the model.

### Issue: "Cannot connect to server"
**Solution**: 
- Ensure Flask backend is running (`python backend/app.py`)
- Check if port 5000 is available
- Verify CORS is enabled

### Issue: Import errors
**Solution**: 
- Activate virtual environment
- Reinstall dependencies: `pip install -r requirements.txt`

### Issue: Port already in use
**Solution**: Change port in `app.py`:
```python
app.run(host='0.0.0.0', port=5001, debug=True)  # Use different port
```

### Issue: CORS errors in browser
**Solution**: `flask-cors` is already installed. If issues persist, check browser console.

---

## 📈 Evaluation Metrics

The system evaluates models using:

- **Accuracy**: `(TP + TN) / (TP + TN + FP + FN)`
- **Precision**: `TP / (TP + FP)` (weighted average)
- **Recall**: `TP / (TP + FN)` (weighted average)
- **F1 Score**: `2 × (Precision × Recall) / (Precision + Recall)`
- **Confusion Matrix**: Visual representation of predictions

---

## 🎓 Learning Resources

- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Pandas Documentation](https://pandas.pydata.org/)

---

## 📝 License

This project is for educational purposes.

---

## 🤝 Contributing

Feel free to fork, modify, and improve this project!

---

## ✅ Checklist

Before running the project, ensure:

- [ ] Python 3.9+ installed
- [ ] Virtual environment created and activated
- [ ] Dependencies installed (`pip install -r requirements.txt`)
- [ ] Dataset placed in `data/sales_data.csv`
- [ ] Model trained (`python backend/train_model.py`)
- [ ] Backend running (`python backend/app.py`)
- [ ] Frontend opened in browser

---

**Happy Coding! 🚀**

For questions or issues, please check the [Troubleshooting](#troubleshooting) section.

