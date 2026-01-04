# 🚀 How to Run the Sales Prediction System

## Quick Start (3 Steps)

### Step 1: Start the Flask Backend Server

Open PowerShell or Command Prompt and run:

```powershell
cd "C:\Users\RANGAN\OneDrive\Desktop\ml project\sales_prediction_project\backend"
python app.py
```

**Expected Output:**
```
============================================================
Starting Sales Prediction API Server
============================================================
[OK] Model loaded from ...
[OK] Scaler loaded from ...
[OK] Encoders loaded from ...
[OK] Feature names loaded from ...

Server starting on http://localhost:5000
 * Running on http://127.0.0.1:5000
```

**⚠️ Keep this terminal window open!** The server must stay running.

---

### Step 2: Open the Frontend

**Option A: Double-click method**
1. Navigate to: `sales_prediction_project\frontend\`
2. Double-click `index.html`
3. It will open in your default browser

**Option B: Right-click method**
1. Right-click on `index.html`
2. Select "Open with" → Choose your browser (Chrome, Firefox, Edge)

**Option C: Use a local server (recommended)**
```powershell
cd "C:\Users\RANGAN\OneDrive\Desktop\ml project\sales_prediction_project\frontend"
python -m http.server 8000
```
Then open: `http://localhost:8000` in your browser

---

### Step 3: Make Predictions!

1. Fill in the form:
   - **Price**: e.g., 1200
   - **Discount**: e.g., 10
   - **Advertising Spend**: e.g., 5000
   - **Season**: Select from dropdown (Spring, Summer, Fall, Winter)
   - **Store ID** and **Product ID**: Optional

2. Click **"Predict Sales Category"**

3. View the result:
   - Predicted category (Low/Medium/High)
   - Confidence score
   - Probability breakdown

---

## Complete Workflow (First Time Setup)

If you haven't set up the system yet:

### 1. Install Dependencies
```powershell
cd "C:\Users\RANGAN\OneDrive\Desktop\ml project\sales_prediction_project"
pip install -r requirements.txt
```

### 2. Generate Sample Data (if needed)
```powershell
python generate_sample_data.py
```

### 3. Train the Model (if not already trained)
```powershell
cd backend
python train_model.py
```

### 4. Start Backend Server
```powershell
python app.py
```

### 5. Open Frontend
Open `frontend\index.html` in your browser

---

## Running in Background (Advanced)

### Windows PowerShell - Run Flask in Background

```powershell
Start-Process python -ArgumentList "C:\Users\RANGAN\OneDrive\Desktop\ml project\sales_prediction_project\backend\app.py" -WindowStyle Hidden
```

### Check if Server is Running

```powershell
Test-NetConnection -ComputerName localhost -Port 5000
```

---

## Troubleshooting

### ❌ "Cannot connect to server"
- Make sure Flask backend is running (`python backend/app.py`)
- Check if port 5000 is available
- Try restarting the Flask server

### ❌ "Model not loaded"
- Run `python backend/train_model.py` first
- Check if model files exist in `model/` folder

### ❌ Port 5000 already in use
- Change port in `backend/app.py`:
  ```python
  app.run(host='0.0.0.0', port=5001, debug=True)
  ```
- Update frontend `script.js` API_URL to match

### ❌ "Dataset not found"
- Run `python generate_sample_data.py`
- Or place your dataset as `data/sales_data.csv`

---

## API Testing

### Test Health Endpoint
```powershell
Invoke-RestMethod -Uri "http://localhost:5000/health"
```

### Test Prediction Endpoint
```powershell
$body = @{
    price = 1200
    discount = 10
    advertising_spend = 5000
    season = "Summer"
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://localhost:5000/predict" -Method POST -Body $body -ContentType "application/json"
```

---

## Summary

**Minimum to Run:**
1. ✅ Flask server running (`python backend/app.py`)
2. ✅ Frontend open in browser (`frontend/index.html`)

That's it! You're ready to make predictions! 🎉

