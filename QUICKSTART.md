# 🚀 Quick Start Guide

Get your Sales Prediction ML System up and running in 5 minutes!

---

## Step 1: Install Dependencies

```bash
cd sales_prediction_project
pip install -r requirements.txt
```

---

## Step 2: Generate Sample Data (if you don't have a dataset)

```bash
python generate_sample_data.py
```

This creates `data/sales_data.csv` with 1000 synthetic samples.

**OR** download a real dataset from Kaggle and place it as `data/sales_data.csv`

---

## Step 3: Train the Model

```bash
cd backend
python train_model.py
```

Wait for training to complete. You'll see:
- ✅ Dataset loaded
- 📊 Sales categories created
- 🤖 Models trained (Logistic Regression, Decision Tree, Random Forest)
- 🏆 Best model selected
- 💾 Model saved

---

## Step 4: Start the Backend API

```bash
# Still in backend/ directory
python app.py
```

You should see:
```
🚀 Starting Sales Prediction API Server
✅ Model loaded
🌐 Server starting on http://localhost:5000
```

**Keep this terminal open!**

---

## Step 5: Open the Frontend

1. Open `frontend/index.html` in your web browser
   - Double-click the file, OR
   - Right-click → Open with → Browser

2. Fill in the form:
   - Price: e.g., 1200
   - Discount: e.g., 10
   - Advertising Spend: e.g., 5000
   - Season: Select from dropdown

3. Click **"Predict Sales Category"**

4. See your prediction! 🎉

---

## 🎯 That's It!

Your ML system is now running:
- ✅ Model trained and saved
- ✅ Backend API running on `http://localhost:5000`
- ✅ Frontend UI ready to use

---

## 🔧 Troubleshooting

**"Dataset not found"**
→ Run `python generate_sample_data.py` first

**"Model not loaded"**
→ Run `python backend/train_model.py` first

**"Cannot connect to server"**
→ Make sure `python backend/app.py` is running

**Port 5000 already in use?**
→ Change port in `backend/app.py` (line with `app.run(port=5001)`)

---

For detailed documentation, see [README.md](README.md)

