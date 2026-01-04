/**
 * JavaScript for Sales Prediction Frontend
 * Handles form submission and API communication
 */

const API_URL = 'http://localhost:5000';

// DOM Elements
const form = document.getElementById('predictionForm');
const predictBtn = document.getElementById('predictBtn');
const btnText = document.getElementById('btnText');
const btnLoader = document.getElementById('btnLoader');
const resultContainer = document.getElementById('resultContainer');
const resultContent = document.getElementById('resultContent');
const errorContainer = document.getElementById('errorContainer');
const errorMessage = document.getElementById('errorMessage');

/**
 * Show loading state
 */
function showLoading() {
    predictBtn.disabled = true;
    btnText.style.display = 'none';
    btnLoader.style.display = 'block';
    resultContainer.style.display = 'none';
    errorContainer.style.display = 'none';
}

/**
 * Hide loading state
 */
function hideLoading() {
    predictBtn.disabled = false;
    btnText.style.display = 'block';
    btnLoader.style.display = 'none';
}

/**
 * Show error message
 */
function showError(message) {
    errorContainer.style.display = 'block';
    errorMessage.textContent = message;
    resultContainer.style.display = 'none';
}

/**
 * Show prediction result
 */
function showResult(data) {
    errorContainer.style.display = 'none';
    resultContainer.style.display = 'block';
    
    const category = data.predicted_sales_category;
    const confidence = (data.confidence * 100).toFixed(1);
    const probabilities = data.probabilities || {};
    
    // Determine category class for styling
    let categoryClass = 'category-medium';
    if (category.toLowerCase() === 'low') {
        categoryClass = 'category-low';
    } else if (category.toLowerCase() === 'high') {
        categoryClass = 'category-high';
    }
    
    // Build probabilities HTML
    let probabilitiesHTML = '';
    if (Object.keys(probabilities).length > 0) {
        probabilitiesHTML = `
            <div class="probabilities">
                <h3>Prediction Probabilities</h3>
                ${Object.entries(probabilities)
                    .map(([label, prob]) => `
                        <div class="prob-item">
                            <span class="prob-label">${label}</span>
                            <span class="prob-value">${(prob * 100).toFixed(1)}%</span>
                        </div>
                    `)
                    .join('')}
            </div>
        `;
    }
    
    resultContent.innerHTML = `
        <div class="prediction-card">
            <div style="text-align: center;">
                <div class="category-badge ${categoryClass}">
                    ${category}
                </div>
                <p style="margin-top: 10px; color: #666;">Predicted Sales Category</p>
            </div>
            
            <div class="confidence-bar">
                <div class="confidence-label">
                    <span>Confidence</span>
                    <span>${confidence}%</span>
                </div>
                <div class="confidence-fill" style="width: ${confidence}%;">
                    ${confidence}%
                </div>
            </div>
            
            ${probabilitiesHTML}
        </div>
    `;
    
    // Scroll to result
    resultContainer.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/**
 * Handle form submission
 */
form.addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // Get form data
    const formData = new FormData(form);
    const inputData = {};
    
    // Convert form data to object
    for (const [key, value] of formData.entries()) {
        if (value.trim() !== '') {
            // Convert numeric fields
            if (key === 'price' || key === 'discount' || key === 'advertising_spend') {
                inputData[key] = parseFloat(value);
            } else {
                inputData[key] = value;
            }
        }
    }
    
    // Validate required fields
    if (!inputData.price) {
        showError('Please enter a price.');
        return;
    }
    
    // Show loading
    showLoading();
    
    try {
        // Make API request
        const response = await fetch(`${API_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(inputData),
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            throw new Error(data.error || 'Prediction failed');
        }
        
        // Show result
        showResult(data);
        
    } catch (error) {
        console.error('Error:', error);
        
        if (error.message.includes('fetch')) {
            showError('Cannot connect to the server. Please make sure the Flask backend is running on http://localhost:5000');
        } else {
            showError(error.message || 'An error occurred while making the prediction.');
        }
    } finally {
        hideLoading();
    }
});

/**
 * Check API health on page load
 */
window.addEventListener('load', async () => {
    try {
        const response = await fetch(`${API_URL}/health`);
        const data = await response.json();
        
        if (!data.model_loaded) {
            showError('Model not loaded. Please train the model first by running train_model.py');
        }
    } catch (error) {
        console.warn('Could not connect to API:', error);
        // Don't show error on page load, user will see it when they try to predict
    }
});

