🌱 Intelligent Crop Recommendation System Based on Machine Learning

📌 Project Overview

The Intelligent Crop Recommendation System is a machine learning-based application designed to help farmers identify the most suitable crops for cultivation based on soil characteristics, weather conditions, and environmental factors.

The system analyzes agricultural data, including nitrogen, phosphorus, potassium, temperature, humidity, soil pH, and rainfall, to predict suitable crops using machine learning algorithms.

Random Forest is used as the primary classification algorithm, with the potential to integrate LSTM for analyzing sequential weather and seasonal patterns.

The application provides an intuitive web interface developed using Flask, allowing users to enter agricultural parameters and receive crop recommendations.

🎯 Project Objectives

- Recommend suitable crops based on soil and environmental conditions.
- Analyze agricultural and climatic parameters using machine learning.
- Improve crop selection through data-driven predictions.
- Reduce uncertainty in agricultural planning.
- Support sustainable and smart farming practices.
- Provide an easy-to-use web application for farmers.

✨ Key Features

- Machine learning-based crop prediction.
- Soil nutrient analysis (N, P, K).
- Temperature and humidity analysis.
- Soil pH and rainfall consideration.
- Random Forest classification model.
- Web-based user interface using Flask.
- Real-time predictions based on user input.
- Potential integration of seasonal and historical agricultural data.

🛠️ Technologies Used

Category| Technologies
Programming Language| Python
Machine Learning| Scikit-learn
Deep Learning| TensorFlow, Keras (optional for LSTM)
Data Analysis| Pandas, NumPy
Data Visualization| Matplotlib, Seaborn
Web Framework| Flask
Frontend| HTML, CSS, JavaScript
Model Serialization| Joblib / Pickle
Database| SQLite / MySQL (optional)
Development Environment| VS Code / Jupyter Notebook
Version Control| Git and GitHub

📋 System Requirements

Hardware Requirements

- Processor: Intel Core i3 or above
- RAM: Minimum 4 GB (8 GB recommended)
- Storage: At least 2 GB of free space
- Internet connection for downloading dependencies and datasets

Software Requirements

- Python 3.10 or 3.11
- Visual Studio Code or PyCharm
- Jupyter Notebook (optional)
- Git
- Modern web browser

📂 Project Structure

Recommended folder structure:
```

Intelligent-Crop-Recommendation-System/
│
├── dataset/
│   └── Crop_recommendation.csv
│
├── models/
│   └── crop_model.pkl
│
├── notebooks/
│   └── crop_analysis.ipynb
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── script.js
│   └── images/
│
├── templates/
│   ├── index.html
│   └── result.html
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── .gitignore
```
Note: This is a suggested structure. Adjust filenames according to your actual implementation.

📊 Dataset Description

The system uses an agricultural dataset containing soil nutrient values and environmental conditions.

Input Features

Feature| Description
N| Nitrogen content in soil
P| Phosphorus content in soil
K| Potassium content in soil
Temperature| Average temperature in °C
Humidity| Relative humidity in %
pH| Soil pH value
Rainfall| Rainfall in mm

Target Variable

Label: Recommended crop name.

Example crop categories may include:

- Rice
- Maize
- Chickpea
- Kidney Beans
- Pigeon Peas
- Mung Bean
- Black Gram
- Lentil
- Pomegranate
- Banana
- Mango
- Grapes
- Watermelon
- Muskmelon
- Apple
- Orange
- Papaya
- Coconut
- Cotton
- Jute
- Coffee

The actual crop classes depend on the dataset used.

⚙️ Machine Learning Algorithms

The project can evaluate multiple classification algorithms.

1. Decision Tree Classifier
2. Random Forest Classifier
3. Support Vector Machine (SVM)
4. K-Nearest Neighbors (KNN)
5. Artificial Neural Network (ANN)
6. Gradient Boosting
7. XGBoost
8. LightGBM
9. LSTM (for sequential data, where applicable)

Selected Algorithm: Random Forest

Random Forest is used as the primary prediction model because it combines multiple decision trees to improve classification performance.

Advantages:

- Handles nonlinear relationships.
- Works with multiple agricultural input features.
- Reduces overfitting compared with a single decision tree.
- Supports multiclass classification.
- Provides feature importance information.

🚀 Step-by-Step Installation and Execution

Follow these instructions to set up and run the project on your local machine.

Step 1: Clone the Repository

Open your terminal or VS Code terminal.

git clone https://github.com/saiganesh47/Intelligent-Crop-Recommendation-System.git

Navigate to the project directory:

cd Intelligent-Crop-Recommendation-System

Replace the repository URL if your actual GitHub repository uses a different name.

Step 2: Install Python

Download Python from:

https://www.python.org/downloads/

Verify the installation:

python --version

Step 3: Create a Virtual Environment

Create an isolated Python environment:

python -m venv venv

Activate the environment.

Windows:

venv\Scripts\activate

Linux / macOS:

source venv/bin/activate

Step 4: Install Required Dependencies

Create a "requirements.txt" file containing:

numpy
pandas
scikit-learn
matplotlib
seaborn
flask
joblib

If you implement the LSTM component, additionally install:

pip install tensorflow

Install the dependencies:

pip install -r requirements.txt

Step 5: Prepare the Dataset

1. Download or collect an agricultural crop recommendation dataset.
2. Place the CSV file inside the "dataset/" folder.
3. Check for missing or duplicate values.
4. Verify the input feature names.
5. Ensure that the target column contains crop labels.

Example:

import pandas as pd

data = pd.read_csv("dataset/Crop_recommendation.csv")

print(data.head())
print(data.info())
print(data.isnull().sum())
print(data.describe())

Step 6: Data Preprocessing

Perform data preprocessing before training.

from sklearn.model_selection import train_test_split

X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

This divides the dataset into training and testing sets.

Step 7: Train the Machine Learning Model

Create a file named "train_model.py".

Example Random Forest implementation:

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("dataset/Crop_recommendation.csv")

# Separate features and target
X = data.drop("label", axis=1)
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)
print(classification_report(y_test, predictions))

# Save trained model
joblib.dump(model, "models/crop_model.pkl")

print("Model saved successfully!")

Create the "models" directory before running the training script if it does not exist.

Run:

python train_model.py

Step 8: Develop the Flask Application

Create an "app.py" file to connect the trained model with the web application.

Example:

from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("models/crop_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    nitrogen = float(request.form["nitrogen"])
    phosphorus = float(request.form["phosphorus"])
    potassium = float(request.form["potassium"])
    temperature = float(request.form["temperature"])
    humidity = float(request.form["humidity"])
    ph = float(request.form["ph"])
    rainfall = float(request.form["rainfall"])

    features = np.array([[
        nitrogen,
        phosphorus,
        potassium,
        temperature,
        humidity,
        ph,
        rainfall
    ]])

    prediction = model.predict(features)[0]

    return render_template(
        "result.html",
        crop=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)

Ensure that the HTML form field names and feature order match the model's training features.

Step 9: Create the Frontend

Create "templates/index.html" with input fields for:

- Nitrogen
- Phosphorus
- Potassium
- Temperature
- Humidity
- Soil pH
- Rainfall

Add a submit button that sends the form data to the "/predict" endpoint.

Create "templates/result.html" to display the predicted crop.

Example result:

<h2>Crop Recommendation Result</h2>

<p>Recommended Crop: {{ crop }}</p>

<a href="/">Try Again</a>

Use CSS to improve the interface and make it responsive.

Step 10: Run the Application

Start the Flask server:

python app.py

Open your browser and visit:

http://127.0.0.1:5000/

Enter the agricultural parameters and click the prediction button.

The application will display the recommended crop.

🧪 Sample Input and Output

Input Parameters

Parameter| Value
Nitrogen| 90
Phosphorus| 42
Potassium| 43
Temperature| 25°C
Humidity| 80%
pH| 6.5
Rainfall| 200 mm

Predicted Output

Recommended Crop: Rice

Note: This is an illustrative example. Actual predictions depend on the trained model and dataset.

📈 Model Evaluation

The model can be evaluated using:

- Accuracy Score
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

These metrics help assess how accurately the model classifies different crop categories.

Do not report an accuracy percentage unless it has been measured using your actual test dataset.

🔮 Future Enhancements

- IoT Integration: Collect real-time soil and weather data through sensors.
- Weather API Integration: Retrieve current and forecasted weather information.
- Mobile Application: Develop a multilingual mobile application for farmers.
- Market Analysis: Incorporate crop prices and market demand.
- Satellite Monitoring: Integrate satellite imagery for crop monitoring.
- Seasonal Recommendations: Analyze historical seasonal patterns.
- Regional Recommendations: Support different geographical regions and soil conditions.
- Government Schemes: Integrate relevant agricultural subsidies and schemes.

🌍 Real-World Applications

- Smart agriculture and precision farming.
- Crop planning and selection.
- Agricultural decision-support systems.
- Soil and environmental analysis.
- Sustainable farming practices.
- Agricultural research and development.

👨‍💻 Author

Sai Ganesh

B.Tech – Artificial Intelligence and Machine Learning

GitHub: https://github.com/saiganesh47

Portfolio: https://saiganesh47.github.io/portfolio/

⭐ Support

If you find this project useful, consider giving the repository a star ⭐ on GitHub.

Contributions, suggestions, and improvements are welcome!

---

Built with Python, Machine Learning, and Flask to support smarter agricultural decisions. 🌱
