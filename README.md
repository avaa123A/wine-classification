🍷 Wine Classification using Machine Learning

📌 Project Overview

This project focuses on classifying wine samples into three different classes using Machine Learning.

The project uses the Wine dataset from Scikit-learn and a Random Forest Classifier to predict wine classes based on their chemical properties.

A Streamlit web application is also developed to make predictions and visualize model evaluation results through an interactive interface.

🎯 Project Objectives

* Explore and analyze the Wine dataset.
* Train a Machine Learning classification model.
* Evaluate model performance using different metrics.
* Build an interactive web application using Streamlit.
* Predict wine classes based on chemical features.

📊 Dataset Description

The project uses the built-in Wine dataset from Scikit-learn.

Dataset characteristics:

* Number of samples: 178
* Number of features: 13
* Number of classes: 3

The features describe the chemical properties of wine samples.

🤖 Machine Learning Model

The classification model used in this project is:

Random Forest Classifier

The model is trained using the Wine dataset and saved as a Pickle file (wine_model.pkl) for later use in the Streamlit application.

📈 Model Evaluation

The model is evaluated using the following metrics and visualizations:

* Accuracy Score
* Confusion Matrix
* Heatmap
* Classification Report
* Precision
* Recall
* F1-Score

🖥️ Streamlit Application

The web application consists of four main pages:

1. Home

Introduces the project and its main objectives.

2. Dataset

Displays information about the dataset and its features.

3. Model Evaluation

Presents model performance metrics and evaluation visualizations.

4. Prediction

Allows users to enter 13 chemical features and predict the wine class using the trained model.

🛠️ Technologies & Libraries

* Python
* Scikit-learn
* Pandas
* NumPy
* Matplotlib
* Streamlit
* Pickle

📂 Project Structure

Wine/
│
├── app.py
├── app1.py
├── wine_model.pkl
├── wine.jpg
├── requirements.txt
└── README.md

⚙️ Installation & Usage

1. Clone the repository

git clone YOUR_GITHUB_REPOSITORY_URL

2. Navigate to the project directory

cd Wine

3. Install the required libraries

pip install -r requirements.txt

4. Run the Streamlit application

streamlit run app1.py

👩‍💻 Author

Developed as a Machine Learning and Streamlit practice project.