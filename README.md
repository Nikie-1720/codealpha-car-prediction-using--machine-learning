Car Price Prediction using Machine Learning
Project Overview

This project implements a Machine Learning regression model that predicts the selling price of a used car based on its features such as present price, age, mileage and brand goodwill.

The following Scikit-learn regression models are trained and compared:

Linear Regression
Ridge Regression
Decision Tree Regressor
Random Forest Regressor
Gradient Boosting Regressor
Dataset

The car dataset contains 301 records (299 after removing duplicates). Prices are in lakhs.

Input Features
Present Price
Kilometers Driven
Car Age (engineered from Year)
Brand Goodwill (engineered from Car Name)
Fuel Type
Selling Type (Dealer / Individual)
Transmission (Manual / Automatic)
Number of Previous Owners
Target Variable

Selling Price of the car.

Technologies Used
Python
Pandas
NumPy
Scikit-learn
Matplotlib
Seaborn
Joblib
Machine Learning Workflow
Load the car dataset.
Clean the data and remove duplicate rows.
Perform feature engineering (Car Age, Brand, Brand Goodwill).
Perform exploratory data analysis.
Separate input features (X) and output label (y).
Split the dataset into training and testing sets.
Apply StandardScaler and One-Hot Encoding using a pipeline.
Train and compare five regression models.
Evaluate model performance.
Plot actual vs predicted prices and feature importance.
Save the trained model using Joblib.
Model Evaluation

The dataset is divided into:

Training data: 80%
Testing data: 20%

The models are evaluated using:

R2 Score
Mean Absolute Error (MAE)
Root Mean Squared Error (RMSE)
5-Fold Cross Validation

The best model, Gradient Boosting Regressor, achieved:

Cross-validation R2: 0.889
Test R2: 0.758
MAE: about 1.14 lakhs
RMSE: about 2.50 lakhs

All five models score between 0.87 and 0.89 on cross-validation, so the differences are small. The best model is selected using cross-validation because the test set is small and a few very expensive cars make the single test score noisy.

Present Price is the strongest feature (about 82% importance), followed by Brand Goodwill and Car Age.

Project Structure

car-price-prediction/ │ ├── dataset/ │ └── car data.csv │ ├── charts/ ├── main.py ├── requirements.txt ├── README.md ├── model_comparison.csv ├── car_price_model.joblib └── .gitignore

How to Run the Project
1. Clone the repository

git clone https://github.com/Nikie-1720/codealpha-car-prediction-using--machine-learning.git

2. Navigate into the project

cd car-price-prediction

3. Create a virtual environment

python -m venv .venv

4. Activate the environment

Windows PowerShell:

.venv\Scripts\Activate.ps1

5. Install dependencies

pip install -r requirements.txt

6. Run the project

python main.py

Output

The project generates:

Model comparison table and evaluation metrics.
Charts (EDA, actual vs predicted, feature importance).
Saved trained ML model (car_price_model.joblib).
Prediction for a new car.
Author

Nikita

GitHub: https://github.com/nikie-1720