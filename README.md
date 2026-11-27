
# 🏠 House Price Prediction

## 📌 Project Overview

The House Price Prediction project is a Machine Learning application designed to predict house prices based on property features such as bedrooms, bathrooms, living area, lot area, floors, house condition, location, and other relevant factors.

This project uses **Linear Regression** to analyze property data and estimate house prices. The model is trained using historical housing data and evaluated using regression metrics.

The project also includes a frontend application that allows users to enter house details and obtain an estimated price.

---

## 🎯 Project Objectives

- Predict house prices using Machine Learning.
- Analyze the relationship between house features and prices.
- Perform data preprocessing and categorical encoding.
- Train and evaluate a Linear Regression model.
- Deploy the trained model through a Flask web application.

---

## 📊 Dataset Information

The dataset contains house property information and price values.

### Features Used

| Feature | Description |
|---|---|
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| sqft_living | Living area in square feet |
| sqft_lot | Lot area in square feet |
| floors | Number of floors |
| waterfront | Indicates waterfront property |
| view | View rating |
| condition | Condition of the house |
| sqft_above | Area above ground in square feet |
| sqft_basement | Basement area in square feet |
| yr_built | Year the house was built |
| yr_renovated | Year the house was renovated |
| city | City where the house is located |
| statezip | State and ZIP code |
| country | Country |

### Target Variable

- **price** – The price of the house to be predicted.

### Removed Columns

- date
- street
- address (if available)

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Flask
- HTML
- CSS
- Pickle
- PyCharm

---

## 📂 Project Structure

```text
HOUSE_PRICE_PREDICTION/
│
├── data.csv
├── main.py
├── app.py
├── MLR_Model.pkl
├── requirements.txt
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
└── README.md
```

---

## ⚙️ Installation Steps

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/HOUSE_PRICE_PREDICTION.git
```

### 2. Navigate to the Project Folder

```bash
cd HOUSE_PRICE_PREDICTION
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

---

## 🧹 Data Preprocessing

The following preprocessing steps are performed:

1. Load the dataset using Pandas.
2. Remove unwanted columns such as date and street.
3. Separate independent variables and the target variable.
4. Split the dataset into training and testing data.
5. Convert categorical variables into dummy variables using `pd.get_dummies()`.
6. Align testing columns with training columns.

---

## 🤖 Model Training

The project uses **Linear Regression** from Scikit-learn.

### Training Process

1. Load and preprocess the dataset.
2. Split the dataset into 80% training data and 20% testing data.
3. Train the Linear Regression model.
4. Predict house prices using training data.
5. Evaluate the model using regression metrics.
6. Save the trained model using Pickle.

### Model

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
```

---

## 📈 Model Evaluation

The model is evaluated using the following metrics:

| Metric | Description |
|---|---|
| R² Score | Measures how well the model explains the variation in house prices |
| MSE | Mean Squared Error |
| RMSE | Root Mean Squared Error |
| MAE | Mean Absolute Error |

These metrics are calculated for both training and testing datasets.

---

## 🚀 Running the Project

### Train the Model

```bash
python main.py
```

This will:

- Train the Linear Regression model.
- Calculate training evaluation metrics.
- Calculate testing evaluation metrics.
- Save the model as `MLR_Model.pkl`.

### Run the Flask Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

Enter the house details in the frontend form and click the prediction button to get the estimated house price.

---

## 🖥️ Application Screenshots

Add screenshots of your application here.

### Home Page

![Home Page](Screenshots/home.png)

### Prediction Result

![Prediction Result](Screenshots/result.png)

---

## 📌 Results

The model predicts house prices based on the selected property features.

The performance of the model is evaluated using R² Score, MSE, RMSE and MAE to understand prediction performance and error.

The prediction result is an estimated price and may differ from actual market prices.

---

## 🔮 Future Improvements

- Compare Linear Regression with Random Forest and Gradient Boosting.
- Improve model performance through feature engineering.
- Add more housing data.
- Improve frontend design and user experience.
- Deploy the application online.

---

## 👨‍💻 Author

**Syed Ashraf Pasha**

Data Science | Machine Learning | Python

---

## 📜 License

This project is created for educational and learning purposes.
```
