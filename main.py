import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import sys

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression


class HOUSE_PRICE_PREDICTION:

    def __init__(self, path):
        try:
            # Read dataset
            self.df = pd.read_csv(path)

            # Remove unwanted columns
            self.df = self.df.drop(['date', 'address'],axis=1,errors='ignore')

            # Convert categorical columns into numerical values
            self.df['city'] = self.df['city'].astype('category').cat.codes
            self.df['country'] = self.df['country'].astype('category').cat.codes

            # Separate input and output
            self.x = self.df.iloc[:, 1:]
            self.y = self.df.iloc[:, 0]

            # Convert categorical columns into dummy variables
            self.x = pd.get_dummies(self.x,drop_first=True, dtype=int)

            # Split training and testing data
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.x, self.y,test_size=0.2,random_state=42)

        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no: {er_line.tb_lineno} : {er_msg} : {er_ty}")

    # Training data
    def train_data(self):
        try:
            print("Training Data")

            print(self.df['city'].unique())

            self.reg = LinearRegression()

            self.reg.fit(self.X_train, self.y_train)

            # Coefficient and intercept
            a = self.reg.coef_
            b = self.reg.intercept_

            print(f"m_value: {a}")
            print(f"c_value: {b}")

            # Training prediction
            train_pred = self.reg.predict(self.X_train)

            # R2 Score
            y_mean = self.y_train.mean()

            numerator = ((self.y_train - train_pred) ** 2).sum()
            denominator = ((self.y_train - y_mean) ** 2).sum()

            r2 = 1 - (numerator / denominator)

            print(f"Training R2 Score: {r2}")

            # Mean Squared Error
            mse = ((self.y_train - train_pred) ** 2).mean()

            print(f"Training MSE: {mse}")

        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no: {er_line.tb_lineno} : {er_msg} : {er_ty}")

    # Testing data
    def test_data(self):
        try:
            print("\nTesting Data")

            test_pred = self.reg.predict(self.X_test)

            # R2 Score
            y_test_mean = self.y_test.mean()

            numerator = ((self.y_test - test_pred) ** 2).sum()
            denominator = ((self.y_test - y_test_mean) ** 2).sum()

            r2 = 1 - (numerator / denominator)

            print(f"Testing R2 Score: {r2}")

            # Mean Squared Error
            mse = ((self.y_test - test_pred) ** 2).mean()

            print(f"Testing MSE: {mse}")

            # Save model
            with open("MLR_Modell.pkl", "wb") as f:
                pickle.dump(self.reg, f)

            print("Model saved successfully")

        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no: {er_line.tb_lineno} : {er_msg} : {er_ty}")


if __name__ == "__main__":

    obj = HOUSE_PRICE_PREDICTION("data.csv")

    obj.train_data()

    obj.test_data()