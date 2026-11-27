
import pickle
import pandas as pd
from flask import Flask, request, render_template

# ------------------------------------------------------------
# Load trained ML model
# ------------------------------------------------------------

with open("MLR_Modell.pkl", "rb") as f:
    reg = pickle.load(f)


# ------------------------------------------------------------
# Read dataset for city and country encoding
# ------------------------------------------------------------

df = pd.read_csv("data.csv")

# Use exactly the same category encoding as main.py
CITY_MAPPING = {
    name: code
    for code, name in enumerate(
        df["city"].astype("category").cat.categories
    )
}

COUNTRY_MAPPING = {
    name: code
    for code, name in enumerate(
        df["country"].astype("category").cat.categories
    )
}


# ------------------------------------------------------------
# Get feature names from trained model
# ------------------------------------------------------------

FEATURE_ORDER = list(reg.feature_names_in_)


# ------------------------------------------------------------
# Flask application
# ------------------------------------------------------------

app = Flask(__name__)


# ------------------------------------------------------------
# Home page
# ------------------------------------------------------------

@app.route("/")
def main_page():
    return render_template("index.html")


# ------------------------------------------------------------
# Prediction
# ------------------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    try:

        form = request.form

        # Get city
        city_name = form["city"]

        if city_name not in CITY_MAPPING:
            raise ValueError("Invalid city selected")

        city_code = CITY_MAPPING[city_name]

        # Get country
        country_name = form["country"]

        if country_name not in COUNTRY_MAPPING:
            raise ValueError("Invalid country selected")

        country_code = COUNTRY_MAPPING[country_name]

        # ----------------------------------------------------
        # Get input values
        # ----------------------------------------------------

        row = {

            "bedrooms": float(form["bedrooms"]),
            "bathrooms": float(form["bathrooms"]),
            "sqft_living": float(form["sqft_living"]),
            "sqft_lot": float(form["sqft_lot"]),
            "floors": float(form["floors"]),
            "waterfront": int(form["waterfront"]),
            "view": int(form["view"]),
            "condition": int(form["condition"]),
            "sqft_above": float(form["sqft_above"]),
            "sqft_basement": float(form["sqft_basement"]),
            "yr_built": int(form["yr_built"]),
            "yr_renovated": int(form["yr_renovated"]),

            "city": city_code,
            "country": country_code

        }

        # ----------------------------------------------------
        # Create DataFrame in training feature order
        # ----------------------------------------------------

        features = pd.DataFrame(
            0,
            index=[0],
            columns=FEATURE_ORDER
        )

        for column, value in row.items():

            if column in features.columns:
                features.loc[0, column] = value

        # Convert values to numeric
        features = features.astype(float)

        # ----------------------------------------------------
        # Predict house price
        # ----------------------------------------------------

        prediction = reg.predict(features)[0]

        prediction_text = f"{prediction:,.2f}"

        # ----------------------------------------------------
        # Display result
        # ----------------------------------------------------

        return render_template(
            "index.html",
            prediction_text=prediction_text
        )

    except ValueError as e:

        return render_template(
            "index.html",
            error=f"Invalid input: {str(e)}"
        )

    except KeyError as e:

        return render_template(
            "index.html",
            error=f"Missing input field: {str(e)}"
        )

    except Exception as e:

        return render_template(
            "index.html",
            error=f"Prediction error: {str(e)}"
        )


# ------------------------------------------------------------
# Run Flask application
# ------------------------------------------------------------

if __name__ == "__main__":

    app.run(debug=True)
