from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Load only the trained pipeline model
model = joblib.load("logistic_model.pkl")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    # Values from HTML
    dosage = float(request.form["dosage"])
    price = float(request.form["price"])

    # Input dataframe (29 features expected by the pipeline)
    input_data = pd.DataFrame({
        'Dosage_mg': [dosage],
        'Price_Per_Unit': [price],
        'Production_Cost': [15],
        'Marketing_Spend': [50],
        'Clinical_Trial_Phase': [3],
        'Side_Effect_Severity_Score': [4],
        'Abuse_Potential_Score': [2],
        'Prescription_Rate': [70],
        'Hospital_Distribution_Percentage': [40],
        'Pharmacy_Distribution_Percentage': [50],
        'Annual_Sales_Volume': [100000],
        'Regulatory_Risk_Score': [3],
        'Approval_Time_Months': [12],
        'Patent_Duration_Years': [10],
        'R&D_Investment_Million': [5],
        'Competitor_Count': [8],
        'Recall_History_Count': [0],
        'Adverse_Event_Reports': [5],
        'Drug_Form': ['Tablet'],
        'Therapeutic_Class': ['Antibiotic'],
        'Manufacturing_Region': ['North'],
        'Requires_Cold_Storage': ['No'],
        'OTC_Flag': ['Yes'],
        'High_Risk_Substance': ['No'],
        'Insurance_Coverage_Percentage': [80],
        'Export_Percentage': [25],
        'Online_Sales_Percentage': [30],
        'Brand_Reputation_Score': [8],
        'Doctor_Recommendation_Rate': [85]
    })

    # Pipeline handles preprocessing automatically
    prediction = model.predict(input_data)

    return render_template(
        "index.html",
        prediction_text=f"Predicted Drug Class : {prediction[0]}"
    )


if __name__ == "__main__":
    app.run(debug=True)