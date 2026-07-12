from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("logistic_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    input_data = pd.DataFrame({
        "Dosage_mg":[float(request.form["Dosage_mg"])],
        "Price_Per_Unit":[float(request.form["Price_Per_Unit"])],
        "Production_Cost":[float(request.form["Production_Cost"])],
        "Marketing_Spend":[float(request.form["Marketing_Spend"])],
        "Clinical_Trial_Phase":[int(request.form["Clinical_Trial_Phase"])],
        "Side_Effect_Severity_Score":[int(request.form["Side_Effect_Severity_Score"])],
        "Abuse_Potential_Score":[int(request.form["Abuse_Potential_Score"])],
        "Prescription_Rate":[float(request.form["Prescription_Rate"])],
        "Hospital_Distribution_Percentage":[float(request.form["Hospital_Distribution_Percentage"])],
        "Pharmacy_Distribution_Percentage":[float(request.form["Pharmacy_Distribution_Percentage"])],
        "Annual_Sales_Volume":[float(request.form["Annual_Sales_Volume"])],
        "Regulatory_Risk_Score":[int(request.form["Regulatory_Risk_Score"])],
        "Approval_Time_Months":[float(request.form["Approval_Time_Months"])],
        "Patent_Duration_Years":[float(request.form["Patent_Duration_Years"])],
        "R&D_Investment_Million":[float(request.form["R&D_Investment_Million"])],
        "Competitor_Count":[int(request.form["Competitor_Count"])],
        "Recall_History_Count":[int(request.form["Recall_History_Count"])],
        "Adverse_Event_Reports":[int(request.form["Adverse_Event_Reports"])],
        "Insurance_Coverage_Percentage":[float(request.form["Insurance_Coverage_Percentage"])],
        "Export_Percentage":[float(request.form["Export_Percentage"])],
        "Online_Sales_Percentage":[float(request.form["Online_Sales_Percentage"])],
        "Brand_Reputation_Score":[float(request.form["Brand_Reputation_Score"])],
        "Doctor_Recommendation_Rate":[float(request.form["Doctor_Recommendation_Rate"])],
        "Drug_Form":[request.form["Drug_Form"]],
        "Therapeutic_Class":[request.form["Therapeutic_Class"]],
        "Manufacturing_Region":[request.form["Manufacturing_Region"]],
        "Requires_Cold_Storage":[request.form["Requires_Cold_Storage"]],
        "OTC_Flag":[request.form["OTC_Flag"]],
        "High_Risk_Substance":[request.form["High_Risk_Substance"]]
    })

    prediction = model.predict(input_data)

    return render_template(
        "index.html",
        prediction_text=f"Predicted Drug Class : {prediction[0]}"
    )


if __name__ == "__main__":
    app.run(debug=True)