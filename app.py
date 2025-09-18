# app.py

import numpy as np
import joblib
import gradio as gr
import tensorflow as tf
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
# Load trained model and scaler
model = tf.keras.models.load_model("ann_model.h5")
scaler = joblib.load("scaler.save")

# Load original dataset for evaluation (optional)
def predict_churn(CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary):
    # Prepare user input
    input_data = np.array([[CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary]])
    input_scaled = scaler.transform(input_data)  # Only transform user input

    # Predict probability
    prob = model.predict(input_scaled)[0][0]
    prediction = int(prob > 0.5)

    return f"Prediction: {'Exited' if prediction == 1 else 'Stayed'} (Probability: {prob:.2f})"

# Gradio interface
inputs = [
    gr.Number(label="CreditScore"),
    gr.Number(label="Geography (0-France/1-Germany/2-Spain)"),
    gr.Number(label="Gender (0-Female/1-male)"),
    gr.Number(label="Age"),
    gr.Number(label="Tenure"),
    gr.Number(label="Balance"),
    gr.Number(label="NumOfProducts"),
    gr.Number(label="HasCrCard (0/1)"),
    gr.Number(label="IsActiveMember (0/1)"),
    gr.Number(label="EstimatedSalary")
]

outputs = [
    gr.Textbox(label="Prediction")
]

# Launch the app
gr.Interface(
    fn=predict_churn,
    inputs=inputs,
    outputs=outputs,
    title="Bank Churn Prediction ANN",
    description="Enter customer details to predict if they are likely to exit the bank."
).launch(share=True)