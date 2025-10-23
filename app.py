import gradio as gr
import pandas as pd
import joblib
import numpy as np

# Load saved models and preprocessors
ada_model = joblib.load("best_ada_model.pkl")
pt = joblib.load("power_transformer.pkl")
scaler = joblib.load("scaler.pkl")

# Feature lists
all_features = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 
                'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
                'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4',
                'BILL_AMT5', 'BILL_AMT6', 'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3',
                'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

cols_to_transform = ['LIMIT_BAL','BILL_AMT1', 'BILL_AMT2',
                     'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6', 
                     'PAY_AMT1','PAY_AMT2', 'PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']

numeric_cols = ['LIMIT_BAL', 'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4',
       'BILL_AMT5', 'BILL_AMT6', 'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3',
       'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

# Prediction function
def predict_credit_risk(*inputs):
    # Convert inputs to DataFrame
    input_df = pd.DataFrame([inputs], columns=all_features)
    
    # Apply PowerTransformer
    input_df[cols_to_transform] = pt.transform(input_df[cols_to_transform])
    
    # Apply StandardScaler
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])
    
    # Make prediction
    pred = ada_model.predict(input_df)[0]
    pred_prob = ada_model.predict_proba(input_df)[0][1]  # probability of class 1
    
    return f"Prediction: {'Default' if pred==1 else 'No Default'}", f"Probability of Default: {pred_prob:.2f}"

# Create Gradio interface
inputs = []
for feature in all_features:
    if feature in ['SEX', 'EDUCATION', 'MARRIAGE', 'PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']:
        # Use slider for integer/categorical inputs
        inputs.append(gr.Number(label=feature, value=0))
    else:
        # Use slider for numeric inputs
        inputs.append(gr.Number(label=feature, value=0))

iface = gr.Interface(
    fn=predict_credit_risk,
    inputs=inputs,
    outputs=[gr.Textbox(label="Prediction"), gr.Textbox(label="Probability")],
    title="Credit Card Default Prediction",
    description="Predict whether a customer will default using a trained AdaBoost model."
)

if __name__ == "__main__":
    iface.launch()
