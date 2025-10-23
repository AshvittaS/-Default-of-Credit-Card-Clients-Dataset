import gradio as gr
import pandas as pd
import joblib

# Load trained AdaBoost model and preprocessors
ada_model = joblib.load("best_ada_model.pkl")
pt = joblib.load("power_transformer.pkl")
scaler = joblib.load("scaler.pkl")

# Selected features
selected_features = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE', 'PAY_0', 'PAY_2',
                     'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6', 'BILL_AMT1', 'BILL_AMT2',
                     'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6', 'PAY_AMT1',
                     'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6']

# Columns for Yeo-Johnson transformation
bill_pay_cols = ['LIMIT_BAL','BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6',
                 'PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']

# Numeric columns to scale
numeric_cols = ['LIMIT_BAL','AGE','BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4',
                'BILL_AMT5','BILL_AMT6','PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']

def predict_default(*args):
    # Map inputs to DataFrame
    df = pd.DataFrame([args], columns=selected_features)

    # Apply Yeo-Johnson transformation to bill/pay columns
    df[bill_pay_cols] = pt.transform(df[bill_pay_cols])

    # Standard scaling for numeric columns
    df[numeric_cols] = scaler.transform(df[numeric_cols])

    # Predict
    pred = ada_model.predict(df)[0]
    pred_prob = ada_model.predict_proba(df)[0][1]

    return {
        "Default Prediction": "Yes" if pred==1 else "No",
        "Probability of Default": round(pred_prob, 3)
    }

# Define Gradio inputs
inputs = [
    gr.Number(label='LIMIT_BAL', value=50000),
    gr.Dropdown(choices=[1,2], label='SEX', value=1),              # 1=Male, 2=Female
    gr.Dropdown(choices=[1,2,3,4], label='EDUCATION', value=2),
    gr.Dropdown(choices=[1,2,3], label='MARRIAGE', value=1),
    gr.Number(label='AGE', value=30),
]

# Add payment status columns PAY_0 to PAY_6
for col in ['PAY_0','PAY_2','PAY_3','PAY_4','PAY_5','PAY_6']:
    inputs.append(gr.Number(label=col, value=0))

# Add bill amount and pay amount columns
for col in ['BILL_AMT1','BILL_AMT2','BILL_AMT3','BILL_AMT4','BILL_AMT5','BILL_AMT6',
            'PAY_AMT1','PAY_AMT2','PAY_AMT3','PAY_AMT4','PAY_AMT5','PAY_AMT6']:
    inputs.append(gr.Number(label=col, value=0))

# Define outputs
outputs = [
    gr.Textbox(label="Default Prediction"),
    gr.Number(label="Probability of Default")
]

# Create Gradio interface
iface = gr.Interface(
    fn=predict_default,
    inputs=inputs,
    outputs=outputs,
    title="Credit Card Default Prediction",
    description="Predict whether a customer will default based on selected features."
)

if __name__ == "__main__":
    iface.launch()
