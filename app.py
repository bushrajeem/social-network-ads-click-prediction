import gradio as gr
import pandas as pd
import pickle
import numpy as np

#load model
with open("social_network_ads_model.pkl", "rb") as f:
    model = pickle.load(f)

#main logic
def predict_click(gender, age, salary):
    input_df = pd.DataFrame([[gender, age, salary]],
                            columns=["Gender", "Age", "EstimatedSalary"])
    prob = model.predict_proba(input_df)[0][1]
    return f"Likely to Click Ad (Probability: {prob:.2f})" if prob >= 0.5 else f"Unlikely to Click Ad (Probability: {prob:.2f})"


#interface
app = gr.Interface(
    fn=predict_click,
    inputs=[
        gr.Dropdown(["Male", "Female"], label="Gender"),
        gr.Slider(18, 60, label="Age"),
        gr.Slider(0, 200000, step=1000, label="Estimated Salary")
    ],
    outputs="text",
    title="Social Network Ads Click Prediction"
)

#launch app
app.launch(share=True)