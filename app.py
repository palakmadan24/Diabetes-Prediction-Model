import gradio as gr
import joblib
import numpy as np

# Load the trained model
model = joblib.load("diabetes_prediction_model.pkl")


def predict_diabetes(pregnancies, glucose, insulin, bmi, age):
    input_data = np.array([[pregnancies, glucose, insulin, bmi, age]])

    prediction = model.predict(input_data)

    if prediction[0] == 1:
        return "⚠️ The person is likely to have Diabetes."
    else:
        return "✅ The person is NOT likely to have Diabetes."


demo = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="Age"),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="🩺 Diabetes Prediction System",
    description="Enter patient details to predict whether the person is likely to have diabetes.",
)

demo.launch()