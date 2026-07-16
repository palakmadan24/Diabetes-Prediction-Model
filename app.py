import os
import gradio as gr
import joblib

# Load the trained model
model = joblib.load("diabetes_prediction_model.pkl")

# Prediction function
def predict_diabetes(pregnancies, glucose, insulin, bmi, age):

    prediction = model.predict([[pregnancies, glucose, insulin, bmi, age]])

    if prediction[0] == 1:
        return " The person is likely to have Diabetes."
    else:
        return " The person is NOT likely to have Diabetes."

# Gradio Interface
interface = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="Age"),
    ],
    outputs=gr.Text(label="Prediction"),
    title="🩺 Diabetes Prediction System",
    description="Enter patient details to predict diabetes."
)

if __name__ == "__main__":
    interface.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )