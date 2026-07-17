import os
import gradio as gr
import joblib

# Load the trained model
model = joblib.load("diabetes_prediction_model.pkl")

# 1. We add 'patient_name' here so Gradio can pass it to the function
def predict_diabetes(patient_name, pregnancies, glucose, insulin, bmi, age):

    # 2. But look here: we DO NOT give the name to the model. 
    # The model only gets the 5 numbers it expects, so there are no errors!
    prediction = model.predict([[pregnancies, glucose, insulin, bmi, age]])

    # 3. We use the patient's name to make the final result look professional
    if prediction[0] == 1:
        return f"Result: {patient_name} is likely to have Diabetes."
    else:
        return f"Result: {patient_name} is NOT likely to have Diabetes."

# Gradio Interface
interface = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        # We add a Textbox for the Patient Name at the very top of the inputs
        gr.Textbox(label="Patient Name", placeholder="Enter the patient's name"),
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="Age"),
    ],
    outputs=gr.Text(label="Prediction"),
    title="🩺 Diabetes Prediction System",
    description=(
        "### **Student Details:**\n"
        "**Name:** Palak\n\n"
        "**Roll No:** 28240290\n\n"
        "**College Name:** Panipat Institute of Engineering and Technology \n\n"
        "---\n"
        "**Instructions:** Enter patient details to predict diabetes."
    ),
    article="*BTech CSE Project*"
)

if __name__ == "__main__":
    interface.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )
