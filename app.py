import gradio as gr
import joblib

# Load the trained model
model = joblib.load("myFirstModel.pkl")

# Prediction function
def predict(size):
    prediction = model.predict([[size]])
    return float(prediction[0])

# Create Gradio interface
demo = gr.Interface(
    fn=predict,
    inputs=gr.Number(label="Property Size"),
    outputs=gr.Number(label="Predicted Rent"),
    title="🏠 Property Rent Predictor",
    description="Enter the property size to predict the estimated rent."
)

# Launch the app
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
