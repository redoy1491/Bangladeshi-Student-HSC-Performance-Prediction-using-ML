import pickle
import gradio as gr
import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "gender",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "M_Edu",
    "F_Edu",
    "M_Job",
    "F_Job",
    "relationship",
    "smoker",
    "tuition_fee",
    "time_friends",
    "ssc_result",
]

with open("random_search.pkl", "rb") as file:
    model = pickle.load(file)


def predict_gpa(
    gender,
    age,
    address,
    famsize,
    pstatus,
    m_edu,
    f_edu,
    m_job,
    f_job,
    relationship,
    smoker,
    tuition_fee,
    time_friends,
    ssc_result,
):
    """Predict HSC GPA (clipped to valid 0.00-5.00 scale) from student profile features."""
    input_df = pd.DataFrame(
        [[
            gender,
            age,
            address,
            famsize,
            pstatus,
            m_edu,
            f_edu,
            m_job,
            f_job,
            relationship,
            smoker,
            tuition_fee,
            time_friends,
            ssc_result,
        ]],
        columns=FEATURE_COLUMNS,
    )
    prediction = model.predict(input_df)[0]
    return f"Predicted HSC GPA: {np.clip(prediction, 0, 5):.2f}"


inputs = [
    gr.Radio(["M", "F"], value="M", label="Gender"),
    gr.Number(value=18, minimum=15, maximum=25, label="Age"),
    gr.Radio(["Urban", "Rural"], value="Urban", label="Address"),
    gr.Radio(["GT3", "LE3"], value="GT3", label="Family Size"),
    gr.Radio(["Together", "Apart"], value="Together", label="Parent Cohabitation Status"),
    gr.Slider(0, 4, step=1, value=2, label="Mother's Education (0-4)"),
    gr.Slider(0, 4, step=1, value=2, label="Father's Education (0-4)"),
    gr.Dropdown(
        ["At_home", "Health", "Other", "Services", "Teacher"],
        value="At_home",
        label="Mother's Job",
    ),
    gr.Dropdown(
        ["Business", "Farmer", "Health", "Services", "Teacher"],
        value="Services",
        label="Father's Job",
    ),
    gr.Radio(["Yes", "No"], value="No", label="In a Relationship"),
    gr.Radio(["Yes", "No"], value="No", label="Smoker"),
    gr.Number(value=70000, minimum=0, label="Annual Tuition Fee (BDT)"),
    gr.Slider(1, 5, step=1, value=3, label="Time Spent with Friends (1-5)"),
    gr.Number(value=4.20, minimum=1.0, maximum=5.0, step=0.01, label="SSC GPA (1.00-5.00)"),
]

app = gr.Interface(
    fn=predict_gpa,
    inputs=inputs,
    outputs=gr.Textbox(label="Prediction"),
    title="Bangladeshi Student HSC GPA Predictor",
    description="Predict Higher Secondary Certificate (HSC) GPA from demographic, family, and academic indicators using a tuned Random Forest pipeline.",
    examples=[
        ["M", 18, "Urban", "GT3", "Together", 3, 4, "Teacher", "Services", "No", "No", 85000, 2, 4.75],
        ["F", 18, "Rural", "LE3", "Together", 1, 2, "At_home", "Farmer", "No", "No", 42000, 3, 3.60],
    ],
)

if __name__ == "__main__":
    app.launch()
