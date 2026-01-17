import gradio as gr
import pandas as pd
import pickle
import numpy as np


#load the model
with open('random_search.pkl','rb') as file:
    model = pickle.load(file)

#main logic
def predict_gpa(gender, age, address, famsize, pstatus, m_edu, f_edu,
       m_job, f_job, relationship, smoker, tuition_fee,
       time_friends, ssc_result):
    
    columns = [
    'gender',
    'age',
    'address',
    'famsize',
    'Pstatus',
    'M_Edu',
    'F_Edu',
    'M_Job',
    'F_Job',
    'relationship',
    'smoker',
    'tuition_fee',
    'time_friends',
    'ssc_result'
]

    
    input_df = pd.DataFrame([[ 
        gender, age, address, famsize, pstatus,
        m_edu, f_edu, m_job, f_job,
        relationship, smoker, tuition_fee,
        time_friends, ssc_result
        ]], columns=columns)

    

    
    #prediction
    prediction = model.predict(input_df)[0]

    #cliping
    return f'Predicted HSC result: {np.clip(prediction,0,5):.2f}'


inputs = [
    gr.Radio(['M', 'F'], label='Gender'),
    gr.Number(value=18, label='Age'),
    gr.Radio(['Urban', 'Rural'], label='Address'),
    gr.Radio(['GT3', 'LE3'], label='Family Size'),
    gr.Radio(['Together', 'Apart'], label='Parent Status'),
    gr.Slider(0, 4, step=1, label="Mother's Education"),
    gr.Slider(0, 4, step=1, label="Father's Education"),
    gr.Dropdown(['At home', 'Health', 'Others', 'Services', 'Teacher'], label="Mother's Job"),
    gr.Dropdown(['Health', 'Others', 'Services', 'Teacher', 'Business', 'Farmer'], label="Father's Job"),
    gr.Radio(['Yes', 'No'],label='Relationship'),
    gr.Radio(['Yes', 'No'], label='Smoker'),
    gr.Number(label='Tuition Fee'),
    gr.Slider(0, 10, step=1, label='Time with Friends'),
    gr.Number(label='SSC Result')
]

#interface
app = gr.Interface(
    fn = predict_gpa,
    inputs = inputs,
    outputs = 'text',
    title='HSC result Predictor'
)

#launch
app.launch(share = True)