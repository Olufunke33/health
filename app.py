from flask import Flask, request, render_template, current_app
import joblib
import pickle
import numpy as np
import os
import pandas as pd

app = Flask(__name__, template_folder = './templates')
# app = Flask(__name__)

# Encodings
enc = {"Group": {'Nondemented': 0, 'Demented': 1, 'Converted': 2},
"gender": {'M': 0, 'F': 1}
}

# Loading the Model
with open('model.pk', 'rb') as file: 
    model = pickle.load(file)


@app.route('/')
@app.route('/index')
def index(): 
    return render_template('index.html')

@app.route('/diagnose')
def diagnose(): 
    return render_template('diagnose.html') 

@app.route('/submit-options', methods=['POST'])
def handle_data():
       
    features = request.form.to_dict()
    features['gender'] = enc['gender'][features['gender']]
    curr_vars = list(features.values())
    curr_vars.insert(3, 0)

    final_features = pd.DataFrame(np.array([float(c) for c in curr_vars]).reshape(1, -1), columns = ['Visit', 'MR Delay', 'Hand','Age', 'EDUC', 'SES', 'MMSE', 'CDR', 'eTIV', 'nWBV', 'ASF','M/F'])

    prediction = model.predict(final_features)

    print(prediction[0])

    if int(prediction[0]) == 0:
        image_name = 'non-demented.jpg'
        prediction_text = '<strong> Based on the data provided, the prediction is: '+'</br> Non-demented</br>'+'</strong>'
    elif int(prediction[0]) == 2:
        image_name = 'dementia-1.jpg'
        prediction_text = '<strong> Based on the data provided, the prediction is:'+'Converted</br>'+'</strong>'
    elif int(prediction[0]) == 1:
        image_name = 'demented.jpg'
        prediction_text = '<strong> Based on the data provided, the prediction is:'+'Demented</br>'+'</strong>'

    prediction_html = f'<img src="/static/image/{image_name}" alt= "Prdiction image" width= "500" height = "400">'
    prediction_html = prediction_html + f'</br> <strong> {prediction_text}'
    
    return render_template("result.html", html_text = prediction_html)

@app.route('/about')
def about(): 
    return render_template('about.html') 

if __name__ == "__main__":
    app.run(debug=True)

#if __name__ == '__main__':
#    app.run(debug=True, port = 8000)
    
    
    
   