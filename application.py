# Import the Flask class from the flask module
#from flask import Flask, render_template, request
from flask import Flask, render_template, request
import numpy as np

import pandas as pd
import pickle

model = pickle.load(open('LinearRegressionModel.pkl', 'rb'))


# Create a Flask web application instance
# __name__ is a special variable that tells Flask where to find templates, static files, etc.
#__name__: This is a special built-in Python variable.It holds the name of the current file.
app = Flask(__name__)
car=pd.read_csv('Cleaned_Car_data.csv')

# Define a route for the homepage ('/')
# This means: when someone visits http://127.0.0.1:5000/, the function below will run
@app.route('/')
def index():
    companies = sorted(car['company'].unique())
    car_models = sorted(car['name'].unique())
    years = sorted(car['year'].unique(), reverse=True)
    fuel_types = car['fuel_type'].unique()
    # This is what will be shown in the browser when visiting the homepage
    return render_template('index.html', companies = companies, car_models = car_models, years = years, fuel_types = fuel_types)

#/predit will run predit function and POST sends data to the server=> submits the form
@app.route('/predict', methods=['POST'])
def predict():
    company = request.form.get('car_company')
    car_model = request.form.get('car_models')
    year = int(request.form.get('year'))
    fuel_type= request.form.get('fuel_type')
    driven= int(request.form.get('kilo_driven'))
    #print(company, car_model, year, fuel_type, kms_driven)
    prediction=model.predict(pd.DataFrame(columns=['name', 'company', 'year', 'kms_driven', 'fuel_type'],
                              data=np.array([car_model,company,year,driven,fuel_type]).reshape(1, 5)))
    return str(np.round(prediction[0],2))


# This part ensures the Flask app only runs when this file is executed directly
# It will NOT run if this file is imported into another script
if __name__ == "__main__":
    # Start the Flask development server
    # debug=True enables:
    # - automatic reload when you save changes
    # - detailed error messages in the browser
    app.run(debug=True)