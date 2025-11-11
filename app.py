from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("salary_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    experience = float(request.form['experience'])
    age = float(request.form['age'])

    prediction = model.predict(np.array([[experience, age]]))
    salary = round(prediction[0], 2)

    return render_template('index.html', prediction_text=f'💰 Predicted Salary: ₹{salary}')

if __name__ == "__main__":
    app.run(debug=True)