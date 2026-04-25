from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

def convert(val):
    return 1 if val.lower() == 'yes' else 0

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    furnishing = request.form['furnishing'].lower()

    semi = 1 if furnishing == 'semi-furnished' else 0
    unfurnished = 1 if furnishing == 'unfurnished' else 0

    features = [
        float(request.form['area']),
        int(request.form['bedrooms']),
        int(request.form['bathrooms']),
        int(request.form['stories']),
        convert(request.form['mainroad']),
        convert(request.form['guestroom']),
        convert(request.form['basement']),
        convert(request.form['hotwaterheating']),
        convert(request.form['airconditioning']),
        int(request.form['parking']),
        convert(request.form['prefarea']),
        semi,
        unfurnished
    ]

    prediction = model.predict([features])

    return render_template('index.html',
        prediction_text=f"Estimated Price: ₹ {int(prediction[0])}"
    )

if __name__ == "__main__":
    app.run(debug=True)