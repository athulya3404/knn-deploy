from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model
model,scaler,encoder = pickle.load(open("models/knn_model.pkl","rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict",methods=["POST"])
def predict():

    height = float(request.form["height"])
    weight = float(request.form["weight"])

    data = np.array([[height,weight]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    result = encoder.inverse_transform(prediction)

    return render_template("index.html",
           prediction_text="Prediction : {}".format(result[0]))

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5000)