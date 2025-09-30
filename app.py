import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load trained ML model
model = joblib.load("emission_model.pkl")

@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json()

    features = [[
        data.get("electricity", 0),
        data.get("car", 0),
        data.get("flights", 0),
        data.get("waste", 0)
    ]]

    prediction = model.predict(features)[0]

    return jsonify({
        "inputs": data,
        "predicted_emissions": round(float(prediction), 2)
    })

if __name__ == "__main__":
    app.run(debug=True)
