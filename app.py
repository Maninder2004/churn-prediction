from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

# 🔹 Load model and accuracy
data = pickle.load(open("model.pkl", "rb"))
model = data["model"]
accuracy = data["accuracy"]

@app.route("/")
def home():
    return "Churn Prediction API Running"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        tenure = float(data.get("tenure", 0))
        monthly_charges = float(data.get("MonthlyCharges", 0))

        prediction = model.predict([[tenure, monthly_charges]])[0]
        probability = model.predict_proba([[tenure, monthly_charges]])[0][1]

        return jsonify({
            "churn": int(prediction),
            "probability": float(probability),
            "accuracy": float(accuracy)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)