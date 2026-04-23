from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# ======================
# LOAD MODEL FILES
# ======================
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# ======================
# HOME PAGE
# ======================
@app.route("/")
def home():
    return render_template("index.html", features=features)

# ======================
# PREDICTION
# ======================
@app.route("/predict", methods=["POST"])
def predict():
    data = []

    for f in features:
        val = request.form.get(f)

        # HANDLE EMPTY INPUT
        if val is None or val == "":
            val = 0

        data.append(float(val))

    # CONVERT TO ARRAY
    data = np.array(data).reshape(1, -1)

    # SCALE
    data = scaler.transform(data)

    # PREDICT PROBABILITY
    prob = model.predict_proba(data)[0][1]

    # DECISION LOGIC
    if prob < 0.3:
        result = "Healthy"
    elif prob < 0.7:
        result = "Moderate"
    else:
        result = "High Risk"

    return render_template(
        "result.html",
        result=result,
        score=round(prob, 2)
    )

# ======================
# RUN APP
# ======================
if __name__ == "__main__":
    app.run(debug=True)