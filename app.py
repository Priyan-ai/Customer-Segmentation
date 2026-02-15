from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("customer_cluster_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = [
        int(request.form["Gender"]),
        int(request.form["Ever_Married"]),
        int(request.form["Age"]),
        int(request.form["Graduated"]),
        int(request.form["Profession"]),
        float(request.form["Work_Experience"]),
        int(request.form["Spending_Score"]),
        int(request.form["Family_Size"])
    ]

    data = np.array(data).reshape(1, -1)
    cluster = model.predict(data)[0]

    return f"Customer belongs to Cluster: {cluster}"

if __name__ == "__main__":
    app.run(debug=True)
