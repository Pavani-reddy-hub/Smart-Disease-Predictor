from flask import Flask, request, render_template_string, send_file
import numpy as np
import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from fpdf import FPDF

app = Flask(__name__)

# =======================
# SAFE CONVERSION
# =======================
def safe_float(value):
    try:
        return float(value)
    except:
        return 0.0

# =======================
# TRAIN MODEL (AUTO)
# =======================
model_file = "model.pkl"

if not os.path.exists(model_file):
    data = pd.DataFrame({
        'age':[45,50,60,35,55,40],
        'gender':[1,0,1,0,1,0],
        'bp':[130,120,140,110,150,120],
        'cholesterol':[230,200,260,180,270,210],
        'sugar':[1,0,1,0,1,0],
        'heart_rate':[80,75,85,70,90,72],
        'bmi':[28,25,30,22,32,24],
        'smoking':[1,0,1,0,1,0],
        'exercise':[0,1,0,1,0,1],
        'disease':[1,0,1,0,1,0]
    })

    X = data.drop("disease", axis=1)
    y = data["disease"]

    model = RandomForestClassifier()
    model.fit(X, y)

    pickle.dump(model, open(model_file, "wb"))

model = pickle.load(open(model_file, "rb"))

# =======================
# HISTORY FILE
# =======================
history_file = "patients.csv"
if not os.path.exists(history_file):
    pd.DataFrame(columns=[
        "age","gender","bp","cholesterol","sugar",
        "heart_rate","bmi","smoking","exercise",
        "risk","probability","score"
    ]).to_csv(history_file, index=False)

# =======================
# HTML UI
# =======================
html = """
<!DOCTYPE html>
<html>
<head>
<title>AI Disease Prediction System</title>
<style>
body {font-family: Arial; background:#eef2f3;}
.container {background:white; width:500px; margin:20px auto; padding:20px; border-radius:10px;}
input,select {width:95%; padding:8px; margin:5px;}
button {background:#007bff; color:white; padding:10px; border:none;}
.card {padding:10px; margin-top:10px; border-radius:5px;}
.low{background:#d4edda;}
.medium{background:#fff3cd;}
.high{background:#f8d7da;}
.bar {background:#ddd; height:20px;}
.fill {height:20px;}
</style>
</head>
<body>

<div class="container">
<h2>🧠 AI Disease Prediction System</h2>

<form method="POST">

<input name="age" type="number" placeholder="Age" required>

<select name="gender" required>
<option value="1">Male</option>
<option value="0">Female</option>
</select>

<input name="bp" type="number" placeholder="Blood Pressure" required>
<input name="cholesterol" type="number" placeholder="Cholesterol" required>

<select name="sugar" required>
<option value="1">High Sugar</option>
<option value="0">Normal</option>
</select>

<input name="heart_rate" type="number" placeholder="Heart Rate" required>
<input name="bmi" type="number" placeholder="BMI" required>

<select name="smoking" required>
<option value="1">Smoker</option>
<option value="0">Non-Smoker</option>
</select>

<select name="exercise" required>
<option value="1">Exercise</option>
<option value="0">No Exercise</option>
</select>

<button>Predict</button>
</form>

{% if result %}
<div class="card {{level}}">
<h3>{{result}}</h3>
<p><b>Risk:</b> {{prob}}%</p>
<p><b>Health Score:</b> {{score}} / 100</p>

<div class="bar">
<div class="fill {{level}}" style="width:{{prob}}%"></div>
</div>

<p><b>AI Explanation:</b> {{explain}}</p>
<p><b>Advice:</b> {{advice}}</p>

<a href="/download"><button>⬇ Download Report</button></a>
</div>
{% endif %}

</div>
</body>
</html>
"""

# =======================
# PDF GENERATOR (FIXED)
# =======================
def create_pdf(data):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)

    for key, value in data.items():
        pdf.cell(200, 10, text=f"{key}: {value}", new_x="LMARGIN", new_y="NEXT")

    file = "report.pdf"
    pdf.output(file)
    return file

# =======================
# GLOBAL REPORT
# =======================
last_report = {}

# =======================
# ROUTE
# =======================
@app.route("/", methods=["GET", "POST"])
def home():
    global last_report

    if request.method == "POST":

        # INPUT DATA
        data = [
            safe_float(request.form["age"]),
            safe_float(request.form["gender"]),
            safe_float(request.form["bp"]),
            safe_float(request.form["cholesterol"]),
            safe_float(request.form["sugar"]),
            safe_float(request.form["heart_rate"]),
            safe_float(request.form["bmi"]),
            safe_float(request.form["smoking"]),
            safe_float(request.form["exercise"])
        ]

        # FIXED PREDICTION (NO WARNING)
        feature_names = [
            'age','gender','bp','cholesterol','sugar',
            'heart_rate','bmi','smoking','exercise'
        ]

        input_df = pd.DataFrame([data], columns=feature_names)

        pred = model.predict(input_df)[0]
        prob = model.predict_proba(input_df)[0][1] * 100
        prob = round(prob, 2)

        score = int(100 - prob)

        explain = "High BP & cholesterol increased risk" if prob > 50 else "Normal health indicators"

        if prob < 40:
            level = "low"
            result = "Low Risk"
            advice = "Maintain healthy lifestyle"
        elif prob < 70:
            level = "medium"
            result = "Medium Risk"
            advice = "Improve habits"
        else:
            level = "high"
            result = "High Risk - Visit Doctor"
            advice = "Immediate care needed"

        # SAVE HISTORY
        df = pd.DataFrame([data + [result, prob, score]])
        df.to_csv(history_file, mode="a", header=False, index=False)

        last_report = {
            "Age": data[0],
            "BP": data[2],
            "Cholesterol": data[3],
            "Risk": result,
            "Probability": prob,
            "Score": score
        }

        return render_template_string(html,
                                      result=result,
                                      prob=prob,
                                      score=score,
                                      explain=explain,
                                      advice=advice,
                                      level=level)

    return render_template_string(html)

# =======================
# DOWNLOAD PDF
# =======================
@app.route("/download")
def download():
    file = create_pdf(last_report)
    return send_file(file, as_attachment=True)

# =======================
# RUN APP
# =======================
if __name__ == "__main__":
    app.run(debug=True)