
from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load trained ML model
model = joblib.load("personality_model.pkl")


def calculate_scores(answers):
    scores = {
        "Extraversion": np.mean([answers[0], answers[1], answers[17]]),
        "Conscientiousness": np.mean([answers[2], answers[3], answers[4]]),
        "Emotional_Stability": np.mean([answers[5], answers[6], answers[7]]),
        "Openness": np.mean([answers[8], answers[9], answers[10]]),
        "Agreeableness": np.mean([answers[11], answers[12], answers[13]]),
        "Self_Efficacy": np.mean([answers[14], answers[15], answers[16]])
    }
    return scores


def predict_personality(scores):
    input_data = pd.DataFrame([scores])
    prediction = model.predict(input_data)
    return int(prediction[0])


def get_personality_interpretation(scores):
    descriptions = {
        "Extraversion": {
            "High": "You enjoy social interaction and group activities.",
            "Low": "You may prefer quiet environments and individual activities."
        },
        "Conscientiousness": {
            "High": "You show good planning, responsibility and time management.",
            "Low": "You may benefit from improving planning and task management."
        },
        "Emotional_Stability": {
            "High": "You generally manage pressure and emotions effectively.",
            "Low": "You may find stressful situations challenging."
        },
        "Openness": {
            "High": "You show curiosity and interest in exploring new ideas.",
            "Low": "You may prefer familiar ideas and activities."
        },
        "Agreeableness": {
            "High": "You value cooperation, empathy and understanding others.",
            "Low": "You may have a more independent approach to opinions and disagreements."
        },
        "Self_Efficacy": {
            "High": "You show confidence in your ability to complete difficult tasks.",
            "Low": "You may benefit from building confidence through practice."
        }
    }

    result = {}

    for trait, score in scores.items():
        level = "High" if score >= 3 else "Low"
        result[trait] = descriptions[trait][level]

    return result


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/assessment")
def assessment():
    return render_template("assessment.html")


@app.route("/result", methods=["POST"])
def result():
    answers = [
        int(request.form.get(f"q{i}"))
        for i in range(18)
    ]

    scores = calculate_scores(answers)
    cluster = predict_personality(scores)
    interpretations = get_personality_interpretation(scores)

    table = "<table><tr><th>Trait</th><th>Score</th></tr>"

    for trait, score in scores.items():
        table += f"<tr><td>{trait.replace('_', ' ')}</td><td>{score:.2f}</td></tr>"

    table += "</table>"

    return render_template(
        "result.html",
        scores_table=table,
        cluster=cluster,
        interpretations=interpretations
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
