from flask import Flask, render_template, request, jsonify
import json
import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)

# Load intents
with open("intents.json") as f:
    data = json.load(f)

texts = []
labels = []

for intent in data["intents"]:
    for p in intent["patterns"]:
        texts.append(p)
        labels.append(intent["tag"])

# Train AI
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = LogisticRegression()
model.fit(X, labels)

def chatbot_response(user_input):
    X_test = vectorizer.transform([user_input])
    tag = model.predict(X_test)[0]

    for intent in data["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_msg = request.json["message"]
    bot_msg = chatbot_response(user_msg)
    return jsonify({"reply": bot_msg})

if __name__ == "__main__":
    app.run(debug=True)