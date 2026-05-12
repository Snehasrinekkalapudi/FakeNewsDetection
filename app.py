from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load('model/model.pkl')

vectorizer = joblib.load('model/vectorizer.pkl')

@app.route('/', methods=['GET', 'POST'])
def home():

    prediction = ""

    if request.method == 'POST':

        news = request.form['news']

        vector = vectorizer.transform([news])

        result = model.predict(vector)

        prediction = "Real News" if result[0] == 1 else "Fake News"

    return render_template(
        'index.html',
        prediction=prediction
    )

if __name__ == "__main__":
    app.run(debug=True)