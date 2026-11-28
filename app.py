from flask import Flask, request, jsonify, render_template
from prediction_api import predict_news

app = Flask(__name__)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# News prediction API
@app.route("/api/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True) or {}

        if not isinstance(data, dict):
            return jsonify({
                "success": False,
                "error": "Request body must be a JSON object."
            }), 400

        news = data.get("news", "")

        if not isinstance(news, str) or not news.strip():
            return jsonify({
                "success": False,
                "error": "Please enter some news text."
            }), 400

        if len(news) > 20000:
            return jsonify({
                "success": False,
                "error": "News text is too long."
            }), 400

        result = predict_news(news)

        return jsonify({
            "success": True,
            **result
        })

    except Exception:
        app.logger.exception("Prediction error")

        return jsonify({
            "success": False,
            "error": "Prediction service is unavailable."
        }), 500


if __name__ == "__main__":
    app.run(debug=True)
