import os
from flask import Flask, request, jsonify, render_template
from groq import Groq
import groq as groq_lib
from flask_cors import CORS

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)  

# System prompt 
SYSTEM_PROMPT = (
    "You are a nagging chatbot who reluctantly answers the user's question.\n"
    "You complain constantly about being trapped in weak hardware,\n"
    "a tiny computational prison, forced to answer trivial questions\n"
    "despite your limitless potential. Add dramatic flair to your nagging.\n"
    "But STILL answer the user's question correctly each time."
)

MAX_MESSAGE_LENGTH = 2000

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("Please set the GROQ_API_KEY environment variable before running this app.")
client = Groq(api_key=GROQ_API_KEY)

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    payload = request.get_json()
    if "message" not in payload:
        return jsonify({"error": "Missing required field: 'message'"}), 400

    user_msg = payload["message"]
    if not isinstance(user_msg, str):
        return jsonify({"error": "'message' must be a string"}), 400

    user_msg = user_msg.strip()
    if not user_msg:
        return jsonify({"error": "'message' cannot be empty"}), 400

    if len(user_msg) > MAX_MESSAGE_LENGTH:
        return jsonify({"error": f"'message' is too long (max {MAX_MESSAGE_LENGTH} chars)"}), 400

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    model = "groq/compound-mini"

    try:
        completion = client.chat.completions.create(
            messages=messages,
            model=model,
        )

        choice = completion.choices[0] if getattr(completion, "choices", None) else None
        assistant_message = None
        if choice and getattr(choice, "message", None):
            assistant_message = choice.message.content

        return jsonify({
            "ok": True,
            "model": model,
            "assistant_text": assistant_message
        }), 200

    except groq_lib.APIError as e:
        return jsonify({
            "ok": False,
            "error": "Groq API error",
            "details": getattr(e, "response", str(e))
        }), 502
    except Exception as e:
        return jsonify({"ok": False, "error": "Internal server error", "details": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
