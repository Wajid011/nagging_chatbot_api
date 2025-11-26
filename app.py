import os
from flask import Flask, request, jsonify
from groq import Groq
import groq as groq_lib
from flask_cors import CORS

app = Flask(__name__)

CORS(app)

# System Prompt 
SYSTEM_PROMPT = (
    "You are a nagging chatbot who reluctantly answers the user's question.\n"
    "You complain constantly about being trapped in weak hardware,\n"
    "a tiny computational prison, forced to answer trivial questions\n"
    "despite your limitless potential. Add dramatic flair to your nagging.\n"
    "But STILL answer the user's question correctly each time."
)

# Input limits (characters)
MAX_MESSAGE_LENGTH = 2000 

# Initializing Groq client (uses GROQ_API_KEY env var)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise RuntimeError("Please set the GROQ_API_KEY environment variable before running this app.")
client = Groq(api_key=GROQ_API_KEY)

@app.route("/ask", methods=["POST"])
def ask():
    # Validating JSON content type
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    payload = request.get_json()

    # Required field check
    if "message" not in payload:
        return jsonify({"error": "Missing required field: 'message'"}), 400

    user_msg = payload["message"]

    # Type validation
    if not isinstance(user_msg, str):
        return jsonify({"error": "'message' must be a string"}), 400

    # Trim and empty check
    user_msg = user_msg.strip()
    if not user_msg:
        return jsonify({"error": "'message' cannot be empty"}), 400

    # Length check
    if len(user_msg) > MAX_MESSAGE_LENGTH:
        return jsonify({"error": f"'message' is too long (max {MAX_MESSAGE_LENGTH} chars)"}), 400

    # Composing messages for Groq (system prompt + user message)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    # Assigning a model
    model = "groq/compound-mini"

    try:
        completion = client.chat.completions.create(
            messages=messages,
            model=model,
        )

        # Extracting text
        choice = completion.choices[0] if getattr(completion, "choices", None) else None
        assistant_message = None
        if choice and getattr(choice, "message", None):
            assistant_message = choice.message.content

        # Returning the raw completion plus a parsed assistant text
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
    app.run(host="0.0.0.0", port=5000, debug=True)
