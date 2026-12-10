"""Backend for the "chat with my AI version" feature.

Serves a persona chatbot driven by the prompthandler package. Credentials come
from the environment (or a local .env) - nothing secret is committed.

Environment:
    OPENAI_API_KEY     required
    FLASK_SECRET_KEY   recommended (random); a per-process key is used if unset
    FLASK_DEBUG        set to 1 for local debugging only
"""

import os
import secrets

from flask import Flask, jsonify, render_template, request, session
import dotenv
from prompthandler import PromptHandler

dotenv.load_dotenv()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

app = Flask(__name__)
# A stable key keeps sessions valid across restarts; fall back to a random
# per-process key (sessions reset on restart) rather than None, which breaks
# signing. Never hardcode a real key here.
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)

PERSONA_PATH = os.path.join(os.path.dirname(__file__), "static", "persona.txt")


def new_chat_model():
    # One model per request: a single shared instance would mix together the
    # conversations of concurrent visitors.
    return PromptHandler(api_key=OPENAI_API_KEY)


@app.route("/")
def index():
    history = session.get("message_history")
    if history:
        return render_template("index.html", history=history["messages"])
    return render_template("index.html")


@app.route("/process-command", methods=["POST"])
def answer():
    data = request.get_json(silent=True) or {}
    command = data.get("command")
    if not isinstance(command, str) or not command.strip():
        return jsonify({"error": "No command provided"}), 400

    chat_model = new_chat_model()
    base_history = session.get("message_history")
    if base_history:
        chat_model.load(base_history)
    else:
        with open(PERSONA_PATH, "r") as f:
            summary = f.read()
        chat_model.add_system(
            f"Hey this is the summary of the person {summary} "
            "Now pretend that you are that person",
            to_head=True,
        )

    try:
        reply = chat_model.get_completion(message=command, update_history=True)
    except Exception:
        app.logger.exception("Completion failed")
        return jsonify({"error": "Sorry, something went wrong. Please try again."}), 502

    session["message_history"] = chat_model.dump()
    return jsonify({"output": reply})


if __name__ == "__main__":
    # Debug + 0.0.0.0 exposes an interactive console; keep it opt-in and local.
    debug = os.environ.get("FLASK_DEBUG") == "1"
    app.run(debug=debug, host="127.0.0.1" if debug else "0.0.0.0", port=int(os.environ.get("PORT", "5000")))
