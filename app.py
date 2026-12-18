import os
from flask import Flask, jsonify, request
from google import genai
from google.genai import types

app = Flask(__name__)

# prompt.txt faylını oxuyur (tapılmasa, ehtiyat təlimatdan istifadə edir)
def load_system_prompt():
    try:
        with open("prompt.txt", "r", encoding="utf-8") as f:
            text = f.read().strip()
            if text:
                return text
    except FileNotFoundError:
        pass
    return (
        "Sən AL Business Güc Agentisən. "
        "Həmişə istifadəçinin yazdığı dildə aydın və praktik cavab ver."
    )

SYSTEM_PROMPT = load_system_prompt()
MAX_HISTORY = int(os.getenv("MAX_HISTORY", "8"))
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

def ask_llm(user_message, history=None):
    if client is None:
        raise RuntimeError("GEMINI_API_KEY Render Environment Variables-da tapılmadı.")

    contents = []
    if isinstance(history, list):
        for item in history[-MAX_HISTORY:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role", "user")
            if role == "assistant":
                role = "model"
            if role not in ("user", "model"):
                continue
            text = (item.get("content") or item.get("text") or "").strip()
            if text:
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=text)],
                    )
                )

    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )
    )

    response = client.models.generate_content(
        model=MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
        ),
    )
    return response.text or ""

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "ok",
        "service": "al-business-guc-agenti",
        "endpoints": ["/chat", "/make"]
    })

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    history = data.get("history") or []

    if not message:
        return jsonify({"error": "message sahəsi boş ola bilməz"}), 400

    try:
        reply = ask_llm(message, history)
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/make", methods=["POST"])
def make():
    data = request.get_json(silent=True) or {}
    task = (data.get("task") or data.get("message") or "").strip()

    if not task:
        return jsonify({"error": "task sahəsi boş ola bilməz"}), 400

    try:
        prompt = f"Aşağıdakı tapşırığı addım-addım və hazır nəticə şəklində yerinə yetir:\n\n{task}"
        result = ask_llm(prompt)
        return jsonify({"result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port)
