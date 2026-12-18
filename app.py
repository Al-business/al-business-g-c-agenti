import os
from flask import Flask, jsonify, request
from openai import OpenAI

app = Flask(__name__)

# prompt.txt faylını oxuyur (fayl tapılmasa, ehtiyat təlimatdan istifadə edir)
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
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def ask_llm(user_message, history=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if isinstance(history, list):
        messages.extend(history[-MAX_HISTORY:])

    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
    )
    return response.choices[0].message.content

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
