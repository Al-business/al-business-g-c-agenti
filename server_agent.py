import gc
import hashlib
import hmac
import os
import json
import datetime
import threading
from flask import Flask, request, jsonify, render_template_string
from google import genai
from google.genai import types

import github_tools

app = Flask(__name__)

# Server mühitinə uyğun qovluqlar və port
DATA_DIR = os.environ.get("DATA_DIR", ".")
OUTPUT_DIR = os.path.join(DATA_DIR, "outputs")
MEMORY_FILE = os.path.join(DATA_DIR, "agent_memory.json")
PORT = int(os.environ.get("PORT", 5000))

MAX_CHAT_HISTORY = int(os.environ.get("MAX_CHAT_HISTORY", "25"))
MAX_TASKS_HISTORY = int(os.environ.get("MAX_TASKS_HISTORY", "30"))
MAX_ORDERS_HISTORY = int(os.environ.get("MAX_ORDERS_HISTORY", "100"))
MAX_MESSAGE_CHARS = int(os.environ.get("MAX_MESSAGE_CHARS", "4000"))
GEMINI_TIMEOUT_MS = int(os.environ.get("GEMINI_TIMEOUT_MS", "25000"))

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

START_TIME = datetime.datetime.now(datetime.timezone.utc)
_MEM_LOCK = threading.Lock()


def load_system_prompt():
    prompt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompt.txt")
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            text = f.read().strip()
            if text:
                return text
    except FileNotFoundError:
        pass
    return (
        "Sən biznes və kodlaşdırma üzrə peşəkar server agentisən. "
        "Azərbaycan dilində aydın, praktik və nəticəyönümlü cavab ver."
    )


DEFAULT_SYSTEM_PROMPT = load_system_prompt()

api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
client = (
    genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
    )
    if api_key
    else None
)


def _default_mem():
    return {
        "tasks": [],
        "chat_history": [],
        "orders": [],
        "orders_total_count": 0,
        "revenue_azn": 0,
        "github_events": [],
    }


def _trim_mem(data):
    if len(data.get("chat_history", [])) > MAX_CHAT_HISTORY:
        data["chat_history"] = data["chat_history"][-MAX_CHAT_HISTORY:]
    if len(data.get("tasks", [])) > MAX_TASKS_HISTORY:
        data["tasks"] = data["tasks"][-MAX_TASKS_HISTORY:]
    orders = data.get("orders", [])
    if len(orders) > MAX_ORDERS_HISTORY:
        data["orders"] = orders[-MAX_ORDERS_HISTORY:]
    if len(data.get("github_events", [])) > 20:
        data["github_events"] = data["github_events"][-20:]
    data["orders_total_count"] = max(
        int(data.get("orders_total_count", 0)),
        len(data.get("orders", [])),
    )
    return data


def load_mem():
    default_data = _default_mem()
    with _MEM_LOCK:
        if not os.path.exists(MEMORY_FILE):
            _save_mem_unlocked(default_data)
            return default_data
        try:
            with open(MEMORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("Invalid memory format")
            for k, v in default_data.items():
                data.setdefault(k, v)
            return _trim_mem(data)
        except Exception:
            _save_mem_unlocked(default_data)
            return default_data


def _save_mem_unlocked(data):
    _trim_mem(data)
    tmp_file = f"{MEMORY_FILE}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp_file, MEMORY_FILE)


def save_mem(data):
    with _MEM_LOCK:
        _save_mem_unlocked(data)


def run_omni_route(prompt, system_instruction=DEFAULT_SYSTEM_PROMPT, mode="auto", sandbox_flag=False, use_tools=True, history=None):
    if not client:
        return {"ok": False, "reply": "⚠️ GEMINI_API_KEY təyin edilməyib! Serverdə mühit dəyişənlərinə GEMINI_API_KEY əlavə et.", "actions": []}
    try:
        response = client.models.generate_content(
            model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
            contents=f"{system_instruction}\n\nSorğu: {prompt[:MAX_MESSAGE_CHARS]}",
            config=types.GenerateContentConfig(
                http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
            ),
        )
        return {"ok": True, "reply": response.text or "Boş cavab qayıtdı.", "actions": []}
    except Exception as e:
        return {"ok": False, "reply": f"AI xətası: {str(e)}", "actions": []}
    finally:
        gc.collect()


def ask_ai(prompt, system_instruction=DEFAULT_SYSTEM_PROMPT, **kwargs):
    return run_omni_route(prompt, system_instruction=system_instruction, **kwargs).get("reply", "")


HTML_PAGE = """
<!DOCTYPE html>
<html lang="az">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>GÜC AGENTİ — GitHub AI Agent</title>
    <style>
        * { box-sizing: border-box; }
        body {
            font-family: "Segoe UI", Arial, sans-serif;
            background: radial-gradient(circle at top, #172554 0%, #0f172a 55%, #020617 100%);
            color: #f8fafc;
            max-width: 920px;
            margin: 24px auto;
            padding: 16px;
            min-height: 100vh;
        }
        .card {
            background: rgba(30, 41, 59, 0.94);
            border-radius: 14px;
            padding: 20px 22px;
            margin-bottom: 18px;
            border: 1px solid #334155;
            box-shadow: 0 10px 25px rgba(0, 0, 0, 0.35);
        }
        .top { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }
        h1 { margin: 0; color: #38bdf8; font-size: 22px; }
        h2 { margin: 0 0 12px 0; font-size: 18px; color: #e2e8f0; }
        .badge {
            padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: bold;
            background: rgba(34, 197, 94, 0.15); color: #4ade80; border: 1px solid rgba(74, 222, 128, 0.4);
        }
        .meta { color: #94a3b8; font-size: 13px; margin: 10px 0 14px 0; line-height: 1.6; }
        .links { display: flex; flex-wrap: wrap; gap: 8px; }
        .links a, .quick button {
            color: #bae6fd; background: #0f172a; border: 1px solid #334155;
            padding: 6px 11px; border-radius: 8px; text-decoration: none; font-size: 13px; cursor: pointer;
        }
        .links a:hover, .quick button:hover { border-color: #38bdf8; }
        .quick { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }
        #chat-box {
            height: 360px; overflow-y: auto; background: #090d16;
            padding: 14px; border-radius: 10px; border: 1px solid #334155; margin-bottom: 12px;
        }
        .msg { margin-bottom: 10px; padding: 10px 12px; border-radius: 10px; line-height: 1.5; white-space: pre-wrap; font-size: 14px; }
        .msg-user { background: rgba(34, 197, 94, 0.12); border-left: 3px solid #4ade80; }
        .msg-agent { background: rgba(56, 189, 248, 0.12); border-left: 3px solid #38bdf8; }
        .tools-log { margin-top: 6px; font-size: 11px; color: #94a3b8; border-top: 1px dashed #334155; padding-top: 5px; }
        .role-u { color: #4ade80; font-weight: bold; }
        .role-a { color: #38bdf8; font-weight: bold; }
        .row { display: flex; gap: 10px; flex-wrap: wrap; }
        input {
            flex: 1; min-width: 200px; padding: 11px 13px; border-radius: 10px;
            border: 1px solid #475569; background: #0f172a; color: #fff; font-size: 14px;
        }
        button.primary {
            padding: 11px 16px; border-radius: 10px; border: none;
            background: #0284c7; color: #fff; font-weight: bold; cursor: pointer; font-size: 14px;
        }
        button.primary:hover { background: #0369a1; }
        button.sec { padding: 11px 16px; border-radius: 10px; border: none; background: #334155; color: #fff; font-weight: bold; cursor: pointer; }
        button.sec:hover { background: #475569; }
    </style>
</head>
<body>
    <div class="card">
        <div class="top">
            <h1>⚡ GÜC AGENTİ — GITHUB AI AGENT</h1>
            <span class="badge">● ONLİNE</span>
        </div>
        <div class="meta">
            Vaxt (UTC): <b>{{ now }}</b> | AI: <b>{{ "Aktiv ✅" if ai_ready else "Açar yoxdur ⚠️" }}</b> |
            GitHub: <b>{{ "Yazma + Oxuma ✅" if gh_ready else "Yalnız Oxuma (token yoxdur)" }}</b> |
            Repo: <b>{{ default_repo }}</b><br>
            Sifarişlər: <b>{{ orders_count }}</b> | Qeydə alınan məbləğ: <b>{{ revenue }} AZN</b>
        </div>
        <div class="links">
            <a href="/status" target="_blank">/status</a>
            <a href="/models" target="_blank">/models</a>
            <a href="/api/github/status" target="_blank">/api/github/status</a>
            <a href="/make?task=kafe ucun landing page" target="_blank">/make (Sayt)</a>
            <a href="/power?istek=multi_server" target="_blank">/power</a>
        </div>
    </div>

    <div class="card">
        <h2>💬 Agentlə Çat (GitHub alətləri ilə)</h2>
        <div class="quick">
            <button onclick="quickAsk('Repodakı faylları və son 5 commit-i göstər')">📂 Repo & Commit-lər</button>
            <button onclick="quickAsk('Repodakı açıq issue və PR-lara bax')">🐞 Issue / PR-lar</button>
            <button onclick="quickAsk('GitHub Actions workflow statusuna bax')">⚙️ Workflows</button>
            <button onclick="quickAsk('prompt.txt faylını oxu və təklif ver')">📄 prompt.txt oxu</button>
        </div>
        <div id="chat-box">
            {% if history %}
                {% for item in history %}
                    <div class="msg msg-user"><span class="role-u">Sən:</span> {{ item.user }}</div>
                    <div class="msg msg-agent"><span class="role-a">Agent:</span> {{ item.agent }}{% if item.actions %}<div class="tools-log">🛠 {{ item.actions | join(" • ") }}</div>{% endif %}</div>
                {% endfor %}
            {% else %}
                <div class="msg msg-agent"><span class="role-a">Agent:</span> Hazıram! Repo fayllarını oxuya, kod analiz edə, yeni branch açıb Pull Request yarada, issue və workflow idarə edə bilərəm.</div>
            {% endif %}
        </div>
        <div class="row">
            <input type="text" id="msg-input" placeholder="Əmr və ya sual yaz (məs: render.yaml faylını yoxla)..." onkeypress="if(event.key==='Enter') sendMsg()">
            <button class="primary" onclick="sendMsg()">Göndər</button>
            <button class="sec" onclick="clearChat()">Təmizlə</button>
        </div>
    </div>

    <div class="card">
        <h2>💼 Sifariş / Ödəniş Qeydi</h2>
        <div class="row">
            <input type="text" id="order-service" placeholder="Xidmət (məs: 1 səhifəlik sayt)">
            <input type="number" id="order-price" placeholder="Məbləğ (AZN)" style="max-width: 160px;">
            <button class="primary" onclick="addOrder()">Qeyd et</button>
        </div>
    </div>

    <script>
        const chatBox = document.getElementById("chat-box");
        chatBox.scrollTop = chatBox.scrollHeight;

        function esc(s) {
            return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
        }

        function quickAsk(text) {
            document.getElementById("msg-input").value = text;
            sendMsg();
        }

        async function sendMsg() {
            const inp = document.getElementById("msg-input");
            const text = inp.value.trim();
            if (!text) return;
            inp.value = "";
            chatBox.innerHTML += `<div class="msg msg-user"><span class="role-u">Sən:</span> ${esc(text)}</div>`;
            const lid = "l_" + Date.now();
            chatBox.innerHTML += `<div class="msg msg-agent" id="${lid}"><span class="role-a">Agent:</span> İşləyir (GitHub alətlərini yoxlaya bilər)...</div>`;
            chatBox.scrollTop = chatBox.scrollHeight;

            const controller = new AbortController();
            const timer = setTimeout(() => controller.abort(), 70000);
            try {
                const r = await fetch("/chat", {
                    method: "POST",
                    headers: {"Content-Type": "application/json"},
                    body: JSON.stringify({message: text}),
                    signal: controller.signal
                });
                const d = await r.json();
                const toolsHtml = (d.actions && d.actions.length)
                    ? `<div class="tools-log">🛠 ${esc(d.actions.join(" • "))}</div>`
                    : "";
                const modelHtml = d.model_used ? `<div class="tools-log">🤖 ${esc(d.model_used)}</div>` : "";
                document.getElementById(lid).innerHTML = `<span class="role-a">Agent:</span> ${esc(d.reply || d.error || "Cavab yoxdur")}${toolsHtml}${modelHtml}`;
            } catch (e) {
                const msg = e.name === "AbortError" ? "Sorğu vaxtı bitdi (timeout). Yenidən cəhd et." : "Bağlantı xətası";
                document.getElementById(lid).innerHTML = `<span class="role-a">Agent:</span> ${msg}`;
            } finally {
                clearTimeout(timer);
            }
            chatBox.scrollTop = chatBox.scrollHeight;
        }

        async function clearChat() {
            await fetch("/chat/clear", {method: "POST"});
            chatBox.innerHTML = `<div class="msg msg-agent"><span class="role-a">Agent:</span> Çat təmizləndi.</div>`;
        }

        async function addOrder() {
            const service = document.getElementById("order-service").value.trim();
            const amount = Number(document.getElementById("order-price").value || 0);
            if (!service || amount <= 0) return alert("Xidmət adını və müsbət məbləği yaz.");
            const r = await fetch("/order", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({service, amount})
            });
            const d = await r.json();
            if (d.ok) location.reload();
        }
    </script>
</body>
</html>
"""


@app.route("/")
def home():
    m = load_mem()
    gh = github_tools.github_status_info()
    return render_template_string(
        HTML_PAGE,
        now=datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        ai_ready=bool(client),
        gh_ready=gh["token_configured"],
        default_repo=gh["default_repo"],
        history=m.get("chat_history", [])[-MAX_CHAT_HISTORY:],
        orders_count=m.get("orders_total_count", len(m.get("orders", []))),
        revenue=m.get("revenue_azn", 0),
    )


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    msg = (data.get("message") or "").strip()[:MAX_MESSAGE_CHARS]
    if not msg:
        return jsonify({"error": "Mesaj boş ola bilməz."}), 400
    m_before = load_mem()
    res = run_omni_route(
        msg,
        mode=str(data.get("mode") or "auto"),
        use_tools=bool(data.get("use_tools", True)),
        history=m_before.get("chat_history", []),
    )
    reply = res.get("reply") or "Boş cavab qayıtdı."
    actions = res.get("actions") or []
    m = load_mem()
    m["chat_history"].append({
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "user": msg,
        "agent": reply,
        "actions": actions,
    })
    save_mem(m)
    return jsonify({
        "reply": reply,
        "actions": actions,
        "model_used": res.get("model_used"),
    })


@app.route("/chat/clear", methods=["POST"])
def clear_chat():
    m = load_mem()
    m["chat_history"] = []
    save_mem(m)
    return jsonify({"ok": True})


@app.route("/api/github/status")
def github_status():
    m = load_mem()
    info = github_tools.github_status_info()
    info["recent_events"] = m.get("github_events", [])[-10:]
    return jsonify(info)


@app.route("/api/github/webhook", methods=["POST"])
def github_webhook():
    """GitHub webhook qəbul edici (issue / PR / push hadisələri üçün)."""
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "").strip()
    raw_body = request.get_data() or b""
    if secret:
        sig_header = request.headers.get("X-Hub-Signature-256", "")
        expected = "sha256=" + hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig_header, expected):
            return jsonify({"ok": False, "error": "Yanlış webhook imzası"}), 403

    event = request.headers.get("X-GitHub-Event", "unknown")
    payload = request.get_json(silent=True) or {}
    repo = ((payload.get("repository") or {}).get("full_name")) or ""
    action = payload.get("action") or ""

    m = load_mem()
    m["github_events"].append({
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event": event,
        "action": action,
        "repo": repo,
    })
    save_mem(m)

    # Əgər issue və ya PR-də "@guc-agent" yazılıbsa avtomatik cavab şərhi əlavə edə bilər
    comment_body = ((payload.get("comment") or {}).get("body")) or ""
    issue_num = (payload.get("issue") or {}).get("number")
    auto_reply_enabled = os.environ.get("GITHUB_WEBHOOK_AUTO_REPLY", "").strip().lower() in ("1", "true", "yes", "on")
    if (
        auto_reply_enabled
        and github_tools.is_github_configured()
        and event == "issue_comment"
        and action == "created"
        and issue_num
        and "@guc-agent" in comment_body.lower()
    ):
        prompt = f"GitHub repo '{repo}', issue/PR #{issue_num} üçün istifadəçi bu əmri yazdı:\n{comment_body}\n\nLazım olan GitHub alətlərini istifadə edib cavab hazırla."
        res = run_omni_route(prompt, mode="auto", use_tools=True)
        github_tools.gh_comment_issue(issue_num, res.get("reply") or "İşləndim.", repo=repo)
        return jsonify({"ok": True, "event": event, "replied": True})

    return jsonify({"ok": True, "event": event, "action": action, "repo": repo})


@app.route("/make")
def make_code():
    task = (request.args.get("task") or "sayt").strip()[:MAX_MESSAGE_CHARS]
    res = run_omni_route(f"Bu sifariş/tapşırıq üçün hazır nəticə və ya tam işlək kod yaz: {task}", use_tools=False)
    ai_out = res.get("reply") or ""
    m = load_mem()
    idx = len(m["tasks"]) + 1
    low = task.lower()
    fname = (
        f"site_{idx}.html"
        if ("html" in low or "sayt" in low)
        else (f"bot_{idx}.py" if ("bot" in low or "python" in low) else f"task_{idx}.txt")
    )
    fpath = os.path.join(OUTPUT_DIR, fname)
    with open(fpath, "w", encoding="utf-8") as f:
        f.write(ai_out)
    m["tasks"].append({
        "task": task[:200],
        "file": fpath,
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    save_mem(m)
    return jsonify({
        "yapildi": True,
        "file": fpath,
        "preview": ai_out[:600],
        "task_sayi": len(m["tasks"]),
    })


@app.route("/order", methods=["POST"])
def create_order():
    data = request.get_json(silent=True) or {}
    service = (data.get("service") or "").strip()[:200]
    try:
        amount = float(data.get("amount", 0))
    except Exception:
        amount = 0
    if not service or amount <= 0:
        return jsonify({"ok": False, "error": "Düzgün xidmət və məbləğ daxil et."}), 400

    m = load_mem()
    m["orders"].append({
        "service": service,
        "amount": amount,
        "time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    m["orders_total_count"] = int(m.get("orders_total_count", 0)) + 1
    m["revenue_azn"] = round(m.get("revenue_azn", 0) + amount, 2)
    save_mem(m)
    return jsonify({
        "ok": True,
        "orders_count": m["orders_total_count"],
        "revenue_azn": m["revenue_azn"],
    })


@app.route("/power", methods=["GET", "POST"])
def power():
    istek = (
        request.args.get("istek")
        if request.method == "GET"
        else (request.get_json(silent=True) or {}).get("istek")
    )
    istek = istek or "yoxlama"
    return jsonify({
        "istek": istek,
        "guc_puani": len(str(istek)) * 10 + 100,
        "ai_aktiv": bool(client),
        "github_aktiv": github_tools.is_github_configured(),
        "server": "isleyir",
    })


@app.route("/status")
def status():
    m = load_mem()
    up = str(datetime.datetime.now(datetime.timezone.utc) - START_TIME).split(".")[0]
    return jsonify({
        "status": "isleyir",
        "port": PORT,
        "ai_connected": bool(client),
        "github_connected": github_tools.is_github_configured(),
        "uptime_utc": up,
        "tasks_done": len(m["tasks"]),
        "orders_count": m.get("orders_total_count", len(m["orders"])),
        "revenue_azn": m["revenue_azn"],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False)
