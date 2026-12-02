import os
import re
import threading
import time
from flask import jsonify, request

import server_agent as application

app = application.app
client = application.client

_MODEL_CACHE_SECONDS = 600
_DEFAULT_FALLBACKS = ("gemini-2.5-flash", "gemini-2.5-pro", "gemma-4-26b-a4b-it")
_model_cache = {"expires_at": 0.0, "models": []}
_model_cache_lock = threading.Lock()
_last_route_info = {
    "group": "production",
    "mode": "auto",
    "model_used": None,
    "chain": [],
    "updated_at": None,
}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def _version_key(model_id: str):
    match = re.search(r"(\d+(?:\.\d+)*)", model_id.lower())
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


def _model_rank(model_id: str):
    normalized = model_id.lower()
    family = 3 if "flash" in normalized else 2 if "pro" in normalized else 1 if "gemma" in normalized else 0
    full_model = 0 if "flash-lite" in normalized else 1
    stable = 0 if any(word in normalized for word in ("preview", "experimental", "thinking")) else 1
    return family, _version_key(normalized), full_model, stable


def _fallback_models() -> list[str]:
    configured = os.environ.get("GEMINI_MODEL_FALLBACKS", "")
    extra = [item.strip() for item in configured.split(",") if item.strip()]
    return list(dict.fromkeys(extra + list(_DEFAULT_FALLBACKS)))


def _sandbox_models() -> list[str]:
    configured = os.environ.get("SANDBOX_MODELS", "")
    custom = [item.strip() for item in configured.split(",") if item.strip()]
    return custom or ["gemma-4-26b-a4b-it", "gemini-2.5-flash"]


def is_sandbox_active(mode: str = "auto", sandbox_flag: bool = False) -> bool:
    return _env_bool("SANDBOX_MODE", False) or bool(sandbox_flag) or (mode or "").strip().lower() == "sandbox"


def _discover_models():
    now = time.monotonic()
    with _model_cache_lock:
        if now < _model_cache["expires_at"] and _model_cache["models"]:
            return list(_model_cache["models"])

        discovered = []
        if client:
            for model in client.models.list():
                name = getattr(model, "name", "") or ""
                model_id = name.rsplit("/", 1)[-1]
                lower = model_id.lower()
                if not (lower.startswith("gemini-") or lower.startswith("gemma-")):
                    continue
                actions = getattr(model, "supported_actions", None) or []
                if actions and "generateContent" not in actions:
                    continue
                discovered.append(model_id)

        discovered = sorted(set(discovered), key=_model_rank, reverse=True)
        for fb in _fallback_models():
            if fb not in discovered:
                discovered.append(fb)

        _model_cache["models"] = discovered
        _model_cache["expires_at"] = now + _MODEL_CACHE_SECONDS
        return list(discovered)


def build_omni_chain(prompt: str, mode: str = "auto", sandbox_flag: bool = False) -> list[str]:
    """Omni Route: sorğu növünə və Sandbox/Production qrupuna görə model zənciri qurur."""
    sandbox = is_sandbox_active(mode=mode, sandbox_flag=sandbox_flag)
    if sandbox:
        base = _sandbox_models()
    else:
        try:
            discovered = _discover_models()
        except Exception:
            discovered = _fallback_models()
        base = discovered or _fallback_models()

    text = (prompt or "").lower()
    code_hints = ("kod", "python", "flask", "html", "sql", "bug", "xəta", "api", "json", "router")

    if sandbox:
        ordered = list(base)
    elif (mode or "").lower() == "smart" or any(h in text for h in code_hints):
        pros_or_gemma = [m for m in base if "pro" in m.lower() or "gemma" in m.lower()]
        others = [m for m in base if m not in pros_or_gemma]
        ordered = pros_or_gemma + others
    elif (mode or "").lower() == "fast":
        flashes = [m for m in base if "flash" in m.lower()]
        others = [m for m in base if m not in flashes]
        ordered = flashes + others
    else:
        ordered = list(base)

    return list(dict.fromkeys(ordered))


def run_omni_route(
    prompt: str,
    system_instruction: str = "Sən biznes və kodlaşdırma üzrə peşəkar server agentisən. Azərbaycan dilində aydın, praktik və nəticəyönümlü cavab ver.",
    mode: str = "auto",
    sandbox_flag: bool = False,
) -> dict:
    sandbox = is_sandbox_active(mode=mode, sandbox_flag=sandbox_flag)
    group_name = "sandbox" if sandbox else "production"
    chain = build_omni_chain(prompt=prompt, mode=mode, sandbox_flag=sandbox)

    # İstəsən Render-də SANDBOX_MOCK=true edərək API-siz sınaq cavabı ala bilərsən
    if sandbox and _env_bool("SANDBOX_MOCK", False):
        info = {
            "ok": True,
            "group": group_name,
            "mode": mode,
            "model_used": chain[0] if chain else "sandbox-mock",
            "chain": chain,
            "reply": f"[SANDBOX TEST] Sorğu qəbul olundu: {prompt}",
        }
        _last_route_info.update({**info, "updated_at": time.time()})
        return info

    if not client:
        return {
            "ok": False,
            "group": group_name,
            "mode": mode,
            "model_used": None,
            "chain": chain,
            "reply": "⚠️ GEMINI_API_KEY təyin edilməyib! Render-də Environment Variables bölməsinə GEMINI_API_KEY əlavə et.",
        }

    prefix = "[SANDBOX GROUP] " if sandbox else ""
    final_prompt = f"{prefix}{system_instruction}\n\nSorğu: {prompt}".strip()
    errors = []

    for model_id in chain:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=final_prompt,
            )
            reply_text = getattr(response, "text", None) or "Boş cavab qayıtdı."
            with _model_cache_lock:
                if model_id in _model_cache["models"]:
                    _model_cache["models"] = [model_id] + [m for m in _model_cache["models"] if m != model_id]
                    _model_cache["expires_at"] = time.monotonic() + _MODEL_CACHE_SECONDS

            result = {
                "ok": True,
                "group": group_name,
                "mode": mode,
                "model_used": model_id,
                "chain": chain,
                "reply": reply_text,
            }
            _last_route_info.update({**result, "updated_at": time.time()})
            return result
        except Exception as error:
            errors.append(f"{model_id}: {error}")
            continue

    fail_result = {
        "ok": False,
        "group": group_name,
        "mode": mode,
        "model_used": None,
        "chain": chain,
        "reply": f"Heç bir model cavab vermədi ({group_name}). Sınanılanlar: {'; '.join(errors)}",
        "errors": errors,
    }
    _last_route_info.update({**fail_result, "updated_at": time.time()})
    return fail_result


def ask_ai(
    prompt,
    system_instruction="Sən biznes və kodlaşdırma üzrə peşəkar server agentisən. Azərbaycan dilində aydın, praktik və nəticəyönümlü cavab ver.",
    mode="auto",
    sandbox=False,
):
    res = run_omni_route(
        prompt=prompt,
        system_instruction=system_instruction,
        mode=mode,
        sandbox_flag=sandbox,
    )
    return res["reply"]


@app.get("/models")
def model_status():
    try:
        models = _discover_models() if client else []
        return jsonify({
            "api_key_configured": bool(client),
            "sandbox_enabled": is_sandbox_active(),
            "models": models,
            "sandbox_models": _sandbox_models(),
            "fallbacks": _fallback_models(),
        })
    except Exception as error:
        return jsonify({
            "api_key_configured": bool(client),
            "sandbox_enabled": is_sandbox_active(),
            "models": _fallback_models(),
            "discovery_error": str(error),
        }), 200


@app.get("/api/omni-status")
def omni_status():
    return jsonify({
        "sandbox_enabled": is_sandbox_active(),
        "sandbox_mock": _env_bool("SANDBOX_MOCK", False),
        "last_route": _last_route_info,
    })


@app.post("/api/omni-route")
def omni_route_api():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or data.get("message") or "").strip()
    mode = (data.get("mode") or "auto").strip().lower()
    sandbox_flag = bool(data.get("sandbox", False))
    system_instruction = (
        data.get("system_instruction")
        or "Sən biznes və kodlaşdırma üzrə peşəkar server agentisən. Azərbaycan dilində aydın, praktik və nəticəyönümlü cavab ver."
    )

    if not prompt:
        return jsonify({"ok": False, "reply": "Sorğu mətni boş ola bilməz."}), 400

    result = run_omni_route(
        prompt=prompt,
        system_instruction=system_instruction,
        mode=mode,
        sandbox_flag=sandbox_flag,
    )
    return jsonify(result), (200 if result.get("ok") else 502)


application.ask_ai = ask_ai
application.run_omni_route = run_omni_route
