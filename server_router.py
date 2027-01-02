import gc
import os
import re
import threading
import time
from flask import jsonify, request
from google.genai import types

import github_tools
import server_agent as application

app = application.app
client = application.client

_MODEL_CACHE_SECONDS = 600
_DEFAULT_PRIMARY = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemma-4-26b-a4b-it")
_DEFAULT_FALLBACKS = ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemma-4-26b-a4b-it")
_MAX_MODEL_ATTEMPTS = max(1, int(os.environ.get("MAX_MODEL_ATTEMPTS", "3")))
_MAX_TOTAL_AI_SECONDS = float(os.environ.get("MAX_TOTAL_AI_SECONDS", "65"))
_GEMINI_TIMEOUT_MS = max(5000, int(os.environ.get("GEMINI_TIMEOUT_MS", "25000")))
_MAX_TOOL_CALLS = max(1, min(int(os.environ.get("MAX_TOOL_CALLS", "6")), 10))

# Mətn çat üçün yararsız/eksperimental modelləri filtr et
_EXCLUDED_KEYWORDS = (
    "image",
    "nano",
    "banana",
    "audio",
    "tts",
    "video",
    "veo",
    "imagen",
    "embedding",
    "embed",
    "live",
    "preview",
    "experimental",
    "exp",
    "thinking",
    "learnlm",
    "aqa",
    "robotics",
    "computer-use",
    "omni",
)

_model_cache = {"expires_at": 0.0, "models": []}
_model_cache_lock = threading.Lock()
_route_info_lock = threading.Lock()
_last_route_info = {
    "group": "production",
    "mode": "auto",
    "model_used": None,
    "chain": [],
    "actions": [],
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


def _is_usable_text_model(model_id: str) -> bool:
    lower = model_id.lower()
    if not (lower.startswith("gemini-") or lower.startswith("gemma-")):
        return False
    if any(bad in lower for bad in _EXCLUDED_KEYWORDS):
        return False
    if not re.search(r"\d", lower):
        return False
    if lower.startswith("gemini-"):
        return any(fam in lower for fam in ("flash", "pro"))
    return True


def _supports_tools(model_id: str) -> bool:
    # Gemini modelləri function calling-i tam dəstəkləyir
    return model_id.lower().startswith("gemini-")


def _model_rank(model_id: str):
    normalized = model_id.lower()
    known_good = 1 if normalized in ("gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite", "gemma-4-26b-a4b-it") else 0
    family = 3 if "flash" in normalized else 2 if "pro" in normalized else 1 if "gemma" in normalized else 0
    full_model = 0 if "flash-lite" in normalized else 1
    return known_good, family, _version_key(normalized), full_model


def _primary_models() -> list[str]:
    configured = os.environ.get("GEMINI_PRIMARY_MODELS", "")
    custom = [item.strip() for item in configured.split(",") if item.strip()]
    return list(dict.fromkeys(custom or list(_DEFAULT_PRIMARY)))


def _fallback_models() -> list[str]:
    configured = os.environ.get("GEMINI_MODEL_FALLBACKS", "")
    extra = [item.strip() for item in configured.split(",") if item.strip()]
    return list(dict.fromkeys(extra + list(_DEFAULT_FALLBACKS)))


def _sandbox_models() -> list[str]:
    configured = os.environ.get("SANDBOX_MODELS", "")
    custom = [item.strip() for item in configured.split(",") if item.strip()]
    return list(dict.fromkeys(custom or ["gemini-3.5-flash-lite", "gemma-4-26b-a4b-it"]))


def is_sandbox_active(mode: str = "auto", sandbox_flag: bool = False) -> bool:
    return (
        _env_bool("SANDBOX_MODE", False)
        or bool(sandbox_flag)
        or (mode or "").strip().lower() == "sandbox"
    )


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
                if not _is_usable_text_model(model_id):
                    continue
                actions = getattr(model, "supported_actions", None) or []
                if actions and "generateContent" not in actions:
                    continue
                discovered.append(model_id)

        discovered = sorted(set(discovered), key=_model_rank, reverse=True)
        merged = list(dict.fromkeys(_primary_models() + _fallback_models() + discovered))

        _model_cache["models"] = merged
        _model_cache["expires_at"] = now + _MODEL_CACHE_SECONDS
        return list(merged)


def _agent_tools_enabled(use_tools: bool) -> bool:
    return bool(use_tools) and _env_bool("AGENT_TOOLS_ENABLED", True)


def build_omni_chain(
    prompt: str,
    mode: str = "auto",
    sandbox_flag: bool = False,
    prefer_tools: bool = False,
) -> list[str]:
    """Omni Route: stabil və sürətli modellərdən qısa zəncir qurur."""
    sandbox = is_sandbox_active(mode=mode, sandbox_flag=sandbox_flag)
    if sandbox:
        ordered = _sandbox_models()
    else:
        try:
            base = _discover_models()
        except Exception:
            base = list(dict.fromkeys(_primary_models() + _fallback_models()))

        text = (prompt or "").lower()
        code_hints = ("kod", "python", "flask", "html", "sql", "bug", "xəta", "api", "json", "router")

        if prefer_tools:
            # Alət/GitHub sorğularında function-calling dəstəkləyən Gemini modellərini önə çək
            tool_capable = [m for m in base if _supports_tools(m)]
            others = [m for m in base if m not in tool_capable]
            ordered = tool_capable + others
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

    return list(dict.fromkeys(ordered))[:_MAX_MODEL_ATTEMPTS]


def _update_last_route(info: dict):
    with _route_info_lock:
        _last_route_info.clear()
        _last_route_info.update(info)
        _last_route_info["updated_at"] = time.time()


def _format_history(history: list | None) -> str:
    if not history:
        return ""
    lines = []
    for item in history[-6:]:
        if not isinstance(item, dict):
            continue
        u = str(item.get("user") or "").strip()[:500]
        a = str(item.get("agent") or "").strip()[:500]
        if u:
            lines.append(f"İstifadəçi: {u}")
        if a:
            lines.append(f"Agent: {a}")
    return "\n".join(lines)


def _agent_system_instruction(base_instruction: str, tools_active: bool) -> str:
    if not tools_active:
        return base_instruction
    gh = github_tools.github_status_info()
    write_note = (
        "GITHUB_TOKEN aktivdir: oxumaq, axtarmaq, branch yaratmaq, fayl yazmaq, Pull Request açmaq, Issue/şərh yazmaq və workflow işə salmaq hüququn var."
        if gh["token_configured"]
        else "GITHUB_TOKEN hələ təyin edilməyib: hazırda yalnız açıq (public) repoları oxuya, fayllara, commit-lərə, issue-lara və workflow statusuna baxa bilərsən. Yazma əməliyyatı istənərsə istifadəçiyə Render Environment-ə GITHUB_TOKEN əlavə etməyi bildir."
    )
    return (
        f"{base_instruction}\n\n"
        f"Sən GitHub platformasında real alətlərlə işləyən peşəkar AI agentsən.\n"
        f"Varsayılan repo: {gh['default_repo']}\n"
        f"{write_note}\n"
        "İş qaydaları:\n"
        "1. İstifadəçi repo, fayl, kod, commit, issue, workflow, PR və ya düzəliş barədə soruşanda təxmin etmə — əvvəlcə uyğun GitHub alətini çağırıb real məlumatı oxu.\n"
        "2. Kod dəyişikliyi tələb olunanda: əvvəlcə faylı oxu → yeni branch yarat (`gh_create_branch`) → dəyişdirilmiş tam faylı həmin branch-a yaz (`gh_write_file`) → Pull Request aç (`gh_open_pull_request`) və PR linkini cavabda ver.\n"
        "3. Sonda hansı real əməliyyatları etdiyini qısa maddələrlə yaz.\n"
    )


def run_omni_route(
    prompt: str,
    system_instruction: str = application.DEFAULT_SYSTEM_PROMPT,
    mode: str = "auto",
    sandbox_flag: bool = False,
    use_tools: bool = True,
    history: list | None = None,
) -> dict:
    sandbox = is_sandbox_active(mode=mode, sandbox_flag=sandbox_flag)
    group_name = "sandbox" if sandbox else "production"
    tools_active = _agent_tools_enabled(use_tools) and not sandbox
    chain = build_omni_chain(
        prompt=prompt,
        mode=mode,
        sandbox_flag=sandbox,
        prefer_tools=tools_active,
    )

    if sandbox and _env_bool("SANDBOX_MOCK", False):
        info = {
            "ok": True,
            "group": group_name,
            "mode": mode,
            "model_used": chain[0] if chain else "sandbox-mock",
            "chain": chain,
            "actions": [],
            "reply": f"[SANDBOX TEST] Sorğu qəbul olundu: {prompt}",
        }
        _update_last_route(info)
        return info

    if not client:
        return {
            "ok": False,
            "group": group_name,
            "mode": mode,
            "model_used": None,
            "chain": chain,
            "actions": [],
            "reply": "⚠️ GEMINI_API_KEY təyin edilməyib! Render-də Environment Variables bölməsinə GEMINI_API_KEY əlavə et.",
        }

    tools = github_tools.get_agent_tools() if tools_active else None
    sys_text = _agent_system_instruction(system_instruction, tools_active=tools_active)
    prefix = "[SANDBOX GROUP] " if sandbox else ""
    safe_prompt = (prompt or "")[: application.MAX_MESSAGE_CHARS]
    hist_block = _format_history(history)
    if hist_block:
        contents_text = f"{prefix}Əvvəlki söhbət:\n{hist_block}\n\nYeni sorğu: {safe_prompt}".strip()
    else:
        contents_text = f"{prefix}{safe_prompt}".strip()

    errors = []
    deadline = time.monotonic() + _MAX_TOTAL_AI_SECONDS

    try:
        for model_id in chain:
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 2500:
                errors.append("Ümumi vaxt limiti bitdi")
                break
            req_timeout_ms = min(_GEMINI_TIMEOUT_MS, remaining_ms)
            github_tools.reset_action_trace()
            use_afc = bool(tools and _supports_tools(model_id))

            try:
                cfg_kwargs = {
                    "system_instruction": sys_text,
                    "http_options": types.HttpOptions(timeout=req_timeout_ms),
                }
                if use_afc:
                    cfg_kwargs["tools"] = tools
                    cfg_kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
                        maximum_remote_calls=_MAX_TOOL_CALLS,
                    )
                response = client.models.generate_content(
                    model=model_id,
                    contents=contents_text,
                    config=types.GenerateContentConfig(**cfg_kwargs),
                )
                reply_text = getattr(response, "text", None) or "Boş cavab qayıtdı."
                actions = github_tools.get_action_trace()

                with _model_cache_lock:
                    if model_id in _model_cache["models"]:
                        _model_cache["models"] = [model_id] + [
                            m for m in _model_cache["models"] if m != model_id
                        ]
                        _model_cache["expires_at"] = time.monotonic() + _MODEL_CACHE_SECONDS

                result = {
                    "ok": True,
                    "group": group_name,
                    "mode": mode,
                    "model_used": model_id,
                    "chain": chain,
                    "tools_used": use_afc,
                    "actions": actions,
                    "reply": reply_text,
                }
                _update_last_route(result)
                return result
            except Exception as error:
                errors.append(f"{model_id}: {str(error)[:250]}")
                continue

        fail_result = {
            "ok": False,
            "group": group_name,
            "mode": mode,
            "model_used": None,
            "chain": chain,
            "actions": github_tools.get_action_trace(),
            "reply": f"Heç bir model cavab vermədi ({group_name}). Sınanılanlar: {'; '.join(errors)}",
            "errors": errors,
        }
        _update_last_route(fail_result)
        return fail_result
    finally:
        gc.collect()


def ask_ai(
    prompt,
    system_instruction=application.DEFAULT_SYSTEM_PROMPT,
    mode="auto",
    sandbox=False,
    use_tools=True,
    history=None,
):
    res = run_omni_route(
        prompt=prompt,
        system_instruction=system_instruction,
        mode=mode,
        sandbox_flag=sandbox,
        use_tools=use_tools,
        history=history,
    )
    return res["reply"]


@app.get("/models")
def model_status():
    try:
        models = _discover_models() if client else []
        return jsonify({
            "api_key_configured": bool(client),
            "sandbox_enabled": is_sandbox_active(),
            "agent_tools_enabled": _env_bool("AGENT_TOOLS_ENABLED", True),
            "github": github_tools.github_status_info(),
            "primary_models": _primary_models(),
            "max_model_attempts": _MAX_MODEL_ATTEMPTS,
            "timeout_ms": _GEMINI_TIMEOUT_MS,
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
    with _route_info_lock:
        last_copy = dict(_last_route_info)
    return jsonify({
        "sandbox_enabled": is_sandbox_active(),
        "sandbox_mock": _env_bool("SANDBOX_MOCK", False),
        "agent_tools_enabled": _env_bool("AGENT_TOOLS_ENABLED", True),
        "github": github_tools.github_status_info(),
        "max_model_attempts": _MAX_MODEL_ATTEMPTS,
        "timeout_ms": _GEMINI_TIMEOUT_MS,
        "last_route": last_copy,
    })


@app.post("/api/omni-route")
def omni_route_api():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or data.get("message") or "").strip()
    mode = (data.get("mode") or "auto").strip().lower()
    sandbox_flag = bool(data.get("sandbox", False))
    use_tools = bool(data.get("use_tools", True))
    system_instruction = data.get("system_instruction") or application.DEFAULT_SYSTEM_PROMPT

    if not prompt:
        return jsonify({"ok": False, "reply": "Sorğu mətni boş ola bilməz."}), 400

    result = run_omni_route(
        prompt=prompt,
        system_instruction=system_instruction,
        mode=mode,
        sandbox_flag=sandbox_flag,
        use_tools=use_tools,
        history=data.get("history"),
    )
    return jsonify(result), (200 if result.get("ok") else 502)


application.ask_ai = ask_ai
application.run_omni_route = run_omni_route
