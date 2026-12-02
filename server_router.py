import re
import threading
import time

import server_agent as application

app = application.app

# Reuse the API client initialized by server_agent from GEMINI_API_KEY.
client = application.client

_MODEL_CACHE_SECONDS = 600
_model_cache = {"expires_at": 0.0, "models": []}
_model_cache_lock = threading.Lock()


def _version_key(model_id):
    match = re.search(r"gemini-(\d+(?:\.\d+)*)", model_id.lower())
    if not match:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def _model_rank(model_id):
    normalized = model_id.lower()
    # Prefer current Flash models for fast, cost-effective chat; then Pro.
    if "flash" in normalized:
        family = 3
    elif "pro" in normalized:
        family = 2
    else:
        family = 1
    # For the same release, prefer full Flash over Flash-Lite.
    full_model = 0 if "flash-lite" in normalized else 1
    preview = 0 if "preview" in normalized or "experimental" in normalized else 1
    return family, _version_key(normalized), full_model, preview


def _discover_models():
    now = time.monotonic()
    with _model_cache_lock:
        if now < _model_cache["expires_at"]:
            return list(_model_cache["models"])

        discovered = []
        if client:
            for model in client.models.list():
                name = getattr(model, "name", "") or ""
                model_id = name.rsplit("/", 1)[-1]
                if not model_id.lower().startswith("gemini-"):
                    continue
                actions = getattr(model, "supported_actions", None) or []
                if actions and "generateContent" not in actions:
                    continue
                discovered.append(model_id)

        discovered = sorted(set(discovered), key=_model_rank, reverse=True)
        _model_cache["models"] = discovered
        _model_cache["expires_at"] = now + _MODEL_CACHE_SECONDS
        return list(discovered)


def _is_model_unavailable(error):
    message = str(error).lower()
    return (
        "404" in message
        or "not_found" in message
        or ("model" in message and any(term in message for term in ("not found", "not available", "not supported")))
    )


def ask_ai(prompt, system_instruction="Sən biznes və kodlaşdırma üzrə peşəkar server agentisən. Azərbaycan dilində aydın, praktik və nəticəyönümlü cavab ver."):
    if not client:
        return "⚠️ GEMINI_API_KEY təyin edilməyib! Render-də Environment Variables bölməsinə GEMINI_API_KEY əlavə et."

    try:
        models = _discover_models()
    except Exception as error:
        return f"Gemini modellərini avtomatik tapmaq mümkün olmadı: {error}"

    if not models:
        return "Bu API açarı üçün generateContent dəstəkləyən Gemini modeli tapılmadı. Google AI Studio-da API açarının və model əlçatanlığının aktiv olduğunu yoxla."

    last_error = None
    for model_id in models:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=f"{system_instruction}\n\nSorğu: {prompt}",
            )
            return response.text or "Boş cavab qayıtdı."
        except Exception as error:
            last_error = error
            if _is_model_unavailable(error):
                # Refresh discovery in case Google changed model availability.
                with _model_cache_lock:
                    _model_cache["expires_at"] = 0.0
                continue
            return f"AI xətası: {error}"

    return f"Tapılan Gemini modelləri sorğu üçün əlçatan olmadı ({', '.join(models)}). Son xəta: {last_error}"


# Flask route handlers look up ask_ai in server_agent's module globals.
application.ask_ai = ask_ai
