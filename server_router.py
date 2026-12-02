import os
import re
import threading
import time

import server_agent as application
from flask import jsonify

app = application.app
client = application.client

_MODEL_CACHE_SECONDS = 600
# The first fallback is the model named in Google's error sent by the user.
# Configure GEMINI_MODEL_FALLBACKS as comma-separated model IDs to override these.
_DEFAULT_FALLBACKS = ("gemini-3.5-flash-lite", "gemini-2.5-flash")
_model_cache = {"expires_at": 0.0, "models": []}
_model_cache_lock = threading.Lock()


def _version_key(model_id):
    match = re.search(r"gemini-(\d+(?:\.\d+)*)", model_id.lower())
    return tuple(int(part) for part in match.group(1).split(".")) if match else ()


def _model_rank(model_id):
    normalized = model_id.lower()
    family = 3 if "flash" in normalized else 2 if "pro" in normalized else 1
    full_model = 0 if "flash-lite" in normalized else 1
    stable = 0 if any(word in normalized for word in ("preview", "experimental", "thinking")) else 1
    return family, _version_key(normalized), full_model, stable


def _fallback_models():
    configured = os.environ.get("GEMINI_MODEL_FALLBACKS", "")
    extra = [item.strip() for item in configured.split(",") if item.strip()]
    return list(dict.fromkeys(extra + list(_DEFAULT_FALLBACKS)))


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
        # Listing can omit models or return an empty list for some API-key setups.
        # Keep explicit candidates so a list endpoint failure does not block chat.
        discovered.extend(model for model in _fallback_models() if model not in discovered)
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

    discovery_error = None
    try:
        models = _discover_models()
    except Exception as error:
        # Continue with known fallback IDs if the model-list API itself fails.
        discovery_error = error
        models = _fallback_models()

    if not models:
        return "Gemini modeli tapılmadı. Render-də GEMINI_MODEL_FALLBACKS dəyişəninə əlçatan model ID-ləri əlavə et."

    errors = []
    for model_id in models:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=f"{system_instruction}\n\nSorğu: {prompt}",
            )
            # Record the working model first so future requests use it first.
            with _model_cache_lock:
                _model_cache["models"] = [model_id] + [item for item in _model_cache["models"] if item != model_id]
                _model_cache["expires_at"] = time.monotonic() + _MODEL_CACHE_SECONDS
            return response.text or "Boş cavab qayıtdı."
        except Exception as error:
            errors.append(f"{model_id}: {error}")
            if _is_model_unavailable(error):
                continue
            # Quota, key, permission, and network failures are not solved by trying
            # a different model; surface the actual API error instead.
            return f"AI xətası ({model_id}): {error}"

    details = "; ".join(errors)
    if discovery_error:
        details = f"Model siyahısı xətası: {discovery_error}; {details}"
    return f"Heç bir Gemini modeli əlçatan olmadı. Sınanılanlar: {details}"


@app.get("/models")
def model_status():
    """Show model IDs found for this API key without exposing the key."""
    try:
        models = _discover_models() if client else []
        return jsonify({"api_key_configured": bool(client), "models": models, "fallbacks": _fallback_models()})
    except Exception as error:
        return jsonify({"api_key_configured": bool(client), "models": _fallback_models(), "discovery_error": str(error)}), 200


# Existing Flask routes resolve ask_ai from server_agent's module globals.
application.ask_ai = ask_ai
