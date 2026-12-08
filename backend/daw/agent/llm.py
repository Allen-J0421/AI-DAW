"""Thin wrapper around the Gemini API (google-genai). The rest of the code never
imports the SDK directly, so swapping providers touches only this file."""
from .. import config


class LLMUnavailable(RuntimeError):
    pass


def available() -> bool:
    return bool(config.gemini_api_key())


_client = None


def client():
    global _client
    if not available():
        raise LLMUnavailable("No GEMINI_API_KEY set (add it to app/.env)")
    if _client is None:
        from google import genai
        from google.genai import types
        _client = genai.Client(api_key=config.gemini_api_key(),
                               http_options=types.HttpOptions(timeout=int(config.LLM_TIMEOUT_S * 1000)))
    return _client


def _call(**kwargs):
    """generate_content with retries on transient overload (429 / 5xx): 1 s, then 3 s."""
    import time
    from google.genai import errors
    for wait in (1.0, 3.0, None):
        try:
            return client().models.generate_content(**kwargs)
        except (errors.ServerError, errors.ClientError) as exc:
            if wait is None or not (getattr(exc, "code", 0) == 429 or getattr(exc, "code", 0) >= 500):
                raise
            time.sleep(wait)


def generate_json(model: str, system: str, prompt: str, schema: dict):
    """One call that must return JSON matching `schema`. Returns (parsed_dict, response)."""
    import json

    from google.genai import types
    resp = _call(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json",
                                           response_json_schema=schema))
    text = resp.text or "{}"
    return json.loads(text), resp


def tool_declarations(specs: list[dict]):
    from google.genai import types
    return [types.Tool(function_declarations=[
        types.FunctionDeclaration(name=s["name"], description=s["description"], parameters_json_schema=s["parameters"])
        for s in specs])]


def generate_with_tools(model: str, system: str, contents: list, tools, mode: str = "VALIDATED"):
    """One step of a manual tool loop. mode VALIDATED constrains calls to the declared schemas;
    the caller falls back to AUTO if the model rejects it."""
    from google.genai import types
    return _call(
        model=model, contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system, tools=tools,
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode=mode)),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)))


def user_text(text: str):
    from google.genai import types
    return types.Content(role="user", parts=[types.Part.from_text(text=text)])


def function_responses(results: list[tuple[str, str | None, dict]]):
    """results: (name, call_id, response_dict) → one user Content with all function responses."""
    from google.genai import types
    parts = [types.Part.from_function_response(name=n, response=r, id=i) if i else
             types.Part.from_function_response(name=n, response=r) for n, i, r in results]
    return types.Content(role="user", parts=parts)
