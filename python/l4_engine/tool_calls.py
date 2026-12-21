"""Qwen4 XML tool-call parsing, schema-aware argument coercion, and Turn-2 normalization."""
from __future__ import annotations

import json
import re
import uuid
from typing import Any, Mapping, Sequence


_FUNC_OPEN_RE = re.compile(r"<function=([^>\r\n]+)>")
_PARAM_RE = re.compile(r"<parameter=([^>\r\n]+)>(.*?)</parameter>", re.DOTALL)
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


def _strip_single_edge_newlines(raw: str) -> str:
    """Strip at most one template-inserted leading and trailing newline."""
    if raw.startswith("\r\n"):
        raw = raw[2:]
    elif raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\r\n"):
        raw = raw[:-2]
    elif raw.endswith("\n"):
        raw = raw[:-1]
    return raw


def build_tool_schema_map(tools: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    """Extract {function_name: parameters_json_schema} from OpenAI `tools` entries."""
    out: dict[str, dict[str, Any]] = {}
    if not tools:
        return out
    for tool in tools:
        if not isinstance(tool, Mapping):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), Mapping) else tool
        name = fn.get("name")
        params = fn.get("parameters")
        if isinstance(name, str) and name and isinstance(params, Mapping):
            out[name] = dict(params)
    return out


def _matches_json_type(val: Any, expected: str) -> bool:
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "array":
        return isinstance(val, list)
    if expected == "object":
        return isinstance(val, dict)
    if expected == "null":
        return val is None
    return False


def _coerce_param_value(raw: str, prop_schema: Mapping[str, Any] | None) -> Any:
    """Coerce Qwen4 XML parameter text using its JSON Schema type; unknown/string stays raw."""
    if not isinstance(prop_schema, Mapping):
        return raw
    typ = prop_schema.get("type")
    if typ == "string":
        return raw
    if isinstance(typ, str):
        if typ not in ("integer", "number", "boolean", "array", "object", "null"):
            return raw
        try:
            parsed = json.loads(raw)
        except Exception:
            return raw
        return parsed if _matches_json_type(parsed, typ) else raw
    if isinstance(typ, list):
        if "string" in typ:
            return raw
        try:
            parsed = json.loads(raw)
        except Exception:
            return raw
        if any(isinstance(t, str) and _matches_json_type(parsed, t) for t in typ):
            return parsed
        return raw
    return raw


def parse_tool_call_body(
    body: str,
    tool_schemas: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    call_id: str | None = None,
) -> dict[str, Any] | None:
    """Parse `<function=NAME>...</function>` inner XML into an OpenAI tool_call object."""
    m = _FUNC_OPEN_RE.search(body)
    if not m:
        return None
    name = m.group(1).strip()
    if not name:
        return None
    after_open = body[m.end() :]
    close_idx = after_open.find("</function>")
    if close_idx < 0:
        return None
    func_body = after_open[:close_idx]

    params_schema = tool_schemas.get(name) if tool_schemas else None
    props = params_schema.get("properties") if isinstance(params_schema, Mapping) else None
    if not isinstance(props, Mapping):
        props = {}

    args: dict[str, Any] = {}
    for pm in _PARAM_RE.finditer(func_body):
        key = pm.group(1).strip()
        if not key:
            continue
        val_raw = _strip_single_edge_newlines(pm.group(2))
        args[key] = _coerce_param_value(val_raw, props.get(key))

    return {
        "id": call_id or f"call_{uuid.uuid4().hex[:16]}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


def extract_tool_calls_from_text(
    text: str,
    tool_schemas: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Fallback plain-text `<tool_call>...</tool_call>` extractor."""
    if "<tool_call>" not in text:
        return text, []
    calls: list[dict[str, Any]] = []
    parts: list[str] = []
    cursor = 0
    for m in _TOOL_CALL_BLOCK_RE.finditer(text):
        parsed = parse_tool_call_body(m.group(1), tool_schemas)
        if parsed is None:
            parts.append(text[cursor : m.end()])
        else:
            parts.append(text[cursor : m.start()])
            calls.append(parsed)
        cursor = m.end()
    parts.append(text[cursor:])
    return "".join(parts), calls


def _parse_args_to_dict(raw_args: Any) -> dict[str, Any]:
    if raw_args is None:
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s:
            return {}
        parsed = json.loads(s)
        if not isinstance(parsed, dict):
            raise ValueError("`tool_calls[].function.arguments` must decode to a JSON object")
        return parsed
    raise ValueError("`tool_calls[].function.arguments` must be a JSON object or JSON object string")


def normalize_messages_for_template(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI JSON-string `tool_calls[].function.arguments` to dicts for Qwen4's Jinja template."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict) or not msg.get("tool_calls"):
            out.append(msg)
            continue
        raw_tcs = msg["tool_calls"]
        if not isinstance(raw_tcs, list):
            out.append(msg)
            continue
        changed = False
        new_tcs: list[Any] = []
        for tc in raw_tcs:
            if not isinstance(tc, dict):
                new_tcs.append(tc)
                continue
            fn = tc.get("function")
            if isinstance(fn, dict) and "arguments" in fn and not isinstance(fn.get("arguments"), dict):
                new_fn = dict(fn)
                new_fn["arguments"] = _parse_args_to_dict(fn.get("arguments"))
                new_tc = dict(tc)
                new_tc["function"] = new_fn
                new_tcs.append(new_tc)
                changed = True
            elif "arguments" in tc and not isinstance(tc.get("arguments"), dict):
                new_tc = dict(tc)
                new_tc["arguments"] = _parse_args_to_dict(tc.get("arguments"))
                new_tcs.append(new_tc)
                changed = True
            else:
                new_tcs.append(tc)
        if changed:
            new_msg = dict(msg)
            new_msg["tool_calls"] = new_tcs
            out.append(new_msg)
        else:
            out.append(msg)
    return out
