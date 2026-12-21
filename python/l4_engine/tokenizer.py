"""Zero-PyTorch Qwen4 tokenizer, Jinja2 chat template renderer, and UTF-8 streaming detokenizer."""
from __future__ import annotations

import json
import os
import pathlib
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Sequence

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from .tool_calls import normalize_messages_for_template


DEFAULT_STOP_TOKEN_IDS: tuple[int, ...] = (248046, 248044)  # <|im_end|>, <|endoftext|>

_GENERATION_TAG_RE = re.compile(r"\{%-?\s*(?:end)?generation\s*-?%\}")

_FALLBACK_CHAT_TEMPLATE = """\
{%- set effort = reasoning_effort if reasoning_effort is not none else ('off' if enable_thinking is sameas false else 'high') -%}
{{- '<|im_start|>system\\nReasoning effort is set to ' + effort + '.<|im_end|>\\n' -}}
{%- for message in messages -%}
{{- '<|im_start|>' + message['role'] + '\\n' + (message.get('content') or '') + '<|im_end|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n<think>' -}}
{%- if effort == 'off' -%}{{- '</think>' -}}{%- endif -%}
{%- endif -%}
"""


def _is_remote_source(source: str) -> bool:
    if source.startswith(("http://", "https://", "hf://")):
        return True
    p = pathlib.Path(source)
    if p.exists() and p.is_dir():
        return False
    return "/" in source


def _resolve_base_url(source: str) -> str:
    if source.startswith(("http://", "https://")):
        return source.rstrip("/")
    repo = source[5:] if source.startswith("hf://") else source
    rev = "main"
    if "@" in repo:
        repo, rev = repo.split("@", 1)
    repo = repo.rstrip("/")
    endpoint = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return f"{endpoint}/{repo}/resolve/{rev}"


class _CrossOriginSafeRedirect(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when redirecting across origins (e.g., HF -> Xet/CDN)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_host = urllib.parse.urlparse(req.full_url).netloc
        new_host = urllib.parse.urlparse(new_req.full_url).netloc
        if old_host != new_host:
            new_req.remove_header("Authorization")
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _fetch_text_asset(source: str, rel_paths: Sequence[str], hf_token: str = "") -> tuple[str | None, str | None]:
    """Load the first existing text file among `rel_paths` from either local dir or remote HTTPS (zero disk!)."""
    if not _is_remote_source(source):
        root = pathlib.Path(source)
        for rel in rel_paths:
            cand = root / rel
            if cand.is_file():
                return cand.read_text(encoding="utf-8"), str(cand)
        return None, None

    base = _resolve_base_url(source)
    tok = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    opener = urllib.request.build_opener(_CrossOriginSafeRedirect())

    for rel in rel_paths:
        url = f"{base}/{rel}"
        req = urllib.request.Request(url, headers={"User-Agent": "l4-engine/0.3"})
        if tok:
            req.add_header("Authorization", f"Bearer {tok}")
        try:
            with opener.open(req, timeout=30) as resp:
                return resp.read().decode("utf-8"), url
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            raise
    return None, None


class StreamingDetokenizer:
    """O(n) sliding-window UTF-8 and BPE-space safe incremental streaming detokenizer."""

    _COMPACT_TRIGGER = 24
    _ANCHOR_TOKENS = 4

    def __init__(self, tokenizer: Tokenizer, skip_special_tokens: bool = True) -> None:
        self._tok = tokenizer
        self._skip_special = skip_special_tokens
        self._win_ids: list[int] = []
        self._win_emitted: int = 0
        self._committed_chunks: list[str] = []

    def _maybe_compact(self, decoded: str) -> None:
        if len(self._win_ids) < self._COMPACT_TRIGGER or self._win_emitted < len(decoded):
            return
        keep = self._ANCHOR_TOKENS
        head = self._win_ids[:-keep]
        tail = self._win_ids[-keep:]
        head_txt = self._tok.decode(head, skip_special_tokens=self._skip_special)
        tail_txt = self._tok.decode(tail, skip_special_tokens=self._skip_special)
        if head_txt + tail_txt == decoded:
            if head_txt:
                self._committed_chunks.append(head_txt)
            self._win_ids = tail
            self._win_emitted = len(tail_txt)

    def push(self, token_id: int) -> str:
        self._win_ids.append(int(token_id))
        decoded = self._tok.decode(self._win_ids, skip_special_tokens=self._skip_special)
        # Hold back incomplete multi-byte UTF-8 trailing replacement chars until completed
        if decoded.endswith("\ufffd"):
            return ""
        if len(decoded) <= self._win_emitted:
            return ""
        delta = decoded[self._win_emitted :]
        self._win_emitted = len(decoded)
        self._maybe_compact(decoded)
        return delta

    def flush(self) -> str:
        if not self._win_ids:
            return ""
        decoded = self._tok.decode(self._win_ids, skip_special_tokens=self._skip_special)
        if len(decoded) <= self._win_emitted:
            return ""
        delta = decoded[self._win_emitted :]
        self._win_emitted = len(decoded)
        return delta

    @property
    def text(self) -> str:
        tail = self._tok.decode(self._win_ids, skip_special_tokens=self._skip_special) if self._win_ids else ""
        return "".join(self._committed_chunks) + tail


def split_thinking(text: str, started_in_thinking: bool = False) -> tuple[str | None, str]:
    """Split Qwen4 <think>...</think> reasoning block from final assistant content."""
    if started_in_thinking:
        end_idx = text.find("</think>")
        if end_idx >= 0:
            reasoning = text[:end_idx].strip()
            content = text[end_idx + len("</think>") :].lstrip("\n")
            return (reasoning or None), content
        return text.strip() or None, ""

    start_idx = text.find("<think>")
    if start_idx >= 0:
        end_idx = text.find("</think>", start_idx + len("<think>"))
        if end_idx >= 0:
            reasoning = text[start_idx + len("<think>") : end_idx].strip()
            content = (text[:start_idx] + text[end_idx + len("</think>") :]).lstrip("\n")
            return (reasoning or None), content
        reasoning = text[start_idx + len("<think>") :].strip()
        content = text[:start_idx]
        return (reasoning or None), content
    return None, text


def split_thinking_ids(
    token_ids: Sequence[int],
    think_start_id: int | None,
    think_end_id: int | None,
    started_in_thinking: bool = False,
) -> tuple[list[int], list[int], bool]:
    """Split token IDs on <think>/<\\/think> IDs (immune to skip_special_tokens=True)."""
    reasoning_ids: list[int] = []
    content_ids: list[int] = []
    in_think = started_in_thinking
    saw_think_tok = False
    for raw in token_ids:
        tid = int(raw)
        if think_start_id is not None and tid == think_start_id:
            saw_think_tok = True
            in_think = True
            continue
        if think_end_id is not None and tid == think_end_id:
            saw_think_tok = True
            in_think = False
            continue
        if in_think:
            reasoning_ids.append(tid)
        else:
            content_ids.append(tid)
    return reasoning_ids, content_ids, saw_think_tok


def split_thinking_and_tool_ids(
    token_ids: Sequence[int],
    think_start_id: int | None,
    think_end_id: int | None,
    tool_call_start_id: int | None,
    tool_call_end_id: int | None,
    *,
    parse_thinking: bool = True,
    parse_tools: bool = False,
    started_in_thinking: bool = False,
) -> tuple[list[int], list[int], list[list[int]], list[int], bool, bool]:
    """Split token IDs on special <think>/<\\/think> and <tool_call>/<\\/tool_call> tokens."""
    reasoning_ids: list[int] = []
    content_ids: list[int] = []
    tool_bodies_ids: list[list[int]] = []
    cur_tool_ids: list[int] = []

    in_think = parse_thinking and started_in_thinking
    in_tool = False
    saw_think_tok = False
    saw_tool_tok = False

    for raw in token_ids:
        tid = int(raw)
        if parse_thinking and not in_tool:
            if think_start_id is not None and tid == think_start_id:
                saw_think_tok = True
                in_think = True
                continue
            if think_end_id is not None and tid == think_end_id:
                saw_think_tok = True
                in_think = False
                continue
        if in_think:
            reasoning_ids.append(tid)
            continue
        if parse_tools:
            if not in_tool and tool_call_start_id is not None and tid == tool_call_start_id:
                saw_tool_tok = True
                in_tool = True
                cur_tool_ids = []
                continue
            if in_tool and tool_call_end_id is not None and tid == tool_call_end_id:
                saw_tool_tok = True
                tool_bodies_ids.append(cur_tool_ids)
                cur_tool_ids = []
                in_tool = False
                continue
        if in_tool:
            cur_tool_ids.append(tid)
        else:
            content_ids.append(tid)

    unclosed_tool_ids = cur_tool_ids if in_tool else []
    return reasoning_ids, content_ids, tool_bodies_ids, unclosed_tool_ids, saw_think_tok, saw_tool_tok


class Qwen4Tokenizer:
    """Zero-PyTorch Rust `tokenizers` + Jinja2 wrapper matching Qwen4's tokenizer-compat protocol."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        chat_template_src: str,
        stop_token_ids: Sequence[int] = DEFAULT_STOP_TOKEN_IDS,
    ) -> None:
        self.tokenizer = tokenizer
        self.stop_token_ids: list[int] = [int(x) for x in stop_token_ids]
        tok_to_id = getattr(tokenizer, "token_to_id", None)
        self.think_start_id: int | None = tok_to_id("<think>") if callable(tok_to_id) else None
        self.think_end_id: int | None = tok_to_id("</think>") if callable(tok_to_id) else None
        self.tool_call_start_id: int | None = tok_to_id("<tool_call>") if callable(tok_to_id) else None
        self.tool_call_end_id: int | None = tok_to_id("</tool_call>") if callable(tok_to_id) else None

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
        env.globals["raise_exception"] = self._raise_template_error
        cleaned_src = _GENERATION_TAG_RE.sub("", chat_template_src)
        self._template = env.from_string(cleaned_src)

    @staticmethod
    def _raise_template_error(msg: str) -> str:
        raise ValueError(f"Chat template error: {msg}")

    @classmethod
    def from_pretrained(cls, source: str, hf_token: str = "") -> "Qwen4Tokenizer":
        tok_json, tok_where = _fetch_text_asset(
            source,
            ("tokenizer.json", "tokenizer-compat/tokenizer.json"),
            hf_token=hf_token,
        )
        if tok_json is None:
            raise FileNotFoundError(
                f"Could not find tokenizer.json or tokenizer-compat/tokenizer.json in {source!r}"
            )
        tok = Tokenizer.from_str(tok_json)

        tpl_src, _ = _fetch_text_asset(
            source,
            ("chat_template.jinja", "tokenizer-compat/chat_template.jinja"),
            hf_token=hf_token,
        )
        if tpl_src is None:
            tc_str, _ = _fetch_text_asset(
                source,
                ("tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"),
                hf_token=hf_token,
            )
            if tc_str:
                tc = json.loads(tc_str)
                if isinstance(tc.get("chat_template"), str):
                    tpl_src = tc["chat_template"]
        if tpl_src is None:
            tpl_src = _FALLBACK_CHAT_TEMPLATE

        stop_ids = list(DEFAULT_STOP_TOKEN_IDS)
        gc_str, _ = _fetch_text_asset(source, ("generation_config.json",), hf_token=hf_token)
        if gc_str:
            gc = json.loads(gc_str)
            eos = gc.get("eos_token_id")
            if isinstance(eos, int):
                stop_ids = [eos]
            elif isinstance(eos, list) and eos:
                stop_ids = [int(x) for x in eos]

        return cls(tok, tpl_src, stop_ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode([int(t) for t in token_ids], skip_special_tokens=skip_special_tokens)

    def new_stream_detokenizer(self, skip_special_tokens: bool = True) -> StreamingDetokenizer:
        return StreamingDetokenizer(self.tokenizer, skip_special_tokens=skip_special_tokens)

    def render_chat_prompt(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        reasoning_effort: str | None = "off",
        enable_thinking: bool | None = None,
        preserve_thinking: bool = True,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[str, bool]:
        """Render messages into Qwen4 ChatML string. Returns (prompt_str, started_in_thinking)."""
        # Map OpenAI's "medium" cleanly to Qwen4's "low" if passed by an external OpenAI client
        # Normalize None (e.g. JSON `"reasoning_effort": null`) to "off" unless enable_thinking=True
        eff = reasoning_effort if reasoning_effort is not None else "off"
        if eff == "medium":
            eff = "low"
        if enable_thinking is False:
            eff = "off"
        elif enable_thinking is True and eff == "off":
            eff = "high"

        norm_messages = normalize_messages_for_template(messages)
        rendered = self._template.render(
            messages=norm_messages,
            tools=list(tools) if tools else None,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=eff,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
        )
        started_in_thinking = add_generation_prompt and rendered.rstrip().endswith("<think>")
        return rendered, started_in_thinking

    def encode_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        reasoning_effort: str | None = "off",
        enable_thinking: bool | None = None,
        preserve_thinking: bool = True,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[list[int], bool]:
        prompt, started_in_thinking = self.render_chat_prompt(
            messages,
            add_generation_prompt=add_generation_prompt,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            tools=tools,
        )
        # Special control tokens (<|im_start|>, <|im_end|>, <think>, </think>) live in tokenizer.json added_tokens
        return self.encode(prompt, add_special_tokens=True), started_in_thinking
