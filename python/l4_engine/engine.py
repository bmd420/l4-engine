"""High-level zero-PyTorch Python engine API wrapping `_l4_engine.Qwen4Runner`."""
from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
from typing import Any, Iterator, Sequence

from . import _l4_engine
from .tokenizer import Qwen4Tokenizer, split_thinking, split_thinking_and_tool_ids
from .tool_calls import build_tool_schema_map, extract_tool_calls_from_text, parse_tool_call_body


def _partial_tag_suffix(text: str, tag: str) -> int:
    """Length of the longest non-empty suffix of `text` that is a strict prefix of `tag`."""
    max_k = min(len(text), len(tag) - 1)
    for k in range(max_k, 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


DEFAULT_MODEL_REPO = "willyb23/Qwen4-35B-A3B-NVFP4-FP8-Dense"
DEFAULT_DFLASH2_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"


@dataclass
class EngineConfig:
    model: str = DEFAULT_MODEL_REPO
    dflash2: str | None = DEFAULT_DFLASH2_REPO
    tokenizer_source: str | None = None
    max_seq_len: int = 8192
    max_prefill_chunk: int = 512
    fp8_lm_head: bool = True
    fp8_mhc: bool = True
    fp8_tc_prefill: bool = True
    nvfp4_kv: bool = False
    fp8_idx_k: bool = True
    kv_vram_tokens: int = 0
    use_cuda_graph: bool = True
    dflash2_fp8: bool = True
    dflash2_shortlist: bool = False
    dflash2_shortlist_nvfp4: bool = True
    dflash2_shortlist_size: int = 16384
    dflash2_adaptive_verify: bool = True
    overlap_commit_full_head: bool = False
    use_side_stream: bool = False
    use_gdn_tc: bool = False
    use_qsa_fa2: bool = True
    moe_spec_budget: int = 0
    moe_spec_exact_slots: int = 1
    moe_spec_conf_thresh: float = 0.70
    max_layers: int = -1
    skip_engram: bool = False
    http_streams: int = 12
    hf_token: str = ""
    verbose: bool = True

    def to_runner_options(self) -> _l4_engine.RunnerOptions:
        opts = _l4_engine.RunnerOptions()
        opts.max_seq_len = self.max_seq_len
        opts.max_prefill_chunk = self.max_prefill_chunk
        opts.fp8_lm_head = self.fp8_lm_head
        opts.fp8_mhc = self.fp8_mhc
        opts.fp8_tc_prefill = self.fp8_tc_prefill
        opts.nvfp4_kv = self.nvfp4_kv
        opts.fp8_idx_k = self.fp8_idx_k
        opts.kv_vram_tokens = self.kv_vram_tokens
        opts.use_cuda_graph = self.use_cuda_graph
        opts.max_layers = self.max_layers
        opts.skip_engram = self.skip_engram
        opts.verbose = self.verbose
        opts.dflash2_dir = self.dflash2 or ""
        opts.dflash2_fp8 = self.dflash2_fp8
        opts.dflash2_shortlist = self.dflash2_shortlist
        opts.dflash2_shortlist_nvfp4 = self.dflash2_shortlist_nvfp4
        opts.dflash2_shortlist_size = self.dflash2_shortlist_size
        opts.dflash2_adaptive_verify = self.dflash2_adaptive_verify
        opts.overlap_commit_full_head = self.overlap_commit_full_head
        opts.use_side_stream = self.use_side_stream
        opts.use_gdn_tc = self.use_gdn_tc
        opts.use_qsa_fa2 = self.use_qsa_fa2
        opts.moe_spec_budget = self.moe_spec_budget
        opts.moe_spec_exact_slots = self.moe_spec_exact_slots
        opts.moe_spec_conf_thresh = self.moe_spec_conf_thresh
        opts.http_streams = self.http_streams
        opts.hf_token = self.hf_token
        return opts


@dataclass
class GenerationResult:
    text: str
    reasoning_content: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    avg_accept_len: float = 0.0
    vram_used_mib: int = 0
    vram_free_mib: int = 0


def _build_sampling_params(
    *,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    seed: int,
    stop_token_ids: Sequence[int],
) -> _l4_engine.SamplingParams:
    sp = _l4_engine.SamplingParams()
    sp.max_new_tokens = int(max_tokens)
    sp.temperature = float(temperature)
    sp.top_p = float(top_p)
    sp.top_k = int(top_k)
    sp.seed = int(seed)
    sp.stop_on_eos = True
    sp.stop_token_ids = [int(x) for x in stop_token_ids]
    return sp


class _RollingStopMatcher:
    """O(len(delta) * num_stops) rolling-suffix stop-string detector."""

    def __init__(self, stops: Sequence[str]) -> None:
        self._stops = [s for s in stops if s]
        self._max_len = max((len(s) for s in self._stops), default=0)
        self._tail = ""
        self._pending = ""

    def __bool__(self) -> bool:
        return bool(self._stops)

    def feed(self, delta: str) -> int | None:
        """Returns cut offset inside `delta` (<= 0 if match started in prior tail), or None."""
        if not self._stops or not delta:
            return None
        prev_len = len(self._tail)
        combined = self._tail + delta
        cut_pos: int | None = None
        for s in self._stops:
            idx = combined.find(s)
            if idx >= 0 and (cut_pos is None or idx < cut_pos):
                cut_pos = idx
        if cut_pos is not None:
            return cut_pos - prev_len
        if self._max_len > 1:
            self._tail = combined[-(self._max_len - 1) :]
        else:
            self._tail = ""
        return None

    def holdback_feed(self, delta: str) -> tuple[str, bool]:
        """Holds back up to max_stop_len-1 chars so straddling stop prefixes never leak over SSE."""
        if not self._stops:
            return delta, False
        self._pending += delta
        cut_pos: int | None = None
        for s in self._stops:
            idx = self._pending.find(s)
            if idx >= 0 and (cut_pos is None or idx < cut_pos):
                cut_pos = idx
        if cut_pos is not None:
            emit = self._pending[:cut_pos]
            self._pending = ""
            return emit, True
        keep = self._max_len - 1
        if keep <= 0:
            emit = self._pending
            self._pending = ""
            return emit, False
        if len(self._pending) > keep:
            emit = self._pending[:-keep]
            self._pending = self._pending[-keep:]
            return emit, False
        return "", False

    def flush(self) -> str:
        rem = self._pending
        self._pending = ""
        return rem


class Qwen4Engine:
    """Zero-PyTorch bare-metal Qwen4-35B-A3B engine for Google Colab L4."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL_REPO,
        *,
        dflash2: str | None = DEFAULT_DFLASH2_REPO,
        config: EngineConfig | None = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = EngineConfig(model=model, dflash2=dflash2, **kwargs)
        self.config = config
        self._lock = threading.Lock()
        self.tokenizer = Qwen4Tokenizer.from_pretrained(
            config.tokenizer_source or config.model,
            hf_token=config.hf_token,
        )
        self.runner = _l4_engine.Qwen4Runner()
        self.runner.load(config.model, config.to_runner_options())

    def close(self) -> None:
        with self._lock:
            self.runner.release()

    def __enter__(self) -> "Qwen4Engine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def health(self) -> dict[str, Any]:
        info = _l4_engine.build_info()
        info["model"] = self.config.model
        info["dflash2"] = self.runner.has_dflash2()
        info["max_seq_len"] = self.config.max_seq_len
        info["nvfp4_kv"] = self.config.nvfp4_kv
        info["is_paged_kv"] = self.runner.is_paged_kv()
        info["paged_hot_tokens"] = self.runner.paged_hot_tokens()
        return info

    def _finish_reason(
        self,
        token_ids: Sequence[int],
        max_tokens: int,
        stop_ids: set[int],
        hit_stop_str: bool,
        *,
        has_tool_calls: bool = False,
        truncated_tool_call: bool = False,
    ) -> str:
        if hit_stop_str:
            return "stop"
        if truncated_tool_call:
            return "length"
        if has_tool_calls:
            return "tool_calls"
        if token_ids and int(token_ids[-1]) in stop_ids:
            return "stop"
        if len(token_ids) >= max_tokens:
            return "length"
        return "stop"

    def _trim_stop_tokens(self, token_ids: list[int], stop_ids: set[int]) -> list[int]:
        if token_ids and int(token_ids[-1]) in stop_ids:
            return token_ids[:-1]
        return token_ids

    def generate_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        stop_token_ids: Sequence[int] | None = None,
    ) -> tuple[list[int], _l4_engine.StepTiming]:
        stops = list(stop_token_ids) if stop_token_ids is not None else list(self.tokenizer.stop_token_ids)
        sp = _build_sampling_params(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop_token_ids=stops,
        )
        with self._lock:
            out_ids, timing = self.runner.generate([int(t) for t in prompt_ids], sp, None)
        return list(out_ids), timing

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        stop: Sequence[str] | str | None = None,
        stop_token_ids: Sequence[int] | None = None,
    ) -> GenerationResult:
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        return self._generate_from_ids(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop=stop,
            stop_token_ids=stop_token_ids,
            parse_thinking=False,
            started_in_thinking=False,
        )

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        stop: Sequence[str] | str | None = None,
        reasoning_effort: str | None = "off",
        enable_thinking: bool | None = None,
        preserve_thinking: bool = True,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> GenerationResult:
        prompt_ids, started_in_thinking = self.tokenizer.encode_chat(
            messages,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            tools=tools,
        )
        return self._generate_from_ids(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop=stop,
            stop_token_ids=None,
            parse_thinking=True,
            started_in_thinking=started_in_thinking,
            parse_tools=bool(tools),
            tool_schemas=build_tool_schema_map(tools) if tools else None,
        )

    def _generate_from_ids(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        stop: Sequence[str] | str | None,
        stop_token_ids: Sequence[int] | None,
        parse_thinking: bool,
        started_in_thinking: bool,
        parse_tools: bool = False,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
    ) -> GenerationResult:
        stops_str = [stop] if isinstance(stop, str) else list(stop or ())
        stops_tok = list(stop_token_ids) if stop_token_ids is not None else list(self.tokenizer.stop_token_ids)
        stop_set = set(stops_tok) | {self.runner.eos_token_id()}

        sp = _build_sampling_params(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop_token_ids=stops_tok,
        )

        hit_stop_str = False
        detok = self.tokenizer.new_stream_detokenizer(skip_special_tokens=True) if stops_str else None
        matcher = _RollingStopMatcher(stops_str)

        def _on_tok(tid: int) -> bool:
            nonlocal hit_stop_str
            if detok is None or int(tid) in stop_set:
                return True
            delta = detok.push(int(tid))
            if delta and matcher.feed(delta) is not None:
                hit_stop_str = True
                return False
            return True

        with self._lock:
            raw_ids, timing = self.runner.generate(prompt_ids, sp, _on_tok if stops_str else None)

        raw_ids = list(raw_ids)
        clean_ids = self._trim_stop_tokens(raw_ids, stop_set)
        hit_eos = bool(raw_ids and int(raw_ids[-1]) in stop_set)
        reasoning: str | None = None
        tool_calls: list[dict[str, Any]] = []
        truncated_tool_call = False
        if parse_thinking or parse_tools:
            ts_id = getattr(self.tokenizer, "think_start_id", None) if parse_thinking else None
            te_id = getattr(self.tokenizer, "think_end_id", None) if parse_thinking else None
            tcs_id = getattr(self.tokenizer, "tool_call_start_id", None) if parse_tools else None
            tce_id = getattr(self.tokenizer, "tool_call_end_id", None) if parse_tools else None
            r_ids, c_ids, tb_ids_list, unclosed_ids, saw_think_tok, saw_tool_tok = split_thinking_and_tool_ids(
                clean_ids,
                ts_id,
                te_id,
                tcs_id,
                tce_id,
                parse_thinking=parse_thinking,
                parse_tools=parse_tools,
                started_in_thinking=started_in_thinking,
            )
            if parse_thinking and saw_think_tok:
                reasoning = self.tokenizer.decode(r_ids, skip_special_tokens=True).strip() or None
                text = self.tokenizer.decode(c_ids, skip_special_tokens=True).lstrip("\n")
            elif parse_tools and saw_tool_tok:
                text = self.tokenizer.decode(c_ids, skip_special_tokens=True)
                if parse_thinking:
                    reasoning, text = split_thinking(text, started_in_thinking=started_in_thinking)
            else:
                text = self.tokenizer.decode(clean_ids, skip_special_tokens=True)
                if parse_thinking:
                    reasoning, text = split_thinking(text, started_in_thinking=started_in_thinking)

            if parse_tools:
                for tb_ids in tb_ids_list:
                    tb_txt = self.tokenizer.decode(tb_ids, skip_special_tokens=True)
                    parsed_tc = parse_tool_call_body(tb_txt, tool_schemas)
                    if parsed_tc is not None:
                        tool_calls.append(parsed_tc)
                    elif tb_txt:
                        text += tb_txt
                if unclosed_ids:
                    ut_txt = self.tokenizer.decode(unclosed_ids, skip_special_tokens=True)
                    parsed_ut = parse_tool_call_body(ut_txt, tool_schemas) if (hit_eos and not hit_stop_str) else None
                    if parsed_ut is not None:
                        tool_calls.append(parsed_ut)
                    else:
                        text += ut_txt
                        if len(raw_ids) >= max_tokens and not hit_eos:
                            truncated_tool_call = True
                elif not saw_tool_tok:
                    text, extra_tcs = extract_tool_calls_from_text(text, tool_schemas)
                    tool_calls.extend(extra_tcs)
        else:
            text = self.tokenizer.decode(clean_ids, skip_special_tokens=True)

        for s in stops_str:
            if s:
                idx = text.find(s)
                if idx >= 0:
                    text = text[:idx]
                    tool_calls = []
                    hit_stop_str = True
                if reasoning:
                    r_idx = reasoning.find(s)
                    if r_idx >= 0:
                        reasoning = reasoning[:r_idx].strip() or None
                        text = ""
                        tool_calls = []
                        hit_stop_str = True

        return GenerationResult(
            text=text,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            token_ids=clean_ids,
            prompt_tokens=len(prompt_ids),
            completion_tokens=len(clean_ids),
            finish_reason=self._finish_reason(
                raw_ids,
                max_tokens,
                stop_set,
                hit_stop_str,
                has_tool_calls=bool(tool_calls),
                truncated_tool_call=truncated_tool_call,
            ),
            prefill_ms=timing.prefill_ms,
            decode_ms=timing.decode_ms_total,
            prefill_tok_s=timing.prefill_tok_s,
            decode_tok_s=timing.decode_tok_s,
            avg_accept_len=timing.avg_accept_len,
            vram_used_mib=timing.vram_used_mib,
            vram_free_mib=timing.vram_free_mib,
        )

    def stream_ids(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        stop: Sequence[str] | str | None = None,
        stop_token_ids: Sequence[int] | None = None,
        parse_thinking: bool = False,
        started_in_thinking: bool = False,
        parse_tools: bool = False,
        tool_schemas: dict[str, dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream structured token delta dicts live as C++ emits each token."""
        stops_str = [stop] if isinstance(stop, str) else list(stop or ())
        stops_tok = list(stop_token_ids) if stop_token_ids is not None else list(self.tokenizer.stop_token_ids)
        stop_set = set(stops_tok) | {self.runner.eos_token_id()}
        pids = [int(t) for t in prompt_ids]
        sp = _build_sampling_params(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop_token_ids=stops_tok,
        )

        q: queue.Queue[tuple[str, Any]] = queue.Queue()
        cancel = threading.Event()

        def _worker() -> None:
            try:
                def _cb(tid: int) -> bool:
                    if cancel.is_set():
                        return False
                    q.put(("tok", int(tid)))
                    return not cancel.is_set()

                with self._lock:
                    out_ids, timing = self.runner.generate(pids, sp, _cb)
                q.put(("done", (list(out_ids), timing)))
            except Exception as exc:
                q.put(("err", exc))

        th = threading.Thread(target=_worker, daemon=True)
        th.start()

        detok = self.tokenizer.new_stream_detokenizer(skip_special_tokens=True)
        matcher = _RollingStopMatcher(stops_str)
        ts_id = getattr(self.tokenizer, "think_start_id", None) if parse_thinking else None
        te_id = getattr(self.tokenizer, "think_end_id", None) if parse_thinking else None
        tcs_id = getattr(self.tokenizer, "tool_call_start_id", None) if parse_tools else None
        tce_id = getattr(self.tokenizer, "tool_call_end_id", None) if parse_tools else None
        in_think = parse_thinking and started_in_thinking
        in_tool_call = False
        think_buf = ""
        open_buf = ""
        tool_buf = ""
        tc_idx = 0
        skip_leading_nl = False
        hit_stop_str = False
        truncated_tool_call = False

        def _emit_stream_text(text_chunk: str, as_reasoning: bool) -> list[dict[str, Any]]:
            nonlocal hit_stop_str, skip_leading_nl
            if not text_chunk:
                return []
            if not as_reasoning and skip_leading_nl:
                text_chunk = text_chunk.lstrip("\n")
                if not text_chunk:
                    return []
                skip_leading_nl = False
            if matcher:
                text_chunk, matched = matcher.holdback_feed(text_chunk)
                if matched:
                    hit_stop_str = True
                    cancel.set()
            if not text_chunk:
                return []
            if as_reasoning:
                return [{"reasoning_content": text_chunk, "content": None, "finish_reason": None}]
            return [{"reasoning_content": None, "content": text_chunk, "finish_reason": None}]

        def _emit_parsed_tool_call(body: str) -> list[dict[str, Any]]:
            nonlocal tc_idx
            parsed_tc = parse_tool_call_body(body, tool_schemas)
            if parsed_tc is not None:
                ev = {
                    "reasoning_content": None,
                    "content": None,
                    "tool_call": parsed_tc,
                    "tool_call_index": tc_idx,
                    "finish_reason": None,
                }
                tc_idx += 1
                return [ev]
            return _emit_stream_text(body, as_reasoning=False)

        def _consume_parsed_text(text_chunk: str) -> list[dict[str, Any]]:
            nonlocal in_think, in_tool_call, think_buf, open_buf, tool_buf, skip_leading_nl
            events: list[dict[str, Any]] = []
            pending = text_chunk
            while pending:
                if in_think:
                    think_buf += pending
                    pending = ""
                    end_i = think_buf.find("</think>")
                    if end_i >= 0:
                        r_part = think_buf[:end_i]
                        pending = think_buf[end_i + len("</think>") :]
                        think_buf = ""
                        in_think = False
                        skip_leading_nl = True
                        events.extend(_emit_stream_text(r_part, as_reasoning=True))
                    else:
                        hold = _partial_tag_suffix(think_buf, "</think>")
                        safe = len(think_buf) - hold
                        if safe > 0:
                            emit = think_buf[:safe]
                            think_buf = think_buf[safe:]
                            events.extend(_emit_stream_text(emit, as_reasoning=True))
                elif in_tool_call:
                    tool_buf += pending
                    pending = ""
                    end_i = tool_buf.find("</tool_call>")
                    if end_i >= 0:
                        tc_part = tool_buf[:end_i]
                        pending = tool_buf[end_i + len("</tool_call>") :]
                        tool_buf = ""
                        in_tool_call = False
                        skip_leading_nl = True
                        events.extend(_emit_parsed_tool_call(tc_part))
                else:
                    open_buf += pending
                    pending = ""
                    start_t = open_buf.find("<think>") if parse_thinking else -1
                    start_tc = open_buf.find("<tool_call>") if parse_tools else -1
                    if start_t >= 0 and (start_tc < 0 or start_t < start_tc):
                        c_part = open_buf[:start_t]
                        pending = open_buf[start_t + len("<think>") :]
                        open_buf = ""
                        in_think = True
                        events.extend(_emit_stream_text(c_part, as_reasoning=False))
                    elif start_tc >= 0:
                        c_part = open_buf[:start_tc]
                        pending = open_buf[start_tc + len("<tool_call>") :]
                        open_buf = ""
                        in_tool_call = True
                        tool_buf = ""
                        events.extend(_emit_stream_text(c_part, as_reasoning=False))
                    else:
                        hold_t = _partial_tag_suffix(open_buf, "<think>") if parse_thinking else 0
                        hold_tc = _partial_tag_suffix(open_buf, "<tool_call>") if parse_tools else 0
                        hold = max(hold_t, hold_tc)
                        safe = len(open_buf) - hold
                        if safe > 0:
                            emit = open_buf[:safe]
                            open_buf = open_buf[safe:]
                            events.extend(_emit_stream_text(emit, as_reasoning=False))
            return events

        try:
            while True:
                kind, payload = q.get()
                if kind == "err":
                    raise payload
                if kind == "tok":
                    tid = payload
                    if hit_stop_str or tid in stop_set:
                        continue
                    # Track <think>/<\/think> and <tool_call>/<\/tool_call> at token-ID level
                    # so special=true tokens stripped by skip_special_tokens=True still frame output.
                    if parse_thinking and not in_tool_call and ts_id is not None and tid == ts_id:
                        tail = detok.flush()
                        detok = self.tokenizer.new_stream_detokenizer(skip_special_tokens=True)
                        if tail:
                            for ev in _consume_parsed_text(tail):
                                yield ev
                        if not in_tool_call:
                            if open_buf:
                                for ev in _emit_stream_text(open_buf, as_reasoning=False):
                                    yield ev
                                open_buf = ""
                            if matcher and not hit_stop_str:
                                rem = matcher.flush()
                                if rem:
                                    yield {"reasoning_content": None, "content": rem, "finish_reason": None}
                            in_think = True
                            skip_leading_nl = False
                        continue
                    if parse_thinking and not in_tool_call and te_id is not None and tid == te_id:
                        tail = detok.flush()
                        detok = self.tokenizer.new_stream_detokenizer(skip_special_tokens=True)
                        if tail:
                            for ev in _consume_parsed_text(tail):
                                yield ev
                        if think_buf:
                            for ev in _emit_stream_text(think_buf, as_reasoning=True):
                                yield ev
                            think_buf = ""
                        if matcher and not hit_stop_str:
                            rem = matcher.flush()
                            if rem:
                                yield {"reasoning_content": rem, "content": None, "finish_reason": None}
                        in_think = False
                        skip_leading_nl = True
                        continue
                    if parse_tools and not in_think and not in_tool_call and tcs_id is not None and tid == tcs_id:
                        tail = detok.flush()
                        detok = self.tokenizer.new_stream_detokenizer(skip_special_tokens=True)
                        if tail:
                            for ev in _consume_parsed_text(tail):
                                yield ev
                        if not in_think and not in_tool_call:
                            if open_buf:
                                for ev in _emit_stream_text(open_buf, as_reasoning=False):
                                    yield ev
                                open_buf = ""
                            if matcher and not hit_stop_str:
                                rem = matcher.flush()
                                if rem:
                                    yield {"reasoning_content": None, "content": rem, "finish_reason": None}
                            in_tool_call = True
                            tool_buf = ""
                        continue
                    if parse_tools and in_tool_call and tce_id is not None and tid == tce_id:
                        tail = detok.flush()
                        detok = self.tokenizer.new_stream_detokenizer(skip_special_tokens=True)
                        if tail:
                            tool_buf += tail
                        for ev in _emit_parsed_tool_call(tool_buf):
                            yield ev
                        tool_buf = ""
                        in_tool_call = False
                        skip_leading_nl = True
                        continue
                    delta = detok.push(tid)
                    if not delta:
                        continue
                    if parse_thinking or parse_tools:
                        for ev in _consume_parsed_text(delta):
                            yield ev
                    else:
                        for ev in _emit_stream_text(delta, as_reasoning=False):
                            yield ev
                elif kind == "done":
                    raw_ids, timing = payload
                    hit_eos = bool(raw_ids and int(raw_ids[-1]) in stop_set)
                    tail = detok.flush()
                    if tail:
                        if parse_thinking or parse_tools:
                            for ev in _consume_parsed_text(tail):
                                yield ev
                        else:
                            for ev in _emit_stream_text(tail, as_reasoning=False):
                                yield ev
                    if parse_tools and in_tool_call and tool_buf:
                        parsed_ut = parse_tool_call_body(tool_buf, tool_schemas) if (hit_eos and not hit_stop_str) else None
                        if parsed_ut is not None:
                            yield {
                                "reasoning_content": None,
                                "content": None,
                                "tool_call": parsed_ut,
                                "tool_call_index": tc_idx,
                                "finish_reason": None,
                            }
                            tc_idx += 1
                        else:
                            for ev in _emit_stream_text(tool_buf, as_reasoning=False):
                                yield ev
                            if len(raw_ids) >= max_tokens and not hit_eos:
                                truncated_tool_call = True
                        tool_buf = ""
                        in_tool_call = False
                    if parse_thinking or parse_tools:
                        if think_buf:
                            for ev in _emit_stream_text(think_buf, as_reasoning=True):
                                yield ev
                            think_buf = ""
                        if open_buf:
                            for ev in _emit_stream_text(open_buf, as_reasoning=False):
                                yield ev
                            open_buf = ""
                    if matcher and not hit_stop_str:
                        rem = matcher.flush()
                        if rem:
                            yield {
                                "reasoning_content": rem if (parse_thinking and in_think) else None,
                                "content": None if (parse_thinking and in_think) else rem,
                                "finish_reason": None,
                            }

                    clean_ids = self._trim_stop_tokens(raw_ids, stop_set)
                    yield {
                        "reasoning_content": None,
                        "content": None,
                        "finish_reason": self._finish_reason(
                            raw_ids,
                            max_tokens,
                            stop_set,
                            hit_stop_str,
                            has_tool_calls=(tc_idx > 0),
                            truncated_tool_call=truncated_tool_call,
                        ),
                        "usage": {
                            "prompt_tokens": len(pids),
                            "completion_tokens": len(clean_ids),
                            "total_tokens": len(pids) + len(clean_ids),
                        },
                        "l4_stats": {
                            "prefill_ms": round(timing.prefill_ms, 2),
                            "decode_ms": round(timing.decode_ms_total, 2),
                            "prefill_tok_s": round(timing.prefill_tok_s, 2),
                            "decode_tok_s": round(timing.decode_tok_s, 2),
                            "avg_accept_len": round(timing.avg_accept_len, 3),
                            "vram_used_mib": timing.vram_used_mib,
                            "vram_free_mib": timing.vram_free_mib,
                        },
                    }
                    break
        finally:
            cancel.set()
            th.join(timeout=5.0)

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        stop: Sequence[str] | str | None = None,
    ) -> Iterator[str]:
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        for ev in self.stream_ids(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop=stop,
            parse_thinking=False,
        ):
            if ev.get("content"):
                yield ev["content"]

    def stream_chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        seed: int = 42,
        stop: Sequence[str] | str | None = None,
        reasoning_effort: str | None = "off",
        enable_thinking: bool | None = None,
        preserve_thinking: bool = True,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        prompt_ids, started_in_thinking = self.tokenizer.encode_chat(
            messages,
            add_generation_prompt=True,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
            tools=tools,
        )
        yield from self.stream_ids(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop=stop,
            parse_thinking=True,
            started_in_thinking=started_in_thinking,
            parse_tools=bool(tools),
            tool_schemas=build_tool_schema_map(tools) if tools else None,
        )
