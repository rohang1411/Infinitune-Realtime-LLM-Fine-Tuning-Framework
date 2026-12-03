"""Template and masking engine (WP-D.4, WP-1.5): ONE place that turns a record into token ids and a loss mask.

Training, evaluation, serving and the UI preview all call this module, so what the preview shows is what the
trainer sees and what the server renders. The template hash is stored in the adapter manifest; serving refuses
an adapter whose template differs from the one it would apply (``check_template_compat``).

Design notes
------------
* Plain text (no chat template): ``prompt_completion`` keeps the trainer's long-standing behaviour. The prompt is
  encoded with special tokens, the response without, EOS is appended so the model learns to stop, and on overflow
  the PROMPT is cut from the left so the response (the label) always survives.
* Chat templates: the conversation is rendered with the tokenizer's own template. Assistant spans come from the
  template's ``{% generation %}`` markers when it has them; otherwise from rendering the conversation prefix up to
  each assistant turn and diffing, which needs no cooperation from the template. Offsets map spans to tokens.
* Templates that reject the system role (Gemma-style) get the system text merged into the first user turn.
* A truncated example that no longer contains any trained token is reported as invalid, never trained on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from infinitune.provenance import stable_hash

IGNORE = -100
PLAIN_FORMAT_VERSION = 2
DEFAULT_PROMPT_TEMPLATE = "{{ input }}\nLabel:"
DEFAULT_RESPONSE_TEMPLATE = " {{ label }}"


class TemplateError(RuntimeError):
    pass


class TemplateMismatch(TemplateError):
    """The adapter was trained with a different template than the one serving would apply."""


@dataclass
class Encoded:
    input_ids: List[int]
    labels: List[int]
    attention_mask: List[int]
    prompt_len: int = 0
    truncated: bool = False
    valid: bool = True
    reason: str = ""
    text: str = ""

    @property
    def n_trained(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE)

    def to_dict(self) -> Dict[str, Any]:
        return {"input_ids": self.input_ids, "labels": self.labels, "attention_mask": self.attention_mask}


def _render_jinja(template: str, **values: Any) -> str:
    from jinja2.sandbox import SandboxedEnvironment
    env = SandboxedEnvironment(keep_trailing_newline=True)
    return env.from_string(template).render(**values)


class TemplateEngine:
    def __init__(self, tokenizer, *, max_seq_length: int, label_masking: bool = True,
                 truncation_side: str = "left_prompt", chat_template: Optional[str] = None,
                 system_prompt: Optional[str] = None, append_eos: bool = True):
        if truncation_side not in ("left_prompt", "right"):
            raise ValueError("truncation_side must be 'left_prompt' or 'right'")
        if max_seq_length < 2:
            raise ValueError("max_seq_length must be at least 2")
        self.tok = tokenizer
        self.max_seq_length = int(max_seq_length)
        self.label_masking = label_masking
        self.truncation_side = truncation_side
        self.chat_template = chat_template if chat_template is not None else getattr(tokenizer, "chat_template", None)
        self.system_prompt = system_prompt
        self.append_eos = append_eos
        self._supports_system: Optional[bool] = None
        self._merge_system: Optional[bool] = None
        self._has_generation_marker = bool(self.chat_template and "{% generation" in self.chat_template.replace("{%-", "{%"))

    # ------------------------------------------------------------------ identity

    @property
    def is_chat(self) -> bool:
        return bool(self.chat_template)

    @property
    def merge_system(self) -> bool:
        """True when system text must be folded into the first user turn: the template rejects a system role, or it places system text
        differently as the conversation grows (Mistral v0.3 puts it in the LAST user turn), which would make training and serving disagree."""
        if self._merge_system is None:
            if not self.is_chat:
                self._merge_system = False
            elif not self.supports_system:
                self._merge_system = True
            else:
                probe = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "U1"}, {"role": "assistant", "content": "A1"},
                         {"role": "user", "content": "U2"}, {"role": "assistant", "content": "A2"}]
                try:
                    self._chat_text_and_spans(probe)
                    self._merge_system = False
                except Exception:                                    # noqa: BLE001
                    self._merge_system = True
        return self._merge_system

    @property
    def supports_system(self) -> bool:
        if not self.is_chat:
            return True
        if self._supports_system is None:
            try:
                self._apply([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}], False, merge=False)
                self._supports_system = True
            except Exception:
                self._supports_system = False
        return self._supports_system

    @property
    def template_hash(self) -> str:
        return stable_hash({
            "chat_template": self.chat_template or None, "plain_version": None if self.is_chat else PLAIN_FORMAT_VERSION,
            "bos": getattr(self.tok, "bos_token", None), "eos": getattr(self.tok, "eos_token", None),
            "label_masking": self.label_masking, "truncation_side": self.truncation_side,
            "system_prompt": self.system_prompt, "append_eos": self.append_eos,
        })

    def check_template_compat(self, adapter_template_hash: Optional[str]) -> None:
        """Serving guard: refuse an adapter trained under a different template (or with none recorded)."""
        if not adapter_template_hash:
            raise TemplateMismatch("adapter manifest has no template_hash; cannot verify it matches this server")
        if adapter_template_hash != self.template_hash:
            raise TemplateMismatch(
                f"adapter was trained with template {adapter_template_hash[:12]} but this server would apply "
                f"{self.template_hash[:12]}; serve it with the training tokenizer/template or retrain")

    # ------------------------------------------------------------------ rendering

    def _prepare(self, messages: Sequence[Dict[str, str]], merge: bool = True) -> List[Dict[str, str]]:
        msgs = [dict(m) for m in messages]
        if self.system_prompt and not any(m["role"] == "system" for m in msgs):
            msgs.insert(0, {"role": "system", "content": self.system_prompt})
        if merge and self.merge_system:
            sys_text = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
            msgs = [m for m in msgs if m["role"] != "system"]
            if sys_text:
                for m in msgs:
                    if m["role"] == "user":
                        m["content"] = sys_text + "\n\n" + m["content"]
                        break
                else:
                    msgs.insert(0, {"role": "user", "content": sys_text})
        return msgs

    def _apply(self, messages, add_generation_prompt: bool, merge: bool = True) -> str:
        msgs = self._prepare(messages, merge=merge)
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
                                            chat_template=self.chat_template)

    def render_chat(self, messages: Sequence[Dict[str, str]], add_generation_prompt: bool = False) -> str:
        if not self.is_chat:
            return self._plain_chat(self._prepare(messages), add_generation_prompt)[0]
        return self._apply(messages, add_generation_prompt)

    @staticmethod
    def _plain_chat(msgs: Sequence[Dict[str, str]], add_generation_prompt: bool) -> Tuple[str, List[Tuple[int, int]]]:
        """No chat template: ``System:/User:/Assistant:`` lines. Returns text and assistant char spans."""
        names = {"system": "System", "user": "User", "assistant": "Assistant"}
        out, spans, pos = [], [], 0
        for m in msgs:
            head = f"{names.get(m['role'], m['role'].title())}: "
            body = m["content"]
            out.append(head)
            pos += len(head)
            if m["role"] == "assistant":
                spans.append((pos, pos + len(body)))
            out.append(body + "\n")
            pos += len(body) + 1
        if add_generation_prompt:
            out.append("Assistant: ")
        return "".join(out), spans

    def generation_prompt_ids(self, prompt_or_messages: Any) -> List[int]:
        """Token ids to feed the model at serve/eval time. Same renderer as training."""
        if isinstance(prompt_or_messages, str):
            return self._cap_prompt(self.tok.encode(prompt_or_messages, add_special_tokens=True))
        text = self.render_chat(prompt_or_messages, add_generation_prompt=True)
        return self._cap_prompt(self.tok.encode(text, add_special_tokens=not self.is_chat))

    def _cap_prompt(self, ids: List[int], reserve: int = 0) -> List[int]:
        room = max(1, self.max_seq_length - reserve)
        return ids if len(ids) <= room else self._keep_tail(ids, room)

    def _keep_tail(self, ids: List[int], n: int) -> List[int]:
        bos = getattr(self.tok, "bos_token_id", None)
        if bos is not None and ids and ids[0] == bos and n > 1:
            return [bos] + ids[-(n - 1):]
        return ids[-n:]

    # ------------------------------------------------------------------ encoders

    def encode_prompt_completion(self, prompt: str, completion: str) -> Encoded:
        """Mirrors ``trainer.tokenize_with_label_masking`` (asserted equal by a parity test)."""
        eos_id = self.tok.eos_token_id if self.append_eos else None
        bos_id = getattr(self.tok, "bos_token_id", None)
        prompt_ids = self.tok.encode(prompt, add_special_tokens=True)
        response_ids = self.tok.encode(completion, add_special_tokens=False)
        n = self.max_seq_length
        truncated = False
        if self.truncation_side == "right":
            full = prompt_ids + response_ids + ([eos_id] if eos_id is not None else [])
            truncated = len(full) > n
            full = full[:n]
            p_len = min(len(prompt_ids), len(full))
            input_ids = full
            labels = [IGNORE] * p_len + input_ids[p_len:] if self.label_masking else list(input_ids)
            prompt_len = p_len
        else:
            eff = len(response_ids) + (1 if eos_id is not None else 0)
            if eff > n:
                truncated = True
                prompt_ids = []
                response_ids = response_ids[:n - 1] + [eos_id] if eos_id is not None else response_ids[:n]
            else:
                max_prompt = n - eff
                if len(prompt_ids) > max_prompt:
                    truncated = True
                    if bos_id is not None and prompt_ids and prompt_ids[0] == bos_id and max_prompt > 0:
                        prompt_ids = [bos_id] + prompt_ids[-(max_prompt - 1):] if max_prompt > 1 else [bos_id]
                    else:
                        prompt_ids = prompt_ids[-max_prompt:] if max_prompt > 0 else []
                if eos_id is not None:
                    response_ids = response_ids + [eos_id]
            input_ids = prompt_ids + response_ids
            labels = [IGNORE] * len(prompt_ids) + response_ids if self.label_masking else list(input_ids)
            prompt_len = len(prompt_ids)
        enc = Encoded(input_ids, labels, [1] * len(input_ids), prompt_len, truncated, text=prompt + completion)
        if enc.n_trained == 0:
            enc.valid, enc.reason = False, "no_trained_tokens"
        return enc

    def encode_text(self, text: str) -> Encoded:
        """Plain language modeling: every token is trained; right truncation. Use ``chunk_text`` for long documents."""
        ids = self.tok.encode(text, add_special_tokens=True)
        if self.append_eos and self.tok.eos_token_id is not None:
            ids = ids + [self.tok.eos_token_id]
        truncated = len(ids) > self.max_seq_length
        ids = ids[:self.max_seq_length]
        enc = Encoded(ids, list(ids), [1] * len(ids), 0, truncated, text=text)
        if len(ids) < 2:
            enc.valid, enc.reason = False, "too_few_tokens"
        return enc

    def chunk_text(self, text: str, overlap: int = 32) -> List[Encoded]:
        """Long documents become overlapping windows; the overlap is context only (masked) after the first window."""
        ids = self.tok.encode(text, add_special_tokens=True)
        if self.append_eos and self.tok.eos_token_id is not None:
            ids = ids + [self.tok.eos_token_id]
        n = self.max_seq_length
        if len(ids) <= n:
            return [Encoded(ids, list(ids), [1] * len(ids), text=text)] if len(ids) >= 2 else []
        overlap = max(0, min(overlap, n // 2))
        stride = n - overlap
        out, start = [], 0
        while start < len(ids):
            window = ids[start:start + n]
            labels = list(window)
            if start > 0:
                labels[:overlap] = [IGNORE] * min(overlap, len(labels))
            if sum(1 for x in labels if x != IGNORE) >= 1 and len(window) >= 2:
                out.append(Encoded(window, labels, [1] * len(window), overlap if start else 0, True, text=text))
            if start + n >= len(ids):
                break
            start += stride
        return out

    def encode_messages(self, messages: Sequence[Dict[str, str]]) -> Encoded:
        msgs = self._prepare(messages)
        if not any(m["role"] == "assistant" for m in msgs):
            return Encoded([], [], [], valid=False, reason="no_assistant_turn")
        if self.is_chat:
            text, spans = self._chat_text_and_spans(msgs)
        else:
            # the assistant turn ends with EOS so the model learns to stop
            text, spans = (self._plain_chat_with_eos(msgs) if self.append_eos and self.tok.eos_token is not None
                           else self._plain_chat(msgs, False))
        ids, trained = self._tokenize_with_spans(text, spans, special=not self.is_chat)
        labels = [t if (m or not self.label_masking) else IGNORE for t, m in zip(ids, trained)]
        truncated = len(ids) > self.max_seq_length
        if truncated:
            ids, labels = self._keep_tail(ids, self.max_seq_length), self._keep_tail(labels, self.max_seq_length)
        enc = Encoded(ids, labels, [1] * len(ids), 0, truncated, text=text)
        enc.prompt_len = next((i for i, x in enumerate(labels) if x != IGNORE), len(labels))
        if enc.n_trained == 0:
            enc.valid, enc.reason = False, "no_trained_tokens_in_window" if truncated else "no_trained_tokens"
        return enc

    def _plain_chat_with_eos(self, msgs) -> Tuple[str, List[Tuple[int, int]]]:
        eos = self.tok.eos_token
        names = {"system": "System", "user": "User", "assistant": "Assistant"}
        out, spans, pos = [], [], 0
        for m in msgs:
            head = f"{names.get(m['role'], m['role'].title())}: "
            out.append(head)
            pos += len(head)
            body = m["content"] + (eos if m["role"] == "assistant" else "")
            if m["role"] == "assistant":
                spans.append((pos, pos + len(body)))
            out.append(body + "\n")
            pos += len(body) + 1
        return "".join(out), spans

    def _chat_text_and_spans(self, msgs: List[Dict[str, str]]) -> Tuple[str, List[Tuple[int, int]]]:
        full = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, chat_template=self.chat_template)
        if self._has_generation_marker:
            try:
                out = self.tok.apply_chat_template(msgs, tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                                                   chat_template=self.chat_template, return_offsets_mapping=False)
                mask = out.get("assistant_masks")
                if mask and any(mask):
                    ids = out["input_ids"]
                    # convert token mask to char spans via decode of contiguous runs
                    spans, pos, run_start, offsets = [], 0, None, []
                    for tid in ids:
                        piece = self.tok.decode([tid])
                        offsets.append((pos, pos + len(piece)))
                        pos += len(piece)
                    for (a, b), m in zip(offsets, mask):
                        if m and run_start is None:
                            run_start = a
                        if not m and run_start is not None:
                            spans.append((run_start, a))
                            run_start = None
                    if run_start is not None:
                        spans.append((run_start, offsets[-1][1]))
                    if self.tok.decode(ids) == full:
                        return full, spans
            except Exception:
                pass                                   # fall through to the prefix-diff method
        spans: List[Tuple[int, int]] = []
        cursor = 0
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            gen = self.tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True, chat_template=self.chat_template) if i else ""
            if gen and not full.startswith(gen):
                raise TemplateError("chat template is not prefix-consistent; cannot locate assistant turns "
                                    "(add {% generation %} markers or use a different template)")
            start = max(len(gen), cursor)
            content = m["content"].strip()
            idx = full.find(content, start) if content else start
            if idx < 0 or full[start:idx].strip():
                raise TemplateError("could not find the assistant text where the template puts it; cannot locate assistant turns")
            end = idx + len(content)
            # extend through the end-of-turn marker the template writes after this message (compare with the same message rendered last)
            upto = self.tok.apply_chat_template(msgs[:i + 1], tokenize=False, add_generation_prompt=False, chat_template=self.chat_template)
            at = upto.rfind(content) if content else -1
            tail = upto[at + len(content):] if at >= 0 else ""
            k = 0
            while k < len(tail) and end + k < len(full) and tail[k] == full[end + k]:
                k += 1
            if k < len(tail):                       # the markers diverged mid-token (e.g. <|endoftext|> vs <|user|>): keep only whole tokens
                head = tail[:k]
                cut = max(head.rfind(">"), head.rfind(chr(10)), head.rfind(" "))
                k = cut + 1 if cut >= 0 else 0
            end = len((full[:end + k]).rstrip())
            if end > start:
                spans.append((start, end))
            cursor = end
        return full, spans

    def _tokenize_with_spans(self, text: str, spans: List[Tuple[int, int]], special: bool) -> Tuple[List[int], List[bool]]:
        if getattr(self.tok, "is_fast", False):
            enc = self.tok(text, add_special_tokens=special, return_offsets_mapping=True)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            # zero-width offsets belong to tokens the tokenizer added itself (BOS from the post-processor): never trained
            trained = [b > a and any(a < e and b > s for s, e in spans) for (a, b) in offs]
            return ids, trained
        # slow tokenizer fallback: encode segment by segment
        ids, trained, cursor = [], [], 0
        for s, e in sorted(spans):
            if s > cursor:
                seg = self.tok.encode(text[cursor:s], add_special_tokens=False)
                ids += seg
                trained += [False] * len(seg)
            seg = self.tok.encode(text[s:e], add_special_tokens=False)
            ids += seg
            trained += [True] * len(seg)
            cursor = e
        if cursor < len(text):
            seg = self.tok.encode(text[cursor:], add_special_tokens=False)
            ids += seg
            trained += [False] * len(seg)
        return ids, trained

    def encode_classification(self, record: Dict[str, Any], prompt_template: str = DEFAULT_PROMPT_TEMPLATE,
                              response_template: str = DEFAULT_RESPONSE_TEMPLATE) -> Encoded:
        values = {"input": record["input"], "label": record["label"], "target": record["label"]}
        return self.encode_prompt_completion(_render_jinja(prompt_template, **values), _render_jinja(response_template, **values))

    def encode(self, record: Dict[str, Any], canonical: str, **opts: Any) -> Encoded:
        if canonical == "language_modeling":
            return self.encode_text(record["text"])
        if canonical == "prompt_completion":
            return self.encode_prompt_completion(record["prompt"], record["completion"])
        if canonical == "conversational":
            return self.encode_messages(record["messages"])
        if canonical == "classification":
            return self.encode_classification(record, **opts)
        raise TemplateError(f"encode() does not handle {canonical!r}; preference types use the objective's own collator")

    # ------------------------------------------------------------------ preview

    def preview(self, enc: Encoded) -> List[Dict[str, Any]]:
        """Token-by-token view: ``trained`` is exactly what the loss will see."""
        return [{"token": self.tok.convert_ids_to_tokens(i), "id": i, "trained": lab != IGNORE}
                for i, lab in zip(enc.input_ids, enc.labels)]


def pad_batch(encoded: Sequence[Encoded], pad_id: int, *, side: str = "right", multiple_of: int = 1) -> Dict[str, Any]:
    """Collate ``Encoded`` into tensors. ``pad_id`` is passed in so the tokenizer's own pad token is never overwritten."""
    import torch
    n = max(len(e.input_ids) for e in encoded)
    if multiple_of > 1:
        n = ((n + multiple_of - 1) // multiple_of) * multiple_of
    ids, att, lab = [], [], []
    for e in encoded:
        pad = n - len(e.input_ids)
        if side == "left":
            ids.append([pad_id] * pad + e.input_ids); att.append([0] * pad + e.attention_mask); lab.append([IGNORE] * pad + e.labels)
        else:
            ids.append(e.input_ids + [pad_id] * pad); att.append(e.attention_mask + [0] * pad); lab.append(e.labels + [IGNORE] * pad)
    return {"input_ids": torch.tensor(ids), "attention_mask": torch.tensor(att), "labels": torch.tensor(lab)}
