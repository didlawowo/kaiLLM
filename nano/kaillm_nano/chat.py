"""Tekken v15 chat settings and token-delimited incremental output."""
from dataclasses import dataclass


def effort(body):
    kwargs = body.get("chat_template_kwargs") or {}
    if not isinstance(kwargs,dict):
        raise ValueError("chat_template_kwargs must be an object")
    value = body.get("reasoning_effort")
    if kwargs.get("enable_thinking") is False or value in (None,"none"):
        return None
    if value == "medium":
        return "high"
    if value not in ("low","high","max"):
        raise ValueError("reasoning_effort must be none, low, medium, high or max")
    return value


@dataclass(frozen=True)
class Markers:
    begin: int
    end: int

    @classmethod
    def from_tokenizer(cls, tokenizer):
        instruct = tokenizer.instruct_tokenizer
        begin = getattr(instruct,"BEGIN_THINK",None)
        end = getattr(instruct,"END_THINK",None)
        if begin is None or end is None:
            begin = instruct.tokenizer.get_special_token("[THINK]")
            end = instruct.tokenizer.get_special_token("[/THINK]")
        if begin is None or end is None or begin == end:
            raise ValueError("missing distinct Tekken think delimiters")
        return cls(int(begin),int(end))

    def encode(self, tokenizer, request_cls, body):
        mode = effort(body)
        # Tekken's builder substitutes the configured default for None and
        # rejects the string "none". Supply a closed empty assistant thought.
        request = request_cls.from_openai(messages=body["messages"],reasoning_effort=mode or "low")
        ids = list(tokenizer.encode_chat_completion(request).tokens)
        if mode is None and ids[-2:] != [self.begin,self.end]:
            if ids[-1:] != [self.begin]:
                ids.append(self.begin)
            ids.append(self.end)
        return ids


class Reply:
    """Decode a token run until the next boundary or a complete UTF-8 suffix."""
    def __init__(self,decode,markers=None,opened=False):
        self.decode = decode
        self.markers = markers
        self.thinking = opened
        self.pending = []
        self.reasoning_tokens = 0
        self.parts = {"content":[],"reasoning_content":[]}

    def push(self,token,reason):
        boundary = self.markers and token in (self.markers.begin,self.markers.end)
        key = "reasoning_content" if self.thinking else "content"
        if not boundary:
            self.pending.append(token)
            if self.thinking and reason!="stop":
                self.reasoning_tokens += 1
        text = self.decode(self.pending) if self.pending else ""
        if not boundary and not reason and text.endswith("\ufffd"):
            return {}
        self.pending.clear()
        if boundary:
            self.thinking = token==self.markers.begin
        if not text:
            return {}
        self.parts[key].append(text)
        return {key:text}

    def message(self):
        return {k:"".join(v) for k,v in self.parts.items()}
