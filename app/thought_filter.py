import re


class ThoughtFilter:
    """Filters out <think>...</think> blocks from streamed token chunks."""

    def __init__(self) -> None:
        self.in_think = False
        self.buffer = ""

    def filter_chunk(self, text: str) -> str:
        """Filters reasoning tokens incrementally, yielding only user-facing text."""
        if not text:
            return ""
        self.buffer += text
        output = ""

        while self.buffer:
            if not self.in_think:
                start_idx = self.buffer.find("<think>")
                if start_idx != -1:
                    output += self.buffer[:start_idx]
                    self.buffer = self.buffer[start_idx + len("<think>"):]
                    self.in_think = True
                else:
                    partial_match = False
                    for i in range(1, len("<think>")):
                        if self.buffer.endswith("<think>"[:i]):
                            output += self.buffer[:-i]
                            self.buffer = self.buffer[-i:]
                            partial_match = True
                            break
                    if not partial_match:
                        output += self.buffer
                        self.buffer = ""
            else:
                end_idx = self.buffer.find("</think>")
                if end_idx != -1:
                    self.buffer = self.buffer[end_idx + len("</think>"):].lstrip("\n")
                    self.in_think = False
                else:
                    partial_match = False
                    for i in range(1, len("</think>")):
                        if self.buffer.endswith("</think>"[:i]):
                            self.buffer = self.buffer[-i:]
                            partial_match = True
                            break
                    if not partial_match:
                        self.buffer = ""
                    break
        return output

    def flush(self) -> str:
        """Flushes any remaining non-think buffer content at the end of the stream."""
        if not self.in_think and self.buffer:
            res = self.buffer
            self.buffer = ""
            return res
        return ""


def strip_thoughts(text: str) -> str:
    """Strips <think>...</think> blocks from complete, non-streamed text responses."""
    if not text:
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
