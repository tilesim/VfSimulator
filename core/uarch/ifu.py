from collections import deque

class IFU:
    """Consume a prepared Canonical stream; no parsing, naming inference, or expansion."""

    def __init__(self, instructions):
        self.stream = deque(instructions)
        self._provider = None
        self._peeked = None

    def set_provider(self, provider):
        if self.stream:
            raise ValueError('instruction provider requires an empty prepared stream')
        self._provider = iter(provider)

    def clear_provider(self):
        self._provider = None
        self._peeked = None

    def done(self):
        if self._provider is not None:
            if self._peeked is None:
                self._peeked = next(self._provider, None)
            return self._peeked is None
        return not self.stream

    def next_inst(self):
        if self._provider is not None:
            if self.done():
                return None
            instruction, self._peeked = self._peeked, None
            return instruction
        return self.stream.popleft() if self.stream else None

    def take(self, count: int):
        result = []
        while len(result) < count and not self.done():
            result.append(self.next_inst())
        return result
