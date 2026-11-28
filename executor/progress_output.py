"""Read native terminal progress without changing the evaluated program."""

import re


ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
CURSOR_UP = re.compile(r"\x1b\[(\d*)A")
PREFIXES = ("Stepping through eval batches", "Running rollout")


class ProgressLine(str):
    def __new__(cls, text, position, *, closed=False, cleared=False):
        line = super().__new__(cls, text)
        line.position = position
        line.closed = closed
        line.cleared = cleared
        return line


class NativeProgressOutput:
    """Identify tqdm rows and their final, newline-terminated snapshots.

    A normal redraw moves down to its row, writes a carriage return and the
    bar, then moves back up. A retained bar closes at row zero and adds one
    newline. Look ahead to the next row's cursor-up count to distinguish that
    newline from the next redraw's leading newlines. This avoids counting
    both the last redraw and the final snapshot as completed work.

    Only recognized bars and clear-row commands become events. Interleaved
    unrelated text makes completion ambiguous, so it is never guessed.
    """

    def __init__(self):
        self.started = False
        self.carry = ""
        self.body = ""
        self.gap = None
        self.pending = None

    def _append(self, text):
        if not self.started:
            return
        if self.gap is None:
            body, separator, text = text.partition("\n")
            self.body = (self.body + body)[-65536:]
            if not separator:
                return
            self.gap = 1
        if self.gap >= 0:
            self.gap = self.gap + len(text) if not text.strip("\n") else -1

    def _frame(self):
        if not self.started:
            return []
        text = ANSI.sub("", self.body).strip()
        position = sum(int(m[1] or 1) for m in CURSOR_UP.finditer(self.body))
        line = None
        if text.startswith(PREFIXES) or not text:
            line = ProgressLine(text, position, cleared=not text)
        events = []
        if self.pending is not None:
            previous, gap = self.pending
            previous.closed = (line is not None and previous.position == 0
                               and gap == line.position + 1)
            events.append(previous)
        self.pending = (line, self.gap or 0) if line is not None else None
        self.body, self.gap = "", None
        return events

    def feed(self, text):
        # Preserve bare carriage returns, including when input chunks split CRLF.
        text = self.carry + text
        self.carry = "\r" if text.endswith("\r") else ""
        if self.carry:
            text = text[:-1]
        parts = text.replace("\r\n", "\n").split("\r")
        events = []
        for index, part in enumerate(parts):
            if index:
                events.extend(self._frame())
                self.started = True
            self._append(part)
        return events

    def finish(self):
        self.carry = ""
        events = self._frame()
        if self.pending is not None:
            line, gap = self.pending
            line.closed = line.position == 0 and gap > 0
            events.append(line)
            self.pending = None
        return events
