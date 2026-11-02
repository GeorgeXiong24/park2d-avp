"""Structured task progress and cooperative cancellation without GUI dependencies."""

import time


class TaskCancelled(RuntimeError):
    pass


def check_cancel(cancel=None):
    if cancel is not None and cancel():
        raise TaskCancelled('Stopped; committed sample batches and complete epoch checkpoints are retained')


def publish(progress=None, **event):
    if progress is not None:
        progress(event)


class ProgressMeter:
    """Throttle batch updates while always reporting the first and last batch."""
    def __init__(self, progress, total, **context):
        self.progress, self.total, self.context = progress, max(1, total), context
        self.started = self.last = time.perf_counter()

    def update(self, done):
        now = time.perf_counter()
        if done not in (1, self.total) and now - self.last < .5:
            return
        elapsed = max(now - self.started, 1e-6)
        self.last = now
        publish(self.progress, kind='batch', done=done, total=self.total,
                elapsed_s=elapsed, rate=done / elapsed,
                remaining_s=max(0., elapsed * (self.total - done) / max(done, 1)), **self.context)
