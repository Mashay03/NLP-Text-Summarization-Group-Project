"""Sample a backend's allocated GPU memory during generation."""
import threading

INTERVAL_S = 0.25


class MemorySampler:
    def __init__(self, reader=None):
        self.reader = reader
        self.peak_bytes = None
        self.error = None
        self.stop = threading.Event()
        self.thread = None

    def sample(self):
        value = int(self.reader())
        self.peak_bytes = max(self.peak_bytes or 0, value)

    def poll(self):
        try:
            while not self.stop.wait(INTERVAL_S):
                self.sample()
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        if self.reader:
            self.sample()
            self.thread = threading.Thread(target=self.poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        if self.thread:
            self.stop.set()
            self.thread.join()
            if exc_type is None:
                if self.error:
                    raise RuntimeError("GPU memory sampling failed") from self.error
                self.sample()

    @property
    def peak_gb(self):
        return round(self.peak_bytes / 1e9, 3) if self.peak_bytes is not None else None
