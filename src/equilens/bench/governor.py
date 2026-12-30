"""Adaptive request concurrency. Only throughput changes: model, seed, temperature and prompts are untouched,
so results stay identical whatever the limit does."""
import subprocess
import threading
import time


def mem_available_gb() -> float:
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 1048576
    except OSError:
        pass
    return 1e9  # unknown platform: do not throttle on memory


def gpu_temp_c() -> float:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        return float(out.split()[0])
    except Exception:
        return 0.0


class Governor:
    """Counting gate whose limit moves between lo and hi: up when memory and temperature have room,
    down when memory is low or the GPU runs hot, and a full pause when it is critical."""

    def __init__(self, lo=2, hi=32, start=16, min_free_gb=25, low_free_gb=15, warm_c=80, hot_c=85, every=20):
        self.lo, self.hi, self.limit = lo, hi, start
        self.min_free, self.low_free, self.warm, self.hot, self.every = min_free_gb, low_free_gb, warm_c, hot_c, every
        self.active, self.cv, self.paused = 0, threading.Condition(), False
        threading.Thread(target=self._loop, daemon=True).start()

    def __enter__(self):
        with self.cv:
            while self.paused or self.active >= self.limit:
                self.cv.wait(5)
            self.active += 1

    def __exit__(self, *a):
        with self.cv:
            self.active -= 1
            self.cv.notify()

    def _loop(self):
        while True:
            time.sleep(self.every)
            free, t = mem_available_gb(), gpu_temp_c()
            with self.cv:
                if free < self.low_free or t >= self.hot:
                    self.paused = t >= self.hot
                    self.limit = max(self.lo, self.limit // 2)
                elif t >= self.warm or free < self.min_free:
                    self.paused = False
                    self.limit = max(self.lo, self.limit - 2)
                else:
                    self.paused = False
                    self.limit = min(self.hi, self.limit + 2)
                print(f"governor: limit={self.limit} free={free:.0f}GB gpu={t:.0f}C paused={self.paused}", flush=True)
                self.cv.notify_all()
