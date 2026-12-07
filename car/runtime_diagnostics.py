"""Bounded background diagnostics; controller clocks use Windows QPC."""
from collections import deque
import faulthandler
import json
import os
from pathlib import Path
import queue
import threading
import time


def control_now():
    # This Windows Python uses coarse GetTickCount64 for monotonic().
    return time.perf_counter()


class _Sink:
    def __init__(self, write, capacity):
        self.queue = queue.Queue(maxsize=capacity)
        self.write = write
        self.stopped = threading.Event()
        self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True, name='fbcca-log')
        self.thread.start()

    def submit(self, line):
        if self.stopped.is_set():
            return
        try:
            self.queue.put_nowait(line)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        try:
            while not self.stopped.is_set() or not self.queue.empty():
                try:
                    line = self.queue.get(timeout=.05)
                except queue.Empty:
                    continue
                self.write(line)
        except Exception as error:
            self.error = str(error)
            self.stopped.set()

    def snapshot(self):
        return dict(dropped=self.dropped, error=self.error,
                    pending=self.queue.qsize(), alive=self.thread.is_alive())


class DecisionReporter:
    """Console and disk have independent queues so either can stall alone."""
    def __init__(self, console_stream=None, event_path=None, capacity=128):
        self.recent = deque(maxlen=128)
        self.sinks = {}
        if console_stream is not None:
            try:
                fd = console_stream.fileno()
            except (AttributeError, OSError, ValueError):
                fd = None

            def console(line):
                if fd is None:
                    console_stream.write(line)
                    console_stream.flush()
                else:
                    # Bypass Python's buffered stdout lock, including at exit.
                    data = line.encode('utf-8')
                    while data:
                        count = os.write(fd, data)
                        if count <= 0:
                            raise OSError('console write made no progress')
                        data = data[count:]
            self.sinks['console'] = _Sink(console, capacity)
        if event_path is not None:
            path = Path(event_path)
            path.parent.mkdir(parents=True, exist_ok=True)

            def file_event(line):
                with path.open('a', encoding='utf-8') as file:
                    file.write(line)
            self.sinks['file'] = _Sink(file_event, capacity)

    def submit(self, payload):
        line = json.dumps(payload, allow_nan=False) + '\n'
        self.recent.append(json.loads(line))
        for sink in self.sinks.values():
            sink.submit(line)

    def snapshot(self):
        return {**{key: sink.snapshot() for key, sink in self.sinks.items()},
                'recent_events': list(self.recent)}

    def close(self, timeout=.2):
        deadline = control_now() + timeout
        for sink in self.sinks.values():
            sink.stopped.set()
        for key in sorted(self.sinks, key=lambda key: key == 'console'):
            sink = self.sinks[key]
            sink.thread.join(max(0., deadline-control_now()))


class HangTrace:
    """C-level timer captures all Python stacks if the UI stops pulsing."""
    def __init__(self, path, backend=faulthandler):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open('a', encoding='utf-8')
        self.backend = backend
        self.last_arm = None

    def pulse(self, now):
        if self.last_arm is None or now-self.last_arm >= 1.:
            self.backend.cancel_dump_traceback_later()
            self.backend.dump_traceback_later(5., repeat=True, file=self.file)
            self.last_arm = now

    def close(self):
        self.backend.cancel_dump_traceback_later()
        self.file.close()
