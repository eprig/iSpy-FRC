import json
import logging
import os
import threading
import time
from datetime import datetime
from collections import deque
from pathlib import Path
from flask import jsonify, render_template
from iSpy.core import performance
from iSpy.web.Backend.WebModule import WebModule
from iSpy.web.modules.dashboard import read_temperature_c

try:
    import psutil
except ImportError:
    psutil = None

logger = logging.getLogger(__name__)

class MetricsModule(WebModule):
    plugin_name = "metrics"

    SERIES = {
        "loop_s": ("Loop time", "ms", 1000.0),
        "vision_s": ("Inference time", "ms", 1000.0),
        "camera_lag_s": ("Camera lag", "ms", 1000.0),
    }
    CODE_PARTS = {
        "vision": ("Vision", "#e35205"),
        "trackers": ("Trackers", "#111111"),
        "utilities": ("Utilities", "#8a8a8a"),
        "web": ("Web", "#ff9f6d"),
    }
    SYSTEM_SERIES = {
        "cpu_percent": ("CPU", "%"),
        "memory_percent": ("Memory", "%"),
        "temperature": ("Temperature", "°C"),
    }
    SYSTEM_SAMPLE_S = 1.0
    MAX_POINTS = 600  # ring buffer, keeps memory bounded on long runs
    MAX_SAVED_FILES = 20

    def __init__(self, context: dict):
        super().__init__(context)
        self._timeline = {k: deque(maxlen=self.MAX_POINTS) for k in self.SERIES}
        self._fps_timeline = deque(maxlen=self.MAX_POINTS)
        self._code_parts = dict(self.CODE_PARTS)
        self._code_timeline = {
            k: deque(maxlen=self.MAX_POINTS) for k in self._code_parts
        }
        self._system_timeline = {
            k: deque(maxlen=self.MAX_POINTS) for k in self.SYSTEM_SERIES
        }
        self._system_stop = threading.Event()
        self._system_thread = None
        self._start = time.perf_counter()
        self._last_sample = 0.0

    def set_code_parts(self, parts: dict):
        for key, (label, color) in (parts or {}).items():
            if key in self._code_parts:
                continue
            self._code_parts[key] = (label, color)
            self._code_timeline[key] = deque(maxlen=self.MAX_POINTS)

    def register_routes(self, flask_app):
        flask_app.add_url_rule(
            "/metrics", "metrics_page", lambda: render_template("metrics.html")
        )
        flask_app.add_url_rule("/api/metrics", "api_metrics", self._api_metrics)
        flask_app.add_url_rule(
            "/api/metrics/save", "api_metrics_save", self._save, methods=["POST"]
        )

    def update(self, frame_data: dict):
        profile = performance.get_profile()
        if not profile.metrics_enabled:
            return
        now = time.perf_counter()
        hz = profile.metrics_sample_hz
        if hz > 0 and (now - self._last_sample) < (1.0 / hz):
            return
        self._last_sample = now

        t = now - self._start
        for key in self.SERIES:
            val = frame_data.get(key)
            if val is not None:
                self._timeline[key].append((t, val))
        loop_s = frame_data.get("loop_s")
        if loop_s:
            self._fps_timeline.append((t, 1.0 / loop_s if loop_s > 0 else 0))
        code_times = frame_data.get("code_times") or {}
        for key in self._code_parts:
            val = code_times.get(key)
            if val is not None:
                self._code_timeline[key].append((t, val * 1000.0))

    def start(self):
        if psutil is None or self._system_thread is not None:
            return
        if not performance.get_profile().metrics_enabled:
            return
        self._system_stop.clear()
        self._system_thread = threading.Thread(
            target=self._system_loop, name="system-metrics", daemon=True
        )
        self._system_thread.start()

    def _system_loop(self):
        # Reading sensors can take tens of milliseconds, so it runs here and not
        # in update(), which is part of the vision loop.
        interval = max(
            self.SYSTEM_SAMPLE_S, performance.get_profile().system_metrics_cache_s
        )
        # cpu_percent() reports use since this thread's previous call.
        psutil.cpu_percent(interval=None)
        while not self._system_stop.wait(interval):
            try:
                self._sample_system()
            except Exception:
                logger.debug("Could not read system metrics", exc_info=True)

    def _sample_system(self):
        t = time.perf_counter() - self._start
        readings = {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "memory_percent": psutil.virtual_memory().percent,
            "temperature": read_temperature_c(),
        }
        for key, val in readings.items():
            if val is not None:
                self._system_timeline[key].append((t, val))

    def _system_data(self) -> dict:
        config = self.context.get("config") or {}
        fahrenheit = config.get("temperature_unit", "celsius") == "fahrenheit"
        out = {}
        for key, (label, unit) in self.SYSTEM_SERIES.items():
            pts = list(self._system_timeline[key])
            y = [p[1] for p in pts]
            if key == "temperature" and fahrenheit:
                unit = "°F"
                y = [round(v * 9 / 5 + 32, 1) for v in y]
            out[key] = {"label": label, "unit": unit, "x": [p[0] for p in pts], "y": y}
        return out

    def _api_metrics(self):
        out = {}
        for key, (label, unit, scale) in self.SERIES.items():
            pts = list(self._timeline[key])
            out[key] = {
                "label": label,
                "unit": unit,
                "x": [p[0] for p in pts],
                "y": [p[1] * scale for p in pts],
            }
        out["fps"] = {
            "label": "FPS",
            "unit": "fps",
            "x": [p[0] for p in self._fps_timeline],
            "y": [p[1] for p in self._fps_timeline],
        }
        out.update(self._system_data())
        out["code_parts"] = {
            "label": "Loop breakdown",
            "unit": "ms",
            "series": {
                key: {
                    "key": key,
                    "label": label,
                    "color": color,
                    "x": [p[0] for p in self._code_timeline[key]],
                    "y": [p[1] for p in self._code_timeline[key]],
                }
                for key, (label, color) in self._code_parts.items()
            },
        }
        return jsonify(out)

    def stop(self):
        self._system_stop.set()
        if self._system_thread is not None:
            self._system_thread.join(timeout=1)
            self._system_thread = None
        self._save_to_disk()

    def _save(self):
        saved = self._save_to_disk()
        return jsonify({"success": True, "saved": saved})

    def _has_data(self) -> bool:
        return bool(
            self._fps_timeline
            or any(self._timeline.values())
            or any(self._code_timeline.values())
        )

    def _save_to_disk(self) -> bool:
        if not self._has_data():
            return False
        os.makedirs("Outputs", exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filepath = os.path.join("Outputs", f"metrics_{timestamp}.json")
        data = self._build_data()
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
        self._prune_saved()
        return True

    def _prune_saved(self):
        try:
            saved = sorted(Path("Outputs").glob("metrics_*.json"))
        except OSError:
            return
        for stale in saved[: -self.MAX_SAVED_FILES]:
            try:
                stale.unlink()
            except OSError:
                pass

    def _build_data(self):
        data = {}
        for key, (label, unit, scale) in self.SERIES.items():
            pts = list(self._timeline[key])
            data[key] = {
                "label": label,
                "unit": unit,
                "x": [p[0] for p in pts],
                "y": [p[1] * scale for p in pts],
            }
        data["fps"] = {
            "label": "FPS",
            "unit": "fps",
            "x": [p[0] for p in self._fps_timeline],
            "y": [p[1] for p in self._fps_timeline],
        }
        data.update(self._system_data())
        return data
