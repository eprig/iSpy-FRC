import time
import unittest
from types import SimpleNamespace
from unittest import mock

from iSpy.core import performance
from iSpy.web.modules import metrics


class SystemMetricsTests(unittest.TestCase):
    def setUp(self):
        self.config = {"temperature_unit": "celsius"}
        self.module = metrics.MetricsModule({"config": self.config})
        self.module._save_to_disk = lambda: False
        self.addCleanup(self.module.stop)
        self.temp = 50.0
        self.memory = lambda: SimpleNamespace(percent=40.0)
        fake = SimpleNamespace(
            cpu_percent=lambda interval=None: 25.0,
            virtual_memory=lambda: self.memory(),
        )
        for patcher in (
            mock.patch.object(metrics, "psutil", fake),
            mock.patch.object(metrics, "read_temperature_c", lambda: self.temp),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def start(self, level):
        profile = performance.PROFILES[level]
        with mock.patch.object(performance, "get_profile", lambda: profile):
            self.module.start()

    def values(self, key):
        return self.module._system_data()[key]["y"]

    def wait_for_samples(self):
        deadline = time.monotonic() + 5
        while not self.values("memory_percent") and time.monotonic() < deadline:
            time.sleep(0.01)

    def test_readings_are_recorded(self):
        self.module._sample_system()
        self.assertEqual(self.values("cpu_percent"), [25.0])
        self.assertEqual(self.values("memory_percent"), [40.0])
        self.assertEqual(self.values("temperature"), [50.0])

    def test_vision_loop_update_does_not_read_sensors(self):
        self.module.update({"loop_s": 0.1})
        self.assertEqual(self.values("memory_percent"), [])

    def test_background_sampling_survives_an_error_and_stops(self):
        calls = []

        def flaky():
            calls.append(1)
            if len(calls) == 1:
                raise OSError("sensor busy")
            return SimpleNamespace(percent=40.0)

        self.memory = flaky
        self.module.SYSTEM_SAMPLE_S = 0.01
        self.start(level=4)
        thread = self.module._system_thread
        self.wait_for_samples()
        self.assertTrue(self.values("memory_percent"))
        self.module.stop()
        self.assertFalse(thread.is_alive())

    def test_not_started_when_metrics_are_off(self):
        self.start(level=0)
        self.assertIsNone(self.module._system_thread)

    def test_unit_change_converts_existing_history(self):
        self.module._sample_system()
        self.config["temperature_unit"] = "fahrenheit"
        series = self.module._system_data()["temperature"]
        self.assertEqual((series["unit"], series["y"]), ("°F", [122.0]))

    def test_missing_sensor_leaves_temperature_empty(self):
        self.temp = None
        self.module._sample_system()
        self.assertEqual(self.values("temperature"), [])
        self.assertEqual(self.values("memory_percent"), [40.0])

    def test_saved_file_includes_system_series(self):
        self.module._sample_system()
        self.assertEqual(self.module._build_data()["memory_percent"]["y"], [40.0])


if __name__ == "__main__":
    unittest.main()
