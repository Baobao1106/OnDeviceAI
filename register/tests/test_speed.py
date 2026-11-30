import threading
import unittest
from unittest import mock

import numpy as np

import _paths  # noqa: F401
from register.engine.matchers import SuperPointLightGlue, SuperPointLightGlueRot
from register.engine.pairs import PairEngine, PipelineConfig


def engine_with(*matchers):
    engine = PairEngine.__new__(PairEngine)
    engine.sources = [(m, False) for m in matchers]
    return engine


def image():
    return np.full((648, 864, 3), 128, np.uint8)


class Fake:
    def __init__(self, tag, wait_for=None, signal=None, error=None):
        self.tag, self.wait_for, self.signal, self.error = tag, wait_for, signal, error

    def extract(self, gray):
        if self.signal is not None:
            self.signal.set()
        overlapped = self.wait_for.wait(2.0) if self.wait_for is not None else None
        if self.error is not None:
            raise self.error
        return {"tag": self.tag, "overlapped": overlapped, "shape": gray.shape}


class TestParallelExtraction(unittest.TestCase):
    def test_second_extractor_runs_while_first_is_still_working(self):
        started = threading.Event()
        engine = engine_with(Fake("sp", wait_for=started), Fake("sift", signal=started))
        for extract in (engine.extract, engine.extract_lowtex):
            started.clear()
            self.assertTrue(extract(image())[0]["overlapped"])

    def test_results_keep_source_order_and_end_with_dark_zone(self):
        engine = engine_with(Fake("sp"), Fake("sift"))
        for extract in (engine.extract, engine.extract_lowtex):
            feats = extract(image())
            self.assertEqual([f["tag"] for f in feats[:2]], ["sp", "sift"])
            self.assertIn("dark", feats[2])

    def test_single_source_still_works(self):
        feats = engine_with(Fake("sift")).extract(image())
        self.assertEqual(feats[0]["tag"], "sift")
        self.assertEqual(len(feats), 2)

    def test_error_in_background_extractor_is_raised(self):
        engine = engine_with(Fake("sp"), Fake("sift", error=ValueError("boom")))
        with self.assertRaises(ValueError):
            engine.extract(image())


class TestRotationEarlyStop(unittest.TestCase):
    def match(self, counts, early_stop):
        tried = []

        def fake(matcher, fa, fb):
            tried.append(fb)
            pts = np.zeros((counts[fb], 2), np.float32)
            return pts, pts, np.zeros(counts[fb], np.float32)

        matcher = SuperPointLightGlueRot.__new__(SuperPointLightGlueRot)
        matcher.early_stop = early_stop
        fb = [{"feat": k, "w": 864, "h": 648} for k in range(4)]
        with mock.patch.object(SuperPointLightGlue, "match", fake):
            best = matcher.match([{"feat": None}], fb)
        return tried, len(best[0])

    def test_stops_after_upright_rotation_when_it_matches_enough(self):
        self.assertEqual(self.match([80, 300, 0, 0], 80), ([0], 80))

    def test_tries_every_rotation_below_threshold_and_keeps_the_best(self):
        self.assertEqual(self.match([79, 5, 120, 7], 80), ([0, 1, 2, 3], 120))

    def test_only_the_upright_rotation_can_stop_the_search(self):
        self.assertEqual(self.match([10, 200, 250, 0], 80), ([0, 1, 2, 3], 250))

    def test_disabled_threshold_tries_every_rotation(self):
        self.assertEqual(self.match([500, 1, 2, 3], 0), ([0, 1, 2, 3], 500))

    def test_engine_defaults_enable_it(self):
        self.assertEqual(PipelineConfig().sp_rot_early_stop, 80)


class TestLightGlueStopsEarlier(unittest.TestCase):
    def test_confidences_reach_lightglue(self):
        with mock.patch("lightglue.SuperPoint"), mock.patch("lightglue.LightGlue") as lg:
            SuperPointLightGlueRot(early_stop=80, depth_confidence=0.9, width_confidence=0.95)
        self.assertEqual(lg.call_args.kwargs["depth_confidence"], 0.9)
        self.assertEqual(lg.call_args.kwargs["width_confidence"], 0.95)

    def test_engine_builds_superpoint_with_the_faster_settings(self):
        with mock.patch("register.engine.pairs.build") as build:
            PairEngine(PipelineConfig(device="cpu"))
        kwargs = build.call_args_list[0].kwargs
        self.assertEqual((kwargs["depth_confidence"], kwargs["width_confidence"], kwargs["early_stop"]),
                         (0.9, 0.95, 80))


if __name__ == "__main__":
    unittest.main()
