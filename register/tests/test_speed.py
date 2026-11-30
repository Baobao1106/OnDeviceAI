import threading
import unittest

import numpy as np

import _paths  # noqa: F401
from register.engine.pairs import PairEngine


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


if __name__ == "__main__":
    unittest.main()
