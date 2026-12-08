"""Stream real captures and generated games frame by frame through ShuffleTracker."""

import json
import tempfile
import unittest
from pathlib import Path

import realsim
import shuffle_live as S

ROOT = Path(__file__).resolve().parent.parent
REAL = {  # AGENTS.md: start slot 2, final slot 5 for both captures
    "rejection_1796647975679074952": (2, 5),
    "rejection_1796668674573310951": (2, 5),
}


def play(source, crop):
    tracker = S.ShuffleTracker(fps=20)
    for t, im in S.read_frames(str(source), 20):
        answer = tracker.push(S.crop_game(im, crop), t)
        if answer is not None:
            return tracker, answer
    return tracker, None


class RealCaptureTests(unittest.TestCase):
    def test_real_captures(self):
        for name, (start, final) in REAL.items():
            if not (ROOT / name / "frames.jsonl").exists():
                self.skipTest(f"{name} not present")
            with self.subTest(name):
                tracker, answer = play(ROOT / name, (430, 218, 418, 327))
                self.assertEqual(tracker.target + 1, start)
                self.assertEqual(answer, final)
                self.assertFalse(tracker.fallback)


class GeneratedGameTests(unittest.TestCase):
    def test_generated_games_match_truth(self):
        for seed, mode in ((3, "real"), (7, "real"), (11, "general")):
            with self.subTest(seed=seed, mode=mode), tempfile.TemporaryDirectory() as d:
                truth = realsim.generate(d, seed, mode)
                tracker, answer = play(d, (0, 0, 418, 327))
                self.assertEqual(tracker.target + 1, truth["start_slot"])
                self.assertEqual(answer, truth["answer"])


if __name__ == "__main__":
    unittest.main()
