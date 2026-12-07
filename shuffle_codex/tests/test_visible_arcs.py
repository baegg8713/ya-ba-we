import tempfile
import unittest
from pathlib import Path

import cv2

from game import generate
from shuffle_app import RealtimeSolver


class VisibleArcTest(unittest.TestCase):
    def test_generated_video_and_final_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            truth = generate(directory, seed=2026)
            self.assertEqual(truth["swaps"], 26)
            self.assertEqual(truth["individual_moves"], 52)
            self.assertLessEqual(truth["max_active"], 4)
            heights = [e["height"] for e in truth["events"]]
            self.assertTrue(min(heights) < 0 < max(heights))
            self.assertGreaterEqual(min(map(abs, heights)), 98)

            solver = RealtimeSolver()
            video = cv2.VideoCapture(str(Path(directory) / "game.mp4"))
            try:
                while True:
                    ok, frame = video.read()
                    if not ok:
                        break
                    solver.push(frame)
            finally:
                video.release()
            solver.finish()
            self.assertEqual(solver.frame_no + 1, 400)
            self.assertEqual(len(solver.results), 1)
            self.assertEqual(solver.results[0].answer, truth["answer"] + 1)
