"""End-to-end checks for the standalone paired tracker (no capture hardware)."""

import unittest

import cv2
import numpy as np

from shuffle_live import ShuffleTracker, medal


def scene(positions, medal_slot=None):
    frame = np.full((317, 418, 3), 255, np.uint8)
    for i, (x, y) in enumerate(positions):
        scale = 1 + (y - 142) / 400
        r = round(13 * scale)
        color = (45 + i * 17, 24 + i * 7, 45)
        center = (round(x), round(y))
        cv2.circle(frame, center, r, color, -1)
        cv2.ellipse(frame, (center[0], center[1] + r), (r // 2, r), 0, 0, 360, color, -1)
    if medal_slot is not None:
        x, y = positions[medal_slot]
        cv2.circle(frame, (round(x), round(y - 31)), 8, (0, 185, 252), -1)
    return frame


class PairedTrackerTests(unittest.TestCase):
    def test_gold_brown_sprites_are_excluded_from_medal_mask(self):
        slots = np.column_stack((np.linspace(52, 364, 5), np.full(5, 142.0)))
        frame = scene(slots, medal_slot=3)
        body = (frame[:, :, 0] < 150) & (frame[:, :, 2] < 100)
        frame[body] = (59, 123, 129)
        center, _ = medal(frame)
        np.testing.assert_allclose(center, (slots[3, 0], 111), atol=1)

    def run_scene(self, phases, marker=0):
        slots = np.column_stack((np.linspace(52, 364, 5), np.full(5, 142.0)))
        tracker = ShuffleTracker()
        for _ in range(6):
            self.assertIsNone(tracker.push(scene(slots, marker)))
        for _ in range(25):
            self.assertIsNone(tracker.push(scene(slots)))
        for phase in phases:
            for u in np.linspace(0, 1, 29):
                poses = slots.copy()
                for src, dst, height in phase:
                    poses[src] = slots[src] + u * (slots[dst] - slots[src])
                    poses[src, 1] += height * 4 * u * (1 - u)
                self.assertIsNone(tracker.push(scene(poses)))
        output = []
        for _ in range(35):
            result = tracker.push(scene(slots))
            if result is not None:
                output.append(result)
        return tracker, output

    def test_simultaneous_pairs_and_immediate_redeparture(self):
        tracker, out = self.run_scene(
            [[(0, 1, 70), (1, 0, -70), (2, 4, -86), (4, 2, 86)], [(1, 3, -95), (3, 1, 95)]]
        )
        self.assertEqual(out, [4])
        self.assertFalse(tracker.fallback)
        self.assertCountEqual(
            [sorted(e["slots"]) for e in tracker.events], [[1, 2], [3, 5], [2, 4]]
        )

    def test_single_departure_does_not_swap_identities(self):
        tracker, out = self.run_scene([[(0, 0, -85)]])
        # Best estimate stays at the start slot; the unpaired vacancy is flagged.
        self.assertEqual(out, [1])
        self.assertTrue(tracker.fallback)
        self.assertEqual(tracker.events, [])

    def test_midflight_overlap(self):
        tracker, out = self.run_scene([[(0, 4, 82), (4, 0, 82)]])
        self.assertEqual(out, [5])
        self.assertFalse(tracker.fallback)
        self.assertEqual(len(tracker.events), 1)
