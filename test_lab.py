"""Small regression checks for the measurement pipeline. No AWS account or GPU needed."""

import json
import tempfile
import unittest
from pathlib import Path

from assets import CAMERAS, ENGINE_REV, MODEL, MODEL_REV, SAMPLE_REV
from evaluate import audit, trace_ok
from media import write_json
from mock import generate
from vision import DriveReference, control_phase


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def measure(self, fault):
        generate(self.folder, 12, fault)
        return audit(self.folder, self.folder)

    def test_short_clean_run_cannot_pass_hour_coverage(self):
        report = self.measure("none")
        self.assertEqual((report["verdict"], report["frames"]), ("WITHIN_LIMITS", 360))
        self.assertFalse(report["one_hour_coverage"])
        self.assertEqual(report["pts_errors"], 0)

    def test_jump_is_localized_to_the_affected_view(self):
        report = self.measure("jump")
        self.assertEqual(report["verdict"], "REVIEW")
        self.assertIn(dict(kind="position_or_missing", view=1, start=6.0, end=10.0), report["events"])

    def test_freeze_does_not_fragment_at_fractional_timestamps(self):
        report = self.measure("freeze")
        frozen = [e for e in report["events"] if e["kind"] == "freeze"]
        self.assertEqual(len(frozen), 2)
        self.assertTrue(all(e["end"] - e["start"] >= 3.8 for e in frozen))

    def test_missing_chunk_invalidates_an_otherwise_playable_movie(self):
        generate(self.folder, 4, "none")
        path = self.folder / "chunks.jsonl"
        rows = path.read_text().splitlines()
        path.write_text("\n".join(rows[:1]+rows[2:])+"\n")
        self.assertEqual(audit(self.folder, self.folder)["verdict"], "INVALID")

    def test_control_and_expected_detection_use_the_same_boundary_frame(self):
        from unittest.mock import Mock
        ref = DriveReference.__new__(DriveReference)
        ref.offset = 1
        ref.detector = Mock()
        ref.boxes = [{i: i for i in range(300)}]
        for ending, want in (("loop", [299, 0, 1, 31]), ("hold", [299, 299, 299, 299])):
            ref.wsm_end = ending
            for index, phase in zip([298, 299, 300, 330], want, strict=True):
                self.assertEqual(control_phase(index + 1, ending), phase)
                self.assertEqual(ref.observe(index, 0, None)[0], phase)

    def test_tracking_keeps_the_old_candidate_when_the_expected_position_changes(self):
        from inspect_wsm import ANCHOR, observe
        old, new = [10, 10, 30, 30], [65, 10, 80, 30]
        _, tracked = observe([old], old, None, ANCHOR)
        loop, _ = observe([old, new], new, tracked, ANCHOR + 3)
        self.assertEqual((loop["track_box"], loop["best_box"], loop["two_boxes"]), (old, new, True))
        held, _ = observe([old, new], old, tracked, ANCHOR + 3)
        self.assertEqual((held["track_best_iou"], held["two_boxes"]), (1.0, False))

    def test_short_movie_with_hour_label_is_invalid(self):
        generate(self.folder, 4, "none")
        path = self.folder / "run.json"
        data = json.loads(path.read_text())
        data.update(seconds=3600, target_frames=108000)
        write_json(path, data)
        self.assertEqual(audit(self.folder, self.folder)["verdict"], "INVALID")

    def test_reset_of_real_model_latent_cursor_is_rejected(self):
        rows = [dict(session="test", chunk=i, first=i * 12, count=12, latent_from=i*3+1,
                     latent_to=i*3+4, raw_frames=12+int(i==0), control_until=i*3+4,
                     passes=4, clean_pass=i<9, memory_tokens=200) for i in range(10)]
        meta = dict(mode="cosmos", seconds=4, frames_written=120, target_frames=120, chunks=10, session="test",
                    model=MODEL, model_revision=MODEL_REV, engine_revision=ENGINE_REV, sample_revision=SAMPLE_REV,
                    cameras=list(CAMERAS), view_size=[832, 480], period_frames=300, control_offset=1,
                    initial_frames_discarded=1, seed=0)
        path = self.folder / "chunks.jsonl"
        path.write_text("\n".join(map(json.dumps, rows)))
        self.assertTrue(trace_ok(self.folder, meta))
        rows[5]["latent_from"] = 1
        path.write_text("\n".join(map(json.dumps, rows)))
        self.assertFalse(trace_ok(self.folder, meta))


if __name__ == "__main__":
    unittest.main()
