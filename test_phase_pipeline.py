"""Offline checks with temporary fixtures, no pretrained weights or real test images."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import clip_handler as clips
import config as cfg
import motion_pipeline as motion
import train_phase as train


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        config = patch.multiple(
            cfg, MANIFEST_DIR=root / "manifests", CHECKPOINT_DIR=root / "checkpoints",
            MOTION_DIR=root / "motion", NUM_TRAIN_CLIPS=3, NUM_TEST_CLIPS=3,
            TRACKER_HEIGHT=32, TRACKER_WIDTH=64, TOKEN_STRIDE=1, CLIP_LENGTH=3,
            TRAIN_CASE="CASE004", TEST_CASE="CASE047", PHASE_IDS=(0, 1, 2),
            FRAME_ID_RATES={}, EPOCHS=1, BATCH_SIZE=2, ALLOW_INFERRED_LABELS=True)
        config.start()
        self.addCleanup(config.stop)
        # Three runs of four equal annotations. Sparse JPEGs between annotations.
        self.labels = {i * 10: i // 4 for i in range(12)}
        self.frames = {i: root / f"{i}.jpg" for i in range(0, 111, 2)}
        for name, value in (("resolve_case", self.frames), ("load_phase_annotations", self.labels)):
            mock = patch.object(clips, name, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_split_and_transitions(self):
        candidates = clips.build_phase_clips("train", self.frames)
        self.assertIn(6, set(candidates.end_frame))
        self.assertNotIn(34, set(candidates.end_frame))  # ambiguous endpoint
        self.assertNotIn(40, set(candidates.end_frame))  # history crosses boundary
        test = clips.build_phase_clips("test", self.frames)
        self.assertEqual(set(test.label_source), {"exact"})
        self.assertEqual(set(test.video_id), {"CASE047"})
        with self.assertRaises(ValueError):
            clips.sample_phase_clips(test, len(test) + 1)
        with patch.object(cfg, "TEST_CASE", cfg.TRAIN_CASE), self.assertRaises(ValueError):
            cfg.case_for("train")

    def test_sampling_and_manifest(self):
        candidates = clips.build_phase_clips("train", self.frames)
        rare = candidates[(candidates.phase_id != 0) | (candidates.end_frame == 10)]
        sample = clips.sample_phase_clips(rare, 10)
        self.assertEqual(sorted(sample.phase_id.value_counts()), [1, 4, 5])
        self.assertEqual(sample.end_frame.nunique(), 10)
        table = clips.save_manifest()
        self.assertTrue(clips.read_manifest().equals(table))
        table.loc[0, "frame_ids"] = json.dumps([0, 1, 2])
        with self.assertRaises(ValueError):
            clips.validate_manifest(table, "train")
        with self.assertRaises(FileNotFoundError):
            train.prepare_data("train", {0: 0, 1: 1, 2: 2})

    def export(self, split):
        table = clips.save_manifest(split)
        for row in table.itertuples(index=False):
            xyz = np.zeros((32, 64, 3), np.float32)
            end = xyz + np.array([3, 4, 100], np.float32)
            end[0, 1] = 0
            valid = np.ones((32, 64), bool)
            valid[0, 2] = False
            path = motion.export_planar_motion(row, dict(start_xyz=xyz, end_xyz=end, valid=valid))
        return row, path

    def test_planar_values_and_corruption(self):
        row, path = self.export("train")
        x, valid = motion.check_export(row, path)
        self.assertEqual(x.shape, (2048, 5))
        np.testing.assert_allclose(x[0], [3, 4, .6, .8, 12.5], atol=1e-6)
        self.assertTrue(valid[1] and not valid[2])
        self.assertFalse(x[1:3].any())
        with self.assertRaises(ValueError):
            motion.check_export(row._replace(id_rate=30), path)
        path.write_bytes(b"incomplete")
        with self.assertRaises((ValueError, OSError)):
            motion.check_export(row, path)

    @patch("torch.cuda.is_available", return_value=False)
    def test_train_resume_and_evaluate(self, _):
        self.export("train")
        mapping = {p: i for i, p in enumerate(cfg.PHASE_IDS)}
        data = train.prepare_data("train", mapping)
        train.train_model(*train.create_training(data, mapping), mapping)
        with patch.object(cfg, "EPOCHS", 2):
            history = train.train_model(*train.create_training(data, mapping), mapping)
        self.assertEqual(list(history.epoch), [1, 2])
        self.export("test")
        scores, matrix = train.evaluate()
        self.assertEqual(matrix.values.sum(), 3)
        self.assertTrue(np.isfinite(list(scores.values())).all())


if __name__ == "__main__":
    unittest.main()
