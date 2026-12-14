import os
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from dataset.data_loader.testLoader import testLoader


class TestLoaderInferenceLabelTests(unittest.TestCase):
    def test_multiple_avis_prefers_video_starting_with_l(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            avi_files = [
                os.path.join(temp_dir, "R_video.avi"),
                os.path.join(temp_dir, "L_video.avi"),
            ]

            selected = testLoader._select_avi_video(temp_dir, avi_files)

            self.assertEqual(selected, os.path.join(temp_dir, "L_video.avi"))

    def test_multiple_avis_without_l_still_raise_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            avi_files = [
                os.path.join(temp_dir, "R_video.avi"),
                os.path.join(temp_dir, "C_video.avi"),
            ]

            with self.assertRaisesRegex(ValueError, "Multiple AVI videos"):
                testLoader._select_avi_video(temp_dir, avi_files)

    def test_inference_without_evaluation_skips_ground_truth_and_pseudo_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            subject_dir = os.path.join(temp_dir, "subject")
            os.makedirs(subject_dir)
            video_path = os.path.join(subject_dir, "video.avi")
            with open(video_path, "wb"):
                pass

            loader = testLoader.__new__(testLoader)
            loader.evaluation_enabled = False
            loader.dataset_name = "test"
            loader.cached_path = os.path.join(temp_dir, "cache")
            loader.inputs = []
            loader.labels = []
            loader.config_data = SimpleNamespace(FS=30)

            frames = np.zeros((30, 4, 4, 3), dtype=np.uint8)
            loader.read_video = lambda video_path: frames

            def fail_pseudo_labels(*args, **kwargs):
                raise AssertionError("Pseudo labels must not be generated")

            loader.generate_pos_psuedo_labels = fail_pseudo_labels
            loader.preprocess = lambda processed_frames, bvps, config: (
                np.array([processed_frames]),
                None,
            )

            saved = {}

            def save_multi_process(frame_clips, bvps_clips, filename):
                saved["bvps"] = bvps_clips
                return ["input.npy"], []

            loader.save_multi_process = save_multi_process
            data_dirs = [{"index": "subject", "path": subject_dir}]
            preprocess_config = SimpleNamespace(
                DATA_AUG=["None"],
                USE_PSUEDO_PPG_LABEL=True,
            )
            file_list = {}

            loader.preprocess_dataset_subprocess(
                data_dirs, preprocess_config, 0, file_list
            )

            self.assertIsNone(saved["bvps"])
            self.assertEqual(file_list, {0: ["input.npy"]})

    def test_inference_with_evaluation_requires_ground_truth(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            subject_dir = os.path.join(temp_dir, "subject")
            os.makedirs(subject_dir)
            video_path = os.path.join(subject_dir, "video.avi")
            with open(video_path, "wb"):
                pass

            loader = testLoader.__new__(testLoader)
            loader.evaluation_enabled = True
            loader.dataset_name = "test"
            loader.cached_path = os.path.join(temp_dir, "cache")
            loader.inputs = []
            loader.labels = []
            loader.config_data = SimpleNamespace(FS=30)
            loader.read_video = lambda video_path: np.zeros(
                (30, 4, 4, 3), dtype=np.uint8
            )
            data_dirs = [{"index": "subject", "path": subject_dir}]
            preprocess_config = SimpleNamespace(
                DATA_AUG=["None"],
                USE_PSUEDO_PPG_LABEL=False,
            )

            with self.assertRaisesRegex(FileNotFoundError, "ground_truth.txt"):
                loader.preprocess_dataset_subprocess(
                    data_dirs, preprocess_config, 0, {}
                )
