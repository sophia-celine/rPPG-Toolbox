import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from dataset.data_loader.ISeeYouLoader import ISeeYouLoader
from unsupervised_methods import unsupervised_predictor


class ISeeYouInferenceLabelTests(unittest.TestCase):
    def test_inference_without_evaluation_skips_ground_truth_and_pseudo_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            subject_dir = os.path.join(temp_dir, "subject")
            os.makedirs(subject_dir)
            video_path = os.path.join(subject_dir, "video.avi")
            with open(video_path, "wb"):
                pass

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.evaluation_enabled = False
            loader.dataset_name = "ISeeYou"
            loader.record_paths = {
                "subject": (video_path, os.path.join(subject_dir, "video_landmarks.h5"))
            }
            loader.cached_path = os.path.join(temp_dir, "cache")
            loader.inputs = []
            loader.labels = []
            loader.read_video = lambda *args: np.zeros((2, 4, 4, 4), dtype=np.float32)
            loader.generate_pos_psuedo_labels = lambda *args, **kwargs: self.fail(
                "Pseudo labels must not be generated when evaluation is disabled."
            )
            loader.preprocess = lambda frames, labels, _: (
                np.array([frames]),
                None,
            )

            file_list = {}
            loader.preprocess_dataset_subprocess(
                [{"index": "subject", "path": subject_dir}],
                SimpleNamespace(DATA_AUG=["None"]),
                0,
                file_list,
            )

            self.assertEqual(len(file_list[0]), 1)
            self.assertEqual(os.listdir(loader.cached_path), ["subject_input0.npy"])

    def test_dataset_item_does_not_load_label_when_evaluation_is_disabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "subject_input0.npy")
            np.save(input_path, np.zeros((2, 4, 4, 3), dtype=np.uint8))

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.evaluation_enabled = False
            loader.source_video_paths = {"subject": "/videos/subject/video.avi"}
            loader.inputs = [input_path]
            loader.labels = [os.path.join(temp_dir, "missing_label.npy")]
            loader.data_format = "NDHWC"

            item = loader[0]

            self.assertEqual(len(item), 4)
            self.assertEqual(item[1:3], ("subject", "0"))
            self.assertEqual(item[3], "/videos/subject/video.avi")

    def test_evaluation_requires_ground_truth(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            subject_dir = os.path.join(temp_dir, "subject")
            os.makedirs(subject_dir)
            with open(os.path.join(subject_dir, "video.avi"), "wb"):
                pass
            with open(os.path.join(subject_dir, "video_landmarks.h5"), "wb"):
                pass

            config_data = SimpleNamespace(
                BEGIN=0.0,
                END=1.0,
                PREPROCESS=SimpleNamespace(
                    DATA_AUG=["None"],
                    CROP_FACE=SimpleNamespace(
                        DO_CROP_FACE=True,
                        REGION=SimpleNamespace(
                            MODE="POLYGON", SOURCE="H5_LANDMARKS"
                        ),
                        DETECTION=SimpleNamespace(
                            DO_DYNAMIC_DETECTION=True,
                            DYNAMIC_DETECTION_FREQUENCY=1,
                            USE_MEDIAN_FACE_BOX=False,
                        ),
                    ),
                ),
            )

            with self.assertRaisesRegex(FileNotFoundError, "ground_truth.txt"):
                ISeeYouLoader(
                    "unsupervised",
                    temp_dir,
                    config_data,
                    evaluation_enabled=True,
                )

    def test_predictor_saves_signal_from_label_free_batch_when_evaluation_is_disabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source_video = os.path.join(temp_dir, "subject", "video.avi")
            os.makedirs(os.path.dirname(source_video))
            batch = (
                torch.zeros((1, 30, 4, 4, 3)),
                ("subject",),
                ("0",),
                (source_video,),
            )
            config = SimpleNamespace(
                UNSUPERVISED=SimpleNamespace(
                    DATA=SimpleNamespace(
                        DATA_FORMAT="NDHWC",
                        FS=30,
                        DATASET="ISeeYou",
                        METRICS=[],
                        PREPROCESS=SimpleNamespace(
                            CROP_FACE=SimpleNamespace(
                                REGION=SimpleNamespace(MODE="RECTANGLE")
                            )
                        ),
                    )
                ),
                INFERENCE=SimpleNamespace(EVAL=False),
                TOOLBOX_MODE="unsupervised_method",
            )
            signal = np.arange(30, dtype=np.float32)
            mocked_methods = {
                "POS_WANG": lambda *args: signal,
                "CHROME_DEHAAN": lambda *args: signal,
                "ICA_POH": lambda *args: signal,
                "GREEN": lambda *args: signal,
                "LGI": lambda *args: signal,
                "PBV": lambda *args: signal,
                "OMIT": lambda *args: signal,
            }

            with patch.multiple(unsupervised_predictor, **mocked_methods):
                unsupervised_predictor.unsupervised_predict(
                    config, {"unsupervised": [batch]}, "POS"
                )

            output_path = os.path.join(
                temp_dir, "subject", "bvp_results", "BVP_POS_subject.txt"
            )
            self.assertTrue(os.path.isfile(output_path))


if __name__ == "__main__":
    unittest.main()
