import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from dataset.data_loader.ISeeYouLoader import (
    ISeeYouLoader,
    _InvalidVideoAnnotationsError,
    _NoUnblurredFacePixelsError,
)
from unsupervised_methods import unsupervised_predictor


class ISeeYouInferenceLabelTests(unittest.TestCase):
    def test_invalid_mask_skips_video_cleans_its_cache_and_continues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = os.path.join(temp_dir, "cache")
            os.makedirs(cache_dir)
            for filename in (
                "bad_input0.npy",
                "bad_label0.npy",
                "bad_metadata.npy",
                "other_input0.npy",
            ):
                with open(os.path.join(cache_dir, filename), "wb"):
                    pass

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.evaluation_enabled = False
            loader.cached_path = cache_dir
            loader.record_paths = {
                "bad": ("bad.avi", "bad.h5"),
                "good": ("good.avi", "good.h5"),
            }
            good_output = os.path.join(cache_dir, "good_input0.npy")

            def preprocess_video(data_dir, *args):
                if data_dir["index"] == "bad":
                    raise _NoUnblurredFacePixelsError(
                        "No unblurred face pixels remain in frame 10."
                    )
                with open(good_output, "wb"):
                    pass
                return [good_output]

            preprocess_config = SimpleNamespace(
                DATA_TYPE=["Raw"],
                LABEL_TYPE="Raw",
                DO_CHUNK=True,
                CHUNK_LENGTH=1,
                RESIZE=SimpleNamespace(W=1, H=1),
            )
            file_list = {}
            data_dirs = [
                {"index": "bad", "path": "bad"},
                {"index": "good", "path": "good"},
            ]

            with patch.object(
                loader, "_preprocess_video_stream", side_effect=preprocess_video
            ):
                loader.preprocess_dataset_subprocess(
                    data_dirs,
                    preprocess_config,
                    0,
                    file_list,
                )
                loader.preprocess_dataset_subprocess(
                    data_dirs,
                    preprocess_config,
                    1,
                    file_list,
                )

            self.assertEqual(file_list, {0: [], 1: [good_output]})
            self.assertEqual(
                set(os.listdir(cache_dir)),
                {"bad_metadata.npy", "other_input0.npy", "good_input0.npy"},
            )

    def test_fps_mismatch_skips_video_and_continues(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cache_dir = os.path.join(temp_dir, "cache")
            os.makedirs(cache_dir)
            good_output = os.path.join(cache_dir, "good_input0.npy")

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.evaluation_enabled = False
            loader.cached_path = cache_dir
            loader.record_paths = {
                "bad": ("bad.avi", "bad.h5"),
                "good": ("good.avi", "good.h5"),
            }

            def preprocess_video(data_dir, *args):
                if data_dir["index"] == "bad":
                    raise _InvalidVideoAnnotationsError(
                        "HDF5 FPS 25.0 does not match configured "
                        "FS=30."
                    )
                with open(good_output, "wb"):
                    pass
                return [good_output]

            preprocess_config = SimpleNamespace(
                DATA_TYPE=["Raw"],
                LABEL_TYPE="Raw",
                DO_CHUNK=True,
                CHUNK_LENGTH=1,
                RESIZE=SimpleNamespace(W=1, H=1),
            )
            file_list = {}
            data_dirs = [
                {"index": "bad", "path": "bad"},
                {"index": "good", "path": "good"},
            ]

            with patch.object(
                loader, "_preprocess_video_stream", side_effect=preprocess_video
            ):
                loader.preprocess_dataset_subprocess(
                    data_dirs, preprocess_config, 0, file_list
                )
                loader.preprocess_dataset_subprocess(
                    data_dirs, preprocess_config, 1, file_list
                )

            self.assertEqual(file_list, {0: [], 1: [good_output]})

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
            loader._read_annotations = lambda *args: {"frame_count": 2}
            loader._iter_video_frames = lambda *args, **kwargs: iter(
                np.zeros((2, 4, 4, 4), dtype=np.float32)
            )
            loader.read_video = lambda *args: self.fail(
                "Raw frames should be streamed directly to the cache."
            )
            loader.generate_pos_psuedo_labels = lambda *args, **kwargs: self.fail(
                "Pseudo labels must not be generated when evaluation is disabled."
            )
            preprocess_config = SimpleNamespace(
                DATA_AUG=["None"],
                DATA_TYPE=["Raw"],
                LABEL_TYPE="Raw",
                DO_CHUNK=False,
                CROP_FACE=SimpleNamespace(
                    REGION=SimpleNamespace(MODE="POLYGON")
                ),
                RESIZE=SimpleNamespace(W=4, H=4),
            )

            file_list = {}
            loader.preprocess_dataset_subprocess(
                [{"index": "subject", "path": subject_dir}],
                preprocess_config,
                0,
                file_list,
            )

            self.assertEqual(len(file_list[0]), 1)
            self.assertEqual(os.listdir(loader.cached_path), ["subject_input0.npy"])
            saved_frames = np.load(file_list[0][0])
            self.assertEqual(saved_frames.shape, (2, 4, 4, 4))
            self.assertEqual(saved_frames.dtype, np.uint8)

    def test_streamed_chunks_keep_frame_label_alignment(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.cached_path = temp_dir
            config_preprocess = SimpleNamespace(
                CHUNK_LENGTH=2,
                CROP_FACE=SimpleNamespace(
                    REGION=SimpleNamespace(MODE="POLYGON")
                ),
                RESIZE=SimpleNamespace(W=1, H=1),
            )
            frames = np.zeros((5, 1, 1, 4), dtype=np.float32)
            frames[:, 0, 0, 0] = np.arange(5)
            labels = np.arange(5, dtype=np.float32)

            input_paths = loader._save_streamed_chunks(
                iter(frames), labels, 5, config_preprocess, "subject"
            )

            self.assertEqual(len(input_paths), 2)
            first_chunk = np.load(input_paths[0])
            second_chunk = np.load(input_paths[1])
            self.assertEqual(first_chunk.dtype, np.uint8)
            self.assertEqual(second_chunk.dtype, np.uint8)
            np.testing.assert_array_equal(first_chunk[:, 0, 0, 0], [0, 1])
            np.testing.assert_array_equal(second_chunk[:, 0, 0, 0], [2, 3])
            np.testing.assert_array_equal(
                np.load(os.path.join(temp_dir, "subject_label0.npy")), [0, 1]
            )
            np.testing.assert_array_equal(
                np.load(os.path.join(temp_dir, "subject_label1.npy")), [2, 3]
            )

    def test_frame_encoding_rounds_rgb_and_keeps_mask_binary(self):
        frame = np.array(
            [[[1.2, 8.6, 255.0, 1.0], [2.7, 9.1, 0.0, 0.0]]],
            dtype=np.float32,
        )

        encoded = ISeeYouLoader._encode_frame_uint8(frame)

        self.assertEqual(encoded.dtype, np.uint8)
        np.testing.assert_array_equal(
            encoded, np.array([[[1, 9, 255, 1], [3, 9, 0, 0]]], dtype=np.uint8)
        )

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

    def test_supervised_test_item_omits_label_and_video_path_when_evaluation_is_disabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "subject_input0.npy")
            np.save(input_path, np.zeros((2, 4, 4, 3), dtype=np.uint8))

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.evaluation_enabled = False
            loader.supervised_test = True
            loader.source_video_paths = {"subject": "/videos/subject/video.avi"}
            loader.inputs = [input_path]
            loader.labels = [os.path.join(temp_dir, "missing_label.npy")]
            loader.data_format = "NDHWC"

            item = loader[0]

            self.assertEqual(item[1:], ("subject", "0"))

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
                        RESULTS_PATH=os.path.join(temp_dir, "results"),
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
                temp_dir, "results", "video", "BVP_POS_video.txt"
            )
            self.assertTrue(os.path.isfile(output_path))

    def test_predictor_aggregates_video_chunks_in_chunk_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source_video = os.path.join(temp_dir, "subject", "10_0.avi")
            os.makedirs(os.path.dirname(source_video))
            results_path = os.path.join(temp_dir, "results")
            config = SimpleNamespace(
                UNSUPERVISED=SimpleNamespace(
                    DATA=SimpleNamespace(
                        DATA_FORMAT="NDHWC",
                        FS=30,
                        DATASET="ISeeYou",
                        RESULTS_PATH=results_path,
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

            def batch(chunk_id, value):
                return (
                    torch.full((1, 30, 4, 4, 3), value),
                    ("10_0",),
                    (chunk_id,),
                    (source_video,),
                )

            def signal_from_frames(frames, *args):
                return np.full(frames.shape[0], frames[0, 0, 0, 0], dtype=np.float32)

            mocked_methods = {
                name: signal_from_frames
                for name in (
                    "POS_WANG",
                    "CHROME_DEHAAN",
                    "ICA_POH",
                    "GREEN",
                    "LGI",
                    "PBV",
                    "OMIT",
                )
            }

            with patch.multiple(unsupervised_predictor, **mocked_methods):
                unsupervised_predictor.unsupervised_predict(
                    config,
                    {"unsupervised": [batch("1", 2), batch("0", 1)]},
                    "POS",
                )

            output_path = os.path.join(
                results_path, "10_0", "BVP_POS_10_0.txt"
            )
            signal = np.loadtxt(output_path)
            np.testing.assert_array_equal(signal[:30], np.ones(30))
            np.testing.assert_array_equal(signal[30:], np.full(30, 2))


if __name__ == "__main__":
    unittest.main()
