import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np

from dataset.data_loader.ISeeYouLoader import ISeeYouLoader
from unsupervised_methods.utils import process_video


class FakeVideoCapture:
    def __init__(self, frames):
        self.frames = iter(frames)

    def isOpened(self):
        return True

    def read(self):
        try:
            return True, next(self.frames).copy()
        except StopIteration:
            return False, None

    def release(self):
        pass


class ISeeYouMaskTests(unittest.TestCase):
    width = 64
    height = 48
    frame_count = 2

    def _create_annotations(self, h5_path, include_manual_regions=True):
        face_oval = [
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
        ]
        left_eye = [
            263, 249, 390, 373, 374, 380, 381, 382, 359, 466, 388, 387,
            386, 385, 384, 398,
        ]
        right_eye = [
            33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160,
            159, 158, 157, 173,
        ]
        lips = [
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308,
            324, 318, 402, 317, 14, 87, 178, 88, 95, 78,
        ]
        landmarks = np.zeros((self.frame_count, 478, 3), dtype=np.float32)
        landmarks[:, :, :2] = 0.5

        def set_ellipse(indices, center_x, center_y, radius_x, radius_y):
            angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
            for point_index, angle in zip(indices, angles):
                landmarks[:, point_index, 0] = (
                    center_x + radius_x * np.cos(angle)
                ) / self.width
                landmarks[:, point_index, 1] = (
                    center_y + radius_y * np.sin(angle)
                ) / self.height

        set_ellipse(face_oval, 32, 24, 20, 21)
        set_ellipse(left_eye, 25, 19, 4, 2)
        set_ellipse(right_eye, 39, 19, 4, 2)
        set_ellipse(lips, 32, 33, 7, 3)
        ring_polygon = np.asarray([
            [12, 24], [19, 6], [32, 3], [45, 6],
            [52, 24], [45, 42], [32, 45], [19, 42],
        ], dtype=np.int32)

        with h5py.File(h5_path, "w") as annotation_file:
            annotation_file.attrs.update(
                frame_width=self.width,
                frame_height=self.height,
                fps=30.0,
                frame_count=self.frame_count,
                video_filename="sample.avi",
                landmark_count=478,
                coordinate_system="MediaPipe normalized face coordinates",
                frame_indexing="Zero-based",
            )
            annotation_file.create_dataset("landmarks", data=landmarks)
            annotation_file.create_dataset("face_detected", data=[False, True])
            annotation_file.create_dataset("source_frame", data=[1, 1])

            blur_regions = annotation_file.create_group("blur_regions")
            blur_regions.attrs.update(
                frame_width=self.width,
                frame_height=self.height,
                coordinate_system="Zero-based video pixel coordinates (x, y)",
                frame_indexing="Zero-based; end is inclusive",
            )
            if include_manual_regions:
                manual_polygon = np.asarray(
                    [[5, 5], [8, 5], [8, 8], [5, 8]], dtype=np.int32
                )
                blur_regions.create_dataset("frame_ranges", data=[[0, 0]])
                blur_regions.create_dataset("polygon_offsets", data=[0, 4])
                blur_regions.create_dataset("polygon_points", data=manual_polygon)

            face_blur = blur_regions.create_group("face_blur")
            face_blur.attrs.update(
                frame_width=self.width,
                frame_height=self.height,
                coordinate_system="Zero-based video pixel coordinates (x, y)",
                frame_indexing="Zero-based",
            )
            polygons = []
            roles = []
            frame_indices = []
            stroke_widths = []
            for frame_index in range(self.frame_count):
                polygons.extend([
                    np.asarray(
                        [[28, 27], [36, 27], [36, 35], [28, 35]],
                        dtype=np.int32,
                    ),
                    ring_polygon,
                    np.asarray(
                        [[30, 29], [31, 29], [31, 30], [30, 30]],
                        dtype=np.int32,
                    ),
                ])
                roles.extend([b"include", b"include", b"exclude"])
                frame_indices.extend([frame_index] * 3)
                stroke_widths.extend([0, 2, 0])

            offsets = np.concatenate((
                [0], np.cumsum([len(polygon) for polygon in polygons])
            )).astype(np.uint64)
            face_blur.create_dataset("frame_indices", data=frame_indices)
            face_blur.create_dataset(
                "region_names",
                data=np.asarray([
                    b"blur_include",
                    b"outside_face_ring",
                    b"blur_exclude",
                ] * self.frame_count),
            )
            face_blur.create_dataset("region_roles", data=np.asarray(roles))
            face_blur.create_dataset("stroke_width_px", data=stroke_widths)
            face_blur.create_dataset("polygon_offsets", data=offsets)
            face_blur.create_dataset("polygon_points", data=np.concatenate(polygons))

    def test_resize_preserves_small_valid_regions_without_blurred_color_bleed(self):
        image = np.full((16, 16, 3), 200, dtype=np.uint8)
        image[8, 8] = [12, 34, 56]
        valid_mask = np.zeros((16, 16), dtype=bool)
        valid_mask[8, 8] = True

        resized_rgb, resized_mask = ISeeYouLoader._resize_valid_crop(
            image, valid_mask, width=1, height=1
        )

        self.assertTrue(resized_mask[0, 0])
        np.testing.assert_allclose(resized_rgb[0, 0], [12, 34, 56])

    def test_invalid_mask_diagnostic_is_shown_and_waits_for_user(self):
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        face_mask = np.zeros((24, 32), dtype=np.uint8)
        face_mask[4:20, 8:24] = 1
        blur_mask = face_mask.copy()
        valid_mask = np.zeros_like(face_mask, dtype=bool)

        with patch.dict(os.environ, {"DISPLAY": ":1"}), patch(
            "dataset.data_loader.ISeeYouLoader.cv2.namedWindow"
        ) as named_window, patch(
            "dataset.data_loader.ISeeYouLoader.cv2.imshow"
        ) as show_image, patch(
            "dataset.data_loader.ISeeYouLoader.cv2.waitKey", return_value=0
        ) as wait_key, patch(
            "dataset.data_loader.ISeeYouLoader.cv2.destroyWindow"
        ) as destroy_window:
            ISeeYouLoader._show_mask_diagnostic(
                frame, face_mask, blur_mask, valid_mask, 5708, "/data/23_0.avi"
            )

        named_window.assert_called_once()
        show_image.assert_called_once()
        diagnostic = show_image.call_args.args[1]
        self.assertEqual(diagnostic.shape, (112, 64, 3))
        wait_key.assert_called_once_with(0)
        destroy_window.assert_called_once()

    def test_video_frames_use_their_hdf5_masks_without_running_detection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "sample.avi")
            h5_path = os.path.join(temp_dir, "sample_landmarks.h5")
            self._create_annotations(h5_path)

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.config_data = SimpleNamespace(FS=30)
            region_config = SimpleNamespace(EXCLUDE_EYES=True, EXCLUDE_MOUTH=True)
            crop_config = SimpleNamespace(
                REGION=region_config,
                USE_LARGE_FACE_BOX=False,
                LARGE_BOX_COEF=1.5,
                DEBUG_H5=False,
            )
            preprocess_config = SimpleNamespace(
                CROP_FACE=crop_config,
                RESIZE=SimpleNamespace(W=32, H=32),
                DATA_TYPE=["Raw"],
                LABEL_TYPE="Raw",
                DO_CHUNK=False,
            )
            frames_bgr = [
                np.full((self.height, self.width, 3), 100, dtype=np.uint8)
                for _ in range(self.frame_count)
            ]

            with patch(
                "dataset.data_loader.ISeeYouLoader.cv2.VideoCapture",
                return_value=FakeVideoCapture(frames_bgr),
            ), patch.object(
                loader,
                "_get_mediapipe_detector",
                side_effect=AssertionError("Runtime MediaPipe detection must not run."),
            ), patch.object(
                ISeeYouLoader, "_show_mask_diagnostic"
            ) as show_mask_diagnostic:
                frames = loader.read_video(video_path, h5_path, preprocess_config)

            show_mask_diagnostic.assert_not_called()
            crop_config.DEBUG_H5 = True
            with patch(
                "dataset.data_loader.ISeeYouLoader.cv2.VideoCapture",
                return_value=FakeVideoCapture(frames_bgr),
            ), patch.object(
                loader,
                "_get_mediapipe_detector",
                side_effect=AssertionError("Runtime MediaPipe detection must not run."),
            ), patch.object(
                ISeeYouLoader, "_show_mask_diagnostic"
            ) as show_mask_diagnostic:
                frames = loader.read_video(video_path, h5_path, preprocess_config)

            self.assertEqual(show_mask_diagnostic.call_count, 1)
            self.assertEqual(show_mask_diagnostic.call_args.args[4], 0)
            self.assertEqual(frames.shape, (self.frame_count, 32, 32, 4))
            mask = frames[..., 3]
            self.assertTrue(np.all(np.isin(np.unique(mask), [0.0, 1.0])))
            self.assertTrue(np.any(mask == 0))
            self.assertTrue(np.any(mask == 1))
            processed_frames, labels = loader.preprocess(
                frames, None, preprocess_config
            )
            self.assertEqual(processed_frames.shape, (1, self.frame_count, 32, 32, 4))
            self.assertIsNone(labels)
            self.assertEqual(
                process_video(processed_frames[0]).shape,
                (1, 3, self.frame_count),
            )

            annotations = loader._read_annotations(h5_path, video_path)
            blur_mask = loader._build_blur_mask(0, annotations)
            self.assertEqual(blur_mask[6, 6], 255)
            self.assertEqual(blur_mask[6, 4], 0)
            self.assertEqual(blur_mask[27, 28], 255)
            self.assertEqual(blur_mask[29, 30], 0)
            self.assertEqual(blur_mask[2, 32], 255)
            self.assertEqual(blur_mask[3, 32], 0)
            self.assertEqual(loader._build_blur_mask(1, annotations)[6, 6], 0)

    def test_rectangle_roi_uses_hdf5_landmarks_and_returns_rgb_frames(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "sample.avi")
            h5_path = os.path.join(temp_dir, "sample_landmarks.h5")
            self._create_annotations(h5_path)

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.config_data = SimpleNamespace(FS=30)
            crop_config = SimpleNamespace(
                REGION=SimpleNamespace(
                    MODE="RECTANGLE",
                    EXCLUDE_EYES=True,
                    EXCLUDE_MOUTH=True,
                ),
                USE_LARGE_FACE_BOX=False,
                LARGE_BOX_COEF=1.5,
                DEBUG_H5=False,
            )
            preprocess_config = SimpleNamespace(
                CROP_FACE=crop_config,
                RESIZE=SimpleNamespace(W=32, H=32),
                DATA_TYPE=["Raw"],
                LABEL_TYPE="Raw",
                DO_CHUNK=False,
            )
            annotations = loader._read_annotations(h5_path, video_path)
            face_mask = np.zeros((self.height, self.width), dtype=np.uint8)
            loader._draw_landmark_face_rectangle(
                face_mask, annotations["landmarks"][0]
            )
            ys, xs = np.where(face_mask)
            self.assertEqual((xs.min(), ys.min()), (12, 3))
            self.assertEqual((xs.max(), ys.max()), (52, 45))

            frames_bgr = [
                np.full((self.height, self.width, 3), 100, dtype=np.uint8)
                for _ in range(self.frame_count)
            ]

            with patch(
                "dataset.data_loader.ISeeYouLoader.cv2.VideoCapture",
                return_value=FakeVideoCapture(frames_bgr),
            ), patch.object(
                loader,
                "_get_mediapipe_detector",
                side_effect=AssertionError("Runtime face detection must not run."),
            ):
                frames = loader.read_video(video_path, h5_path, preprocess_config)

            self.assertEqual(frames.shape, (self.frame_count, 32, 32, 3))
            processed_frames, labels = loader.preprocess(
                frames, None, preprocess_config
            )
            self.assertEqual(processed_frames.shape, (1, self.frame_count, 32, 32, 3))
            self.assertIsNone(labels)

            crop_config.DEBUG_H5 = True
            with patch(
                "dataset.data_loader.ISeeYouLoader.cv2.VideoCapture",
                return_value=FakeVideoCapture(frames_bgr),
            ), patch.object(
                ISeeYouLoader, "_show_face_rectangle_diagnostic"
            ) as show_face_rectangle, patch.object(
                ISeeYouLoader, "_show_mask_diagnostic"
            ) as show_mask_diagnostic:
                loader.read_video(video_path, h5_path, preprocess_config)

            show_face_rectangle.assert_called_once()
            np.testing.assert_array_equal(
                show_face_rectangle.call_args.args[0], frames_bgr[0]
            )
            self.assertEqual(show_face_rectangle.call_args.args[2], video_path)
            show_mask_diagnostic.assert_not_called()

    def test_invalid_face_mask_does_not_show_diagnostic_when_debug_is_disabled(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "sample.avi")
            h5_path = os.path.join(temp_dir, "sample_landmarks.h5")
            self._create_annotations(h5_path)

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.config_data = SimpleNamespace(FS=30)
            crop_config = SimpleNamespace(
                REGION=SimpleNamespace(EXCLUDE_EYES=True, EXCLUDE_MOUTH=True),
                USE_LARGE_FACE_BOX=False,
                LARGE_BOX_COEF=1.5,
                DEBUG_H5=False,
            )
            preprocess_config = SimpleNamespace(
                CROP_FACE=crop_config,
                RESIZE=SimpleNamespace(W=32, H=32),
            )
            frames_bgr = [
                np.zeros((self.height, self.width, 3), dtype=np.uint8)
            ]

            with patch(
                "dataset.data_loader.ISeeYouLoader.cv2.VideoCapture",
                return_value=FakeVideoCapture(frames_bgr),
            ), patch.object(
                loader,
                "_build_blur_mask",
                return_value=np.ones((self.height, self.width), dtype=np.uint8),
            ), patch.object(
                ISeeYouLoader, "_show_mask_diagnostic"
            ) as show_mask_diagnostic:
                with self.assertRaisesRegex(
                    ValueError, "No unblurred face pixels remain"
                ):
                    list(loader._iter_video_frames(
                        video_path, h5_path, preprocess_config
                    ))

            show_mask_diagnostic.assert_not_called()

    def test_invalid_second_frame_reuses_previous_resized_mask(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "sample.avi")
            h5_path = os.path.join(temp_dir, "sample_landmarks.h5")
            self._create_annotations(h5_path)

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.config_data = SimpleNamespace(FS=30)
            crop_config = SimpleNamespace(
                REGION=SimpleNamespace(EXCLUDE_EYES=True, EXCLUDE_MOUTH=True),
                USE_LARGE_FACE_BOX=False,
                LARGE_BOX_COEF=1.5,
                DEBUG_H5=False,
            )
            preprocess_config = SimpleNamespace(
                CROP_FACE=crop_config,
                RESIZE=SimpleNamespace(W=32, H=32),
            )
            frames_bgr = [
                np.full((self.height, self.width, 3), 100, dtype=np.uint8),
                np.full((self.height, self.width, 3), 200, dtype=np.uint8),
            ]
            blur_masks = [
                np.zeros((self.height, self.width), dtype=np.uint8),
                np.ones((self.height, self.width), dtype=np.uint8),
            ]

            with patch(
                "dataset.data_loader.ISeeYouLoader.cv2.VideoCapture",
                return_value=FakeVideoCapture(frames_bgr),
            ), patch.object(
                loader, "_build_blur_mask", side_effect=blur_masks
            ), patch.object(
                ISeeYouLoader, "_show_mask_diagnostic"
            ) as show_mask_diagnostic:
                frames = list(loader._iter_video_frames(
                    video_path, h5_path, preprocess_config
                ))

            self.assertEqual(len(frames), 2)
            first_mask = frames[0][..., 3]
            second_mask = frames[1][..., 3]
            np.testing.assert_array_equal(second_mask, first_mask)
            show_mask_diagnostic.assert_not_called()

    def test_face_blur_works_without_optional_manual_region_datasets(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = os.path.join(temp_dir, "sample.avi")
            h5_path = os.path.join(temp_dir, "sample_landmarks.h5")
            self._create_annotations(h5_path, include_manual_regions=False)

            loader = ISeeYouLoader.__new__(ISeeYouLoader)
            loader.config_data = SimpleNamespace(FS=30)
            annotations = loader._read_annotations(h5_path, video_path)

            self.assertEqual(annotations["manual_regions"], [])
            self.assertTrue(np.any(loader._build_blur_mask(0, annotations)))
            self.assertTrue(np.any(loader._build_blur_mask(1, annotations)))


if __name__ == "__main__":
    unittest.main()
