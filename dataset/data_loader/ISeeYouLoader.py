import os
import sys
import tempfile

import cv2
import h5py
import numpy as np
from tqdm import tqdm

from dataset.data_loader.BaseLoader import BaseLoader


class _NoUnblurredFacePixelsError(ValueError):
    pass


class _InvalidVideoAnnotationsError(ValueError):
    pass


class ISeeYouLoader(BaseLoader):
    """Load ISeeYou videos and masks from their saved HDF5 annotations."""

    _FACE_OVAL_LANDMARK_INDICES = np.asarray([
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    ], dtype=np.int32)

    def __init__(
        self,
        name,
        data_path,
        config_data,
        device=None,
        evaluation_enabled=True,
        supervised_test=False,
    ):
        self.dataset_name = name
        self.evaluation_enabled = evaluation_enabled
        self.supervised_test = supervised_test
        preprocess_config = config_data.PREPROCESS
        crop_config = preprocess_config.CROP_FACE

        if not crop_config.DO_CROP_FACE:
            raise ValueError("ISeeYou always crops the face using its HDF5 landmarks.")
        if crop_config.REGION.MODE.upper() not in ("POLYGON", "RECTANGLE"):
            raise ValueError(
                "ISeeYou supports CROP_FACE.REGION.MODE='POLYGON' or 'RECTANGLE'."
            )
        if crop_config.REGION.SOURCE.upper() != "H5_LANDMARKS":
            raise ValueError("ISeeYou requires CROP_FACE.REGION.SOURCE='H5_LANDMARKS'.")
        if crop_config.DETECTION.USE_MEDIAN_FACE_BOX:
            raise ValueError(
                "ISeeYou builds a separate HDF5 face crop for every frame; "
                "USE_MEDIAN_FACE_BOX must be False."
            )
        if list(preprocess_config.DATA_AUG) != ["None"]:
            raise ValueError("ISeeYou preprocessing supports only DATA_AUG: ['None'].")

        data_dirs = self.split_raw_data(
            self.get_raw_data(data_path), config_data.BEGIN, config_data.END
        )
        self.record_paths = {}
        missing_labels = []
        for data_dir in data_dirs:
            video_path, h5_path = self._find_video_and_h5(data_dir["path"])
            self.record_paths[data_dir["index"]] = (video_path, h5_path)
            ground_truth_path = os.path.join(data_dir["path"], "ground_truth.txt")
            if self.evaluation_enabled and not os.path.isfile(ground_truth_path):
                missing_labels.append(ground_truth_path)

        if missing_labels:
            raise FileNotFoundError(
                "INFERENCE.EVAL=True requires a real ground_truth.txt for every "
                f"ISeeYou recording. Missing: {', '.join(missing_labels)}"
            )

        super().__init__(name, data_path, config_data, device)
        self.source_video_paths = {
            index: paths[0] for index, paths in self.record_paths.items()
        }

    def get_raw_data(self, data_path, suffix=None):
        """Return recording directories under the dataset root."""
        if not os.path.isdir(data_path):
            raise FileNotFoundError(f"ISeeYou data directory does not exist: {data_path}")

        data_dirs = [
            os.path.join(data_path, name)
            for name in sorted(os.listdir(data_path))
            if os.path.isdir(os.path.join(data_path, name))
            and (suffix is None or name.endswith(suffix))
        ]
        if not data_dirs:
            raise ValueError(f"{self.dataset_name} data paths empty!")

        return [
            {"index": os.path.basename(data_dir), "path": data_dir}
            for data_dir in data_dirs
        ]

    @staticmethod
    def split_raw_data(data_dirs, begin, end):
        """Return the requested fraction of recording directories."""
        if begin == 0 and end == 1:
            return data_dirs
        file_num = len(data_dirs)
        return data_dirs[int(begin * file_num):int(end * file_num)]

    @staticmethod
    def _find_video_and_h5(data_dir):
        avi_files = sorted(
            os.path.join(data_dir, filename)
            for filename in os.listdir(data_dir)
            if filename.lower().endswith(".avi")
            and os.path.isfile(os.path.join(data_dir, filename))
        )
        if len(avi_files) != 1:
            raise ValueError(
                f"Expected exactly one AVI in {data_dir}, found {len(avi_files)}: "
                f"{avi_files}"
            )

        video_path = avi_files[0]
        video_stem = os.path.splitext(os.path.basename(video_path))[0]
        expected_h5_paths = [
            os.path.join(data_dir, f"{video_stem}_landmarks.h5"),
            os.path.join(data_dir, f"{video_stem}.h5"),
        ]
        matching_h5_paths = [
            path for path in expected_h5_paths if os.path.isfile(path)
        ]
        if not matching_h5_paths:
            available_h5_paths = sorted(
                os.path.join(data_dir, filename)
                for filename in os.listdir(data_dir)
                if filename.lower().endswith((".h5", ".hdf5"))
                and os.path.isfile(os.path.join(data_dir, filename))
            )
            if len(available_h5_paths) == 1:
                matching_h5_paths = available_h5_paths
        if len(matching_h5_paths) != 1:
            raise FileNotFoundError(
                f"Expected one HDF5 annotation for {video_path}; checked "
                f"{expected_h5_paths}."
            )
        return video_path, matching_h5_paths[0]

    def __getitem__(self, index):
        data, label, filename, chunk_id = super().__getitem__(
            index, include_label=self.evaluation_enabled
        )
        if getattr(self, "supervised_test", False):
            if self.evaluation_enabled:
                return data, label, filename, chunk_id
            return data, filename, chunk_id

        source_video_path = self.source_video_paths.get(filename, "")
        if not self.evaluation_enabled:
            return data, filename, chunk_id, source_video_path
        return data, label, filename, chunk_id, source_video_path

    def preprocess_dataset(self, data_dirs, config_preprocess, begin, end):
        """Preprocess sequentially so annotation errors reach the caller directly."""
        data_dirs_split = self.split_raw_data(data_dirs, begin, end)
        file_list_dict = {}
        for index, _ in enumerate(tqdm(data_dirs_split, ncols=80)):
            self.preprocess_dataset_subprocess(
                data_dirs_split, config_preprocess, index, file_list_dict
            )
        self.build_file_list(file_list_dict)
        self.load_preprocessed_data()
        print("Total Number of raw files preprocessed:", len(data_dirs_split), end="\n\n")

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        data_dir = data_dirs[i]
        saved_filename = data_dir["index"]
        video_path, h5_path = self.record_paths[saved_filename]

        if self._can_stream_raw_frames(config_preprocess):
            try:
                file_list_dict[i] = self._preprocess_video_stream(
                    data_dir, video_path, h5_path, config_preprocess, saved_filename
                )
            except (_NoUnblurredFacePixelsError, _InvalidVideoAnnotationsError) as error:
                self._skip_video_with_invalid_mask(
                    saved_filename, i, file_list_dict, error
                )
                return
            print(f"Successfully finished processing {saved_filename}")
            return

        try:
            frames = self.read_video(video_path, h5_path, config_preprocess)
        except (_NoUnblurredFacePixelsError, _InvalidVideoAnnotationsError) as error:
            self._skip_video_with_invalid_mask(
                saved_filename, i, file_list_dict, error
            )
            return

        if self.evaluation_enabled:
            ground_truth_path = os.path.join(data_dir["path"], "ground_truth.txt")
            if not os.path.isfile(ground_truth_path):
                raise FileNotFoundError(
                    f"INFERENCE.EVAL=True requires a real ground truth: {ground_truth_path}"
                )
            bvps = self.read_wave(ground_truth_path)
            if len(bvps) == 0:
                raise ValueError(f"Ground-truth file is empty: {ground_truth_path}")
            if len(bvps) != frames.shape[0]:
                bvps = BaseLoader.resample_ppg(bvps, frames.shape[0])
        else:
            bvps = None

        frames, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
        input_name_list, _ = self.save_multi_process(
            frames, bvps_clips, saved_filename
        )
        file_list_dict[i] = input_name_list
        print(f"Successfully finished processing {saved_filename}")

    def _skip_video_with_invalid_mask(self, filename, index, file_list_dict, error):
        if os.path.isdir(self.cached_path):
            input_prefix = f"{filename}_input"
            label_prefix = f"{filename}_label"
            for entry in os.scandir(self.cached_path):
                if (
                    entry.is_file()
                    and entry.name.endswith(".npy")
                    and entry.name.startswith((input_prefix, label_prefix))
                ):
                    os.remove(entry.path)
        file_list_dict[index] = []
        print(f"Ignoring video {filename} due to invalid preprocessing metadata: {error}")

    @staticmethod
    def _can_stream_raw_frames(config_preprocess):
        return (
            list(getattr(config_preprocess, "DATA_TYPE", [])) == ["Raw"]
            and getattr(config_preprocess, "LABEL_TYPE", None)
            in ("Raw", "DiffNormalized", "Standardized")
            and hasattr(config_preprocess, "DO_CHUNK")
            and hasattr(config_preprocess, "RESIZE")
        )

    def _preprocess_video_stream(
        self, data_dir, video_path, h5_path, config_preprocess, saved_filename
    ):
        annotations = self._read_annotations(h5_path, video_path)
        frame_count = annotations["frame_count"]
        if self.evaluation_enabled:
            ground_truth_path = os.path.join(data_dir["path"], "ground_truth.txt")
            if not os.path.isfile(ground_truth_path):
                raise FileNotFoundError(
                    f"INFERENCE.EVAL=True requires a real ground truth: {ground_truth_path}"
                )
            bvps = self.read_wave(ground_truth_path)
            if len(bvps) == 0:
                raise ValueError(f"Ground-truth file is empty: {ground_truth_path}")
            if len(bvps) != frame_count:
                bvps = BaseLoader.resample_ppg(bvps, frame_count)
        else:
            bvps = None

        if bvps is not None:
            if config_preprocess.LABEL_TYPE == "DiffNormalized":
                bvps = BaseLoader.diff_normalize_label(bvps)
            elif config_preprocess.LABEL_TYPE == "Standardized":
                bvps = BaseLoader.standardized_label(bvps)

        os.makedirs(self.cached_path, exist_ok=True)
        frame_iterator = self._iter_video_frames(
            video_path, h5_path, config_preprocess, annotations=annotations
        )
        if config_preprocess.DO_CHUNK:
            return self._save_streamed_chunks(
                frame_iterator,
                bvps,
                frame_count,
                config_preprocess,
                saved_filename,
            )
        return self._save_streamed_recording(
            frame_iterator, bvps, frame_count, config_preprocess, saved_filename
        )

    def _save_streamed_recording(
        self, frame_iterator, bvps, frame_count, config_preprocess, filename
    ):
        height = config_preprocess.RESIZE.H
        width = config_preprocess.RESIZE.W
        channel_count = self._output_channel_count(config_preprocess)
        output_path = os.path.join(self.cached_path, f"{filename}_input0.npy")
        temporary_path = self._temporary_npy_path()
        try:
            frames = np.lib.format.open_memmap(
                temporary_path,
                mode="w+",
                dtype=np.uint8,
                shape=(frame_count, height, width, channel_count),
            )
            written = 0
            for frame in frame_iterator:
                frames[written] = self._encode_frame_uint8(frame)
                written += 1
            if written != frame_count:
                raise ValueError(
                    f"Expected {frame_count} processed frames for {filename}, "
                    f"received {written}."
                )
            frames.flush()
            del frames
            os.replace(temporary_path, output_path)
        finally:
            if os.path.exists(temporary_path):
                os.remove(temporary_path)

        if bvps is not None:
            self._save_npy_atomically(
                os.path.join(self.cached_path, f"{filename}_label0.npy"), bvps
            )
        return [output_path]

    def _save_streamed_chunks(
        self, frame_iterator, bvps, frame_count, config_preprocess, filename
    ):
        chunk_length = config_preprocess.CHUNK_LENGTH
        height = config_preprocess.RESIZE.H
        width = config_preprocess.RESIZE.W
        channel_count = self._output_channel_count(config_preprocess)
        frame_buffer = np.empty(
            (chunk_length, height, width, channel_count), dtype=np.uint8
        )
        input_paths = []
        written = 0
        chunk_index = 0
        for frame in frame_iterator:
            frame_buffer[written] = self._encode_frame_uint8(frame)
            written += 1
            if written == chunk_length:
                input_path = os.path.join(
                    self.cached_path, f"{filename}_input{chunk_index}.npy"
                )
                self._save_npy_atomically(input_path, frame_buffer)
                input_paths.append(input_path)
                if bvps is not None:
                    label_path = os.path.join(
                        self.cached_path, f"{filename}_label{chunk_index}.npy"
                    )
                    label_start = chunk_index * chunk_length
                    self._save_npy_atomically(
                        label_path, bvps[label_start:label_start + chunk_length]
                    )
                chunk_index += 1
                written = 0

        processed_count = chunk_index * chunk_length + written
        if processed_count != frame_count:
            raise ValueError(
                f"Expected {frame_count} processed frames for {filename}, "
                f"received {processed_count}."
            )
        return input_paths

    @staticmethod
    def _encode_frame_uint8(frame):
        encoded = np.empty(frame.shape, dtype=np.uint8)
        encoded[..., :3] = np.rint(np.clip(frame[..., :3], 0, 255)).astype(np.uint8)
        if frame.shape[-1] == 4:
            encoded[..., 3] = (frame[..., 3] > 0).astype(np.uint8)
        return encoded

    def _temporary_npy_path(self):
        with tempfile.NamedTemporaryFile(
            dir=self.cached_path, prefix=".iseeyou-", suffix=".npy", delete=False
        ) as temporary_file:
            return temporary_file.name

    @staticmethod
    def _save_npy_atomically(path, array):
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=os.path.dirname(path),
                prefix=".iseeyou-",
                suffix=".npy",
                delete=False,
            ) as temporary_file:
                temporary_path = temporary_file.name
                np.save(temporary_file, array)
            os.replace(temporary_path, path)
        finally:
            if temporary_path is not None and os.path.exists(temporary_path):
                os.remove(temporary_path)

    @staticmethod
    def _decode_h5_string(value):
        if isinstance(value, (bytes, np.bytes_)):
            return value.decode("utf-8")
        return str(value)

    @staticmethod
    def _extract_polygons(points, offsets, polygon_count, description):
        points = np.asarray(points, dtype=np.int32)
        offsets = np.asarray(offsets, dtype=np.int64)
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError(f"{description} polygon points must have shape (P, 2).")
        if (
            offsets.shape != (polygon_count + 1,)
            or offsets[0] != 0
            or offsets[-1] != len(points)
            or np.any(np.diff(offsets) < 0)
        ):
            raise ValueError(f"Invalid polygon offsets in {description}.")

        polygons = []
        for polygon_index in range(polygon_count):
            polygon = points[offsets[polygon_index]:offsets[polygon_index + 1]]
            if len(polygon) < 3:
                raise ValueError(
                    f"{description} polygon {polygon_index} has fewer than 3 points."
                )
            polygons.append(polygon)
        return polygons

    def _read_annotations(self, h5_path, video_path):
        with h5py.File(h5_path, "r") as annotation_file:
            required_attributes = ("frame_width", "frame_height", "fps", "frame_count")
            missing_attributes = [
                attribute
                for attribute in required_attributes
                if attribute not in annotation_file.attrs
            ]
            if missing_attributes:
                raise ValueError(
                    f"Missing HDF5 attributes in {h5_path}: {missing_attributes}"
                )

            frame_width = int(annotation_file.attrs["frame_width"])
            frame_height = int(annotation_file.attrs["frame_height"])
            frame_count = int(annotation_file.attrs["frame_count"])
            fps = float(annotation_file.attrs["fps"])
            coordinate_system = annotation_file.attrs.get("coordinate_system")
            landmark_coordinate_system = (
                self._decode_h5_string(coordinate_system).lower()
                if coordinate_system is not None
                else ""
            )
            if "mediapipe" not in landmark_coordinate_system or \
                    "normalized" not in landmark_coordinate_system:
                raise ValueError(
                    f"HDF5 landmarks in {h5_path} must use normalized coordinates."
                )
            frame_indexing = annotation_file.attrs.get("frame_indexing")
            if frame_indexing is not None and "zero-based" not in \
                    self._decode_h5_string(frame_indexing).lower():
                raise ValueError(f"HDF5 frame indexing in {h5_path} is not zero-based.")
            if frame_width <= 0 or frame_height <= 0 or frame_count <= 0 or fps <= 0:
                raise ValueError(f"Invalid frame dimensions, count, or FPS in {h5_path}.")
            expected_video = annotation_file.attrs.get("video_filename")
            if expected_video is not None and self._decode_h5_string(expected_video) != \
                    os.path.basename(video_path):
                raise ValueError(
                    f"HDF5 {h5_path} describes {self._decode_h5_string(expected_video)}, "
                    f"not {os.path.basename(video_path)}."
                )

            for dataset_name in ("landmarks", "face_detected", "source_frame"):
                if dataset_name not in annotation_file:
                    raise ValueError(f"Missing HDF5 dataset '{dataset_name}' in {h5_path}.")
            landmarks = np.asarray(annotation_file["landmarks"], dtype=np.float32)
            face_detected = np.asarray(annotation_file["face_detected"], dtype=bool)
            source_frame = np.asarray(annotation_file["source_frame"], dtype=np.int64)
            if (
                landmarks.ndim != 3
                or landmarks.shape[0] != frame_count
                or landmarks.shape[1] < 478
                or landmarks.shape[2] < 2
                or face_detected.shape != (frame_count,)
                or source_frame.shape != (frame_count,)
            ):
                raise ValueError(f"Inconsistent per-frame landmark arrays in {h5_path}.")
            if not np.isfinite(landmarks[:, :, :2]).all():
                raise ValueError(f"Non-finite face landmarks found in {h5_path}.")
            if np.any(source_frame < 0) or np.any(source_frame >= frame_count):
                raise ValueError(f"Invalid source_frame values in {h5_path}.")

            if "blur_regions" not in annotation_file:
                raise ValueError(f"Missing HDF5 group 'blur_regions' in {h5_path}.")
            blur_regions = annotation_file["blur_regions"]
            blur_coordinate_system = blur_regions.attrs.get("coordinate_system")
            if blur_coordinate_system is not None and "zero-based video pixel" not in \
                    self._decode_h5_string(blur_coordinate_system).lower():
                raise ValueError(
                    f"Blur polygons in {h5_path} must use zero-based video pixel coordinates."
                )
            blur_frame_indexing = blur_regions.attrs.get("frame_indexing")
            if blur_frame_indexing is not None and "zero-based" not in \
                    self._decode_h5_string(blur_frame_indexing).lower():
                raise ValueError(f"Blur frame ranges in {h5_path} are not zero-based.")
            manual_region_datasets = {
                "frame_ranges",
                "polygon_offsets",
                "polygon_points",
            }
            present_manual_datasets = manual_region_datasets.intersection(blur_regions.keys())
            if present_manual_datasets and present_manual_datasets != manual_region_datasets:
                missing_manual_datasets = sorted(
                    manual_region_datasets - present_manual_datasets
                )
                raise ValueError(
                    f"Incomplete manual blur region data in {h5_path}; "
                    f"missing datasets: {missing_manual_datasets}."
                )
            if present_manual_datasets:
                frame_ranges = np.asarray(blur_regions["frame_ranges"], dtype=np.int64)
                if frame_ranges.ndim != 2 or frame_ranges.shape[1] != 2:
                    raise ValueError(f"Invalid blur frame ranges in {h5_path}.")
                manual_polygons = self._extract_polygons(
                    blur_regions["polygon_points"],
                    blur_regions["polygon_offsets"],
                    len(frame_ranges),
                    "blur_regions",
                )
                if (
                    np.any(frame_ranges[:, 0] < 0)
                    or np.any(frame_ranges[:, 0] > frame_ranges[:, 1])
                    or np.any(frame_ranges[:, 1] >= frame_count)
                ):
                    raise ValueError(f"Invalid inclusive frame range in {h5_path}.")
            else:
                frame_ranges = np.empty((0, 2), dtype=np.int64)
                manual_polygons = []

            if "face_blur" not in blur_regions:
                raise ValueError(f"Missing HDF5 group 'blur_regions/face_blur' in {h5_path}.")
            face_blur = blur_regions["face_blur"]
            face_blur_coordinate_system = face_blur.attrs.get("coordinate_system")
            if face_blur_coordinate_system is not None and "zero-based video pixel" not in \
                    self._decode_h5_string(face_blur_coordinate_system).lower():
                raise ValueError(
                    f"face_blur polygons in {h5_path} must use zero-based video pixel coordinates."
                )
            face_blur_frame_indexing = face_blur.attrs.get("frame_indexing")
            if face_blur_frame_indexing is not None and "zero-based" not in \
                    self._decode_h5_string(face_blur_frame_indexing).lower():
                raise ValueError(f"face_blur frame indices in {h5_path} are not zero-based.")
            required_face_blur_datasets = (
                "frame_indices",
                "region_names",
                "region_roles",
                "stroke_width_px",
                "polygon_offsets",
                "polygon_points",
            )
            missing_face_blur_datasets = [
                name for name in required_face_blur_datasets if name not in face_blur
            ]
            if missing_face_blur_datasets:
                raise ValueError(
                    f"Missing face_blur datasets in {h5_path}: "
                    f"{missing_face_blur_datasets}."
                )
            frame_indices = np.asarray(face_blur["frame_indices"], dtype=np.int64)
            region_names = [
                self._decode_h5_string(name).strip().lower().replace("-", "_").replace(" ", "_")
                for name in np.asarray(face_blur["region_names"])
            ]
            region_roles = [
                self._decode_h5_string(role).strip().lower().replace("-", "_").replace(" ", "_")
                for role in np.asarray(face_blur["region_roles"])
            ]
            stroke_widths = np.asarray(face_blur["stroke_width_px"], dtype=np.int32)
            if (
                frame_indices.ndim != 1
                or len(region_names) != len(frame_indices)
                or len(region_roles) != len(frame_indices)
                or stroke_widths.shape != frame_indices.shape
                or np.any(frame_indices < 0)
                or np.any(frame_indices >= frame_count)
                or np.any(stroke_widths < 0)
            ):
                raise ValueError(f"Inconsistent face_blur polygon metadata in {h5_path}.")
            if any(role not in ("include", "exclude") for role in region_roles):
                raise ValueError(
                    f"Unsupported face_blur polygon role in {h5_path}; "
                    "roles must be 'include' or 'exclude'."
                )
            face_polygons = self._extract_polygons(
                face_blur["polygon_points"],
                face_blur["polygon_offsets"],
                len(frame_indices),
                "face_blur",
            )

            face_blur_by_frame = [[] for _ in range(frame_count)]
            for polygon_index, frame_index in enumerate(frame_indices):
                face_blur_by_frame[frame_index].append((
                    region_names[polygon_index],
                    region_roles[polygon_index],
                    face_polygons[polygon_index],
                    int(stroke_widths[polygon_index]),
                ))

            for group in (blur_regions, face_blur):
                if "frame_width" in group.attrs and \
                        int(group.attrs["frame_width"]) != frame_width:
                    raise ValueError(f"HDF5 blur width does not match video metadata: {h5_path}")
                if "frame_height" in group.attrs and \
                        int(group.attrs["frame_height"]) != frame_height:
                    raise ValueError(f"HDF5 blur height does not match video metadata: {h5_path}")

        if not np.isclose(fps, self.config_data.FS, rtol=0.01, atol=0.1):
            raise _InvalidVideoAnnotationsError(
                f"HDF5 FPS {fps} for {h5_path} does not match configured "
                f"FS={self.config_data.FS}."
            )

        return {
            "width": frame_width,
            "height": frame_height,
            "frame_count": frame_count,
            "landmarks": landmarks,
            "face_detected": face_detected,
            "source_frame": source_frame,
            "manual_regions": [
                (int(start), int(end), polygon)
                for (start, end), polygon in zip(frame_ranges, manual_polygons)
            ],
            "face_blur_by_frame": face_blur_by_frame,
        }

    @staticmethod
    def _draw_polygon(mask, polygon, value=1):
        polygon = np.asarray(polygon, dtype=np.int32)
        cv2.fillPoly(mask, [polygon.reshape((-1, 1, 2))], value)

    def _build_blur_mask(self, frame_index, annotations):
        height = annotations["height"]
        width = annotations["width"]
        blur_mask = np.zeros((height, width), dtype=np.uint8)
        for start_frame, end_frame, polygon in annotations["manual_regions"]:
            if start_frame <= frame_index <= end_frame:
                self._draw_polygon(blur_mask, polygon, value=255)

        feature_mask = np.zeros((height, width), dtype=np.uint8)
        face_border_mask = np.zeros_like(feature_mask)
        face_interior_mask = np.zeros_like(feature_mask)
        exclusion_mask = np.zeros_like(feature_mask)
        for region_name, role, polygon, stroke_width in \
                annotations["face_blur_by_frame"][frame_index]:
            polygon = np.asarray(polygon, dtype=np.int32).reshape((-1, 1, 2))
            if role == "exclude":
                cv2.fillPoly(exclusion_mask, [polygon], 255)
            elif role == "include" and region_name == "outside_face_ring":
                cv2.polylines(
                    face_border_mask,
                    [polygon],
                    isClosed=True,
                    color=255,
                    thickness=max(1, stroke_width),
                )
                cv2.fillPoly(face_interior_mask, [polygon], 255)
            elif role == "include":
                cv2.fillPoly(feature_mask, [polygon], 255)
            else:
                raise ValueError(
                    f"Unsupported face_blur region role '{role}' for region "
                    f"'{region_name}' in frame {frame_index}."
                )

        face_ring_mask = cv2.bitwise_and(
            face_border_mask, cv2.bitwise_not(face_interior_mask)
        )
        standard_mask = cv2.bitwise_or(feature_mask, face_ring_mask)
        standard_mask = cv2.bitwise_and(
            standard_mask, cv2.bitwise_not(exclusion_mask)
        )
        return cv2.bitwise_or(blur_mask, standard_mask)

    @staticmethod
    def _face_crop_box(face_mask, use_larger_box, larger_box_coef):
        ys, xs = np.where(face_mask > 0)
        if len(xs) == 0:
            return None

        frame_height, frame_width = face_mask.shape
        x_start, x_end = int(xs.min()), int(xs.max()) + 1
        y_start, y_end = int(ys.min()), int(ys.max()) + 1
        if use_larger_box:
            if larger_box_coef <= 0:
                raise ValueError("LARGE_BOX_COEF must be positive.")
            center_x = (x_start + x_end) / 2
            center_y = (y_start + y_end) / 2
            box_width = (x_end - x_start) * larger_box_coef
            box_height = (y_end - y_start) * larger_box_coef
            x_start = max(0, int(np.floor(center_x - box_width / 2)))
            x_end = min(frame_width, int(np.ceil(center_x + box_width / 2)))
            y_start = max(0, int(np.floor(center_y - box_height / 2)))
            y_end = min(frame_height, int(np.ceil(center_y + box_height / 2)))
        return x_start, y_start, x_end, y_end

    @classmethod
    def _draw_landmark_face_rectangle(cls, mask, normalized_landmarks):
        frame_height, frame_width = mask.shape
        landmarks = np.asarray(normalized_landmarks)
        if landmarks.ndim != 2 or landmarks.shape[0] <= \
                int(cls._FACE_OVAL_LANDMARK_INDICES.max()) or landmarks.shape[1] < 2:
            raise ValueError(
                "Not enough MediaPipe landmarks to construct a face rectangle."
            )

        face_points = landmarks[cls._FACE_OVAL_LANDMARK_INDICES, :2]
        points = np.column_stack((
            np.clip(face_points[:, 0] * frame_width, 0, frame_width - 1),
            np.clip(face_points[:, 1] * frame_height, 0, frame_height - 1),
        )).astype(np.int32)
        x_start, y_start = points.min(axis=0)
        x_end, y_end = points.max(axis=0)
        cv2.rectangle(
            mask,
            (int(x_start), int(y_start)),
            (int(x_end), int(y_end)),
            color=1,
            thickness=-1,
        )

    @staticmethod
    def _mask_diagnostic_panel(frame_bgr, mask, color, title, scale):
        overlay = frame_bgr.copy()
        overlay[mask] = color
        panel = cv2.addWeighted(frame_bgr, 0.6, overlay, 0.4, 0)
        if scale < 1:
            panel = cv2.resize(
                panel,
                (int(panel.shape[1] * scale), int(panel.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )
        title_bar = np.zeros((32, panel.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            title_bar,
            title,
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return np.vstack((title_bar, panel))

    @classmethod
    def _build_mask_diagnostic(cls, frame_bgr, face_mask, blur_mask, valid_mask):
        scale = min(1.0, 960 / frame_bgr.shape[1])
        face_mask = face_mask > 0
        blur_mask = blur_mask > 0
        valid_mask = valid_mask > 0

        final_overlay = frame_bgr.copy()
        final_overlay[face_mask] = (255, 200, 0)
        final_overlay[blur_mask] = (0, 0, 255)
        final_overlay[valid_mask] = (0, 255, 0)
        if scale < 1:
            final_overlay = cv2.resize(
                final_overlay,
                (
                    int(final_overlay.shape[1] * scale),
                    int(final_overlay.shape[0] * scale),
                ),
                interpolation=cv2.INTER_AREA,
            )
        title_bar = np.zeros((32, final_overlay.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            title_bar,
            "Final: face=cyan, blur=red, valid input=green",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        final_panel = np.vstack((title_bar, final_overlay))

        original = frame_bgr
        if scale < 1:
            original = cv2.resize(
                original,
                (int(original.shape[1] * scale), int(original.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )
        original_title = np.zeros((32, original.shape[1], 3), dtype=np.uint8)
        cv2.putText(
            original_title,
            "Original frame",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        original_panel = np.vstack((original_title, original))
        face_panel = cls._mask_diagnostic_panel(
            frame_bgr, face_mask, (255, 200, 0), "Face mask", scale
        )
        blur_panel = cls._mask_diagnostic_panel(
            frame_bgr, blur_mask, (0, 0, 255), "Blur mask", scale
        )
        return np.vstack((
            np.hstack((original_panel, face_panel)),
            np.hstack((blur_panel, final_panel)),
        ))

    @classmethod
    def _show_mask_diagnostic(cls, frame_bgr, face_mask, blur_mask, valid_mask,
                              frame_index, video_path):
        diagnostic = cls._build_mask_diagnostic(
            frame_bgr, face_mask, blur_mask, valid_mask
        )
        window_name = f"ISeeYou masks: {os.path.basename(video_path)}"
        has_display = (
            os.name == "nt"
            or sys.platform == "darwin"
            or os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
        )
        if has_display:
            try:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.imshow(window_name, diagnostic)
                print(
                    f"Inspecting masks for frame {frame_index} of {video_path}. "
                    "Press any key in the image window to continue."
                )
                cv2.waitKey(0)
                cv2.destroyWindow(window_name)
                return
            except cv2.error:
                cv2.destroyAllWindows()

        file_descriptor, image_path = tempfile.mkstemp(
            prefix="iseeyou-invalid-mask-", suffix=".png"
        )
        os.close(file_descriptor)
        if not cv2.imwrite(image_path, diagnostic):
            os.remove(image_path)
            raise OSError(f"Could not save invalid-mask diagnostic image: {image_path}")
        print(
            f"Could not display the mask preview window. "
            f"Saved it to {image_path}."
        )

    @staticmethod
    def _show_face_rectangle_diagnostic(frame_bgr, face_mask, video_path):
        ys, xs = np.where(face_mask > 0)
        if len(xs) == 0:
            raise ValueError(f"No face rectangle to display for {video_path}.")

        diagnostic = frame_bgr.copy()
        cv2.rectangle(
            diagnostic,
            (int(xs.min()), int(ys.min())),
            (int(xs.max()), int(ys.max())),
            color=(0, 255, 0),
            thickness=2,
        )
        window_name = f"ISeeYou face rectangle: {os.path.basename(video_path)}"
        has_display = (
            os.name == "nt"
            or sys.platform == "darwin"
            or os.environ.get("DISPLAY")
            or os.environ.get("WAYLAND_DISPLAY")
        )
        if has_display:
            try:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                cv2.imshow(window_name, diagnostic)
                print(
                    f"Inspecting the face rectangle in {video_path}. "
                    "Press any key in the image window to continue."
                )
                cv2.waitKey(0)
                cv2.destroyWindow(window_name)
                return
            except cv2.error:
                cv2.destroyAllWindows()

        file_descriptor, image_path = tempfile.mkstemp(
            prefix="iseeyou-face-rectangle-", suffix=".png"
        )
        os.close(file_descriptor)
        if not cv2.imwrite(image_path, diagnostic):
            os.remove(image_path)
            raise OSError(f"Could not save face rectangle diagnostic image: {image_path}")
        print(
            f"Could not display the face rectangle preview window. "
            f"Saved it to {image_path}."
        )

    def read_video(self, video_path, h5_path, config_preprocess):
        """Return all cropped frames, preserving the legacy array-based interface."""
        annotations = self._read_annotations(h5_path, video_path)
        frames = np.empty(
            (
                annotations["frame_count"],
                config_preprocess.RESIZE.H,
                config_preprocess.RESIZE.W,
                self._output_channel_count(config_preprocess),
            ),
            dtype=np.float32,
        )
        for frame_index, frame in enumerate(self._iter_video_frames(
            video_path, h5_path, config_preprocess, annotations=annotations
        )):
            frames[frame_index] = frame
        return frames

    @staticmethod
    def _output_channel_count(config_preprocess):
        mode = getattr(config_preprocess.CROP_FACE.REGION, "MODE", "POLYGON")
        return 4 if mode.upper() == "POLYGON" else 3

    @staticmethod
    def _resize_valid_crop(cropped_rgb, cropped_mask, width, height):
        mask_weights = cropped_mask.astype(np.float32)
        valid_coverage = cv2.resize(
            mask_weights, (width, height), interpolation=cv2.INTER_AREA
        )
        valid_rgb = cv2.resize(
            cropped_rgb.astype(np.float32) * mask_weights[..., np.newaxis],
            (width, height),
            interpolation=cv2.INTER_AREA,
        )
        resized_rgb = np.zeros((height, width, 3), dtype=np.float32)
        valid_pixels = valid_coverage > 0
        np.divide(
            valid_rgb,
            valid_coverage[..., np.newaxis],
            out=resized_rgb,
            where=valid_pixels[..., np.newaxis],
        )
        return resized_rgb, valid_pixels

    def _iter_video_frames(
        self, video_path, h5_path, config_preprocess, annotations=None
    ):
        """Yield cropped RGB frames and their valid-region masks one frame at a time."""
        if annotations is None:
            annotations = self._read_annotations(h5_path, video_path)
        crop_config = config_preprocess.CROP_FACE
        region_config = crop_config.REGION
        region_mode = getattr(region_config, "MODE", "POLYGON").upper()
        width = config_preprocess.RESIZE.W
        height = config_preprocess.RESIZE.H
        capture = cv2.VideoCapture(video_path)
        if not capture.isOpened():
            raise ValueError(f"Could not open ISeeYou video: {video_path}")

        frames = []
        frame_index = 0
        previous_resized_mask = None
        try:
            while True:
                success, frame_bgr = capture.read()
                if not success:
                    break
                if frame_index >= annotations["frame_count"]:
                    raise ValueError(
                        f"Video {video_path} has more frames than its HDF5 annotations."
                    )
                frame_height, frame_width = frame_bgr.shape[:2]
                if (frame_width, frame_height) != (
                    annotations["width"], annotations["height"]
                ):
                    raise ValueError(
                        f"Frame {frame_index} dimensions in {video_path} do not match "
                        f"its HDF5 annotations."
                    )

                face_mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
                if region_mode == "POLYGON":
                    BaseLoader._draw_mediapipe_face_mask(
                        face_mask,
                        annotations["landmarks"][frame_index],
                        region_config,
                    )
                else:
                    self._draw_landmark_face_rectangle(
                        face_mask, annotations["landmarks"][frame_index]
                    )
                blur_mask = self._build_blur_mask(frame_index, annotations)
                valid_mask = (face_mask > 0) & (blur_mask == 0)
                if getattr(crop_config, "DEBUG_H5", False) and frame_index == 0:
                    if frame_index == 0 and region_mode == "RECTANGLE":
                        self._show_face_rectangle_diagnostic(
                            frame_bgr, face_mask, video_path
                        )
                    else:
                        self._show_mask_diagnostic(
                            frame_bgr,
                            face_mask,
                            blur_mask,
                            valid_mask,
                            frame_index,
                            video_path,
                        )

                crop_box = self._face_crop_box(
                    face_mask,
                    crop_config.USE_LARGE_FACE_BOX,
                    crop_config.LARGE_BOX_COEF,
                )
                if crop_box is None:
                    source_frame = annotations["source_frame"][frame_index]
                    detected = annotations["face_detected"][frame_index]
                    raise ValueError(
                        f"No face mask for frame {frame_index} of {video_path} "
                        f"(face_detected={detected}, source_frame={source_frame})."
                    )

                x_start, y_start, x_end, y_end = crop_box
                if region_mode == "RECTANGLE":
                    valid_mask = np.zeros_like(face_mask, dtype=bool)
                    valid_mask[y_start:y_end, x_start:x_end] = True
                    valid_mask &= blur_mask == 0

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                cropped_rgb = frame_rgb[y_start:y_end, x_start:x_end]
                if not np.any(valid_mask):
                    if previous_resized_mask is None:
                        raise _NoUnblurredFacePixelsError(
                            f"No unblurred face pixels remain in frame {frame_index} "
                            f"of {video_path}."
                        )
                    resized_rgb = cv2.resize(
                        cropped_rgb,
                        (width, height),
                        interpolation=cv2.INTER_AREA,
                    ).astype(np.float32)
                    resized_mask = previous_resized_mask.copy()
                else:
                    cropped_mask = valid_mask[y_start:y_end, x_start:x_end]
                    resized_rgb, resized_mask = self._resize_valid_crop(
                        cropped_rgb, cropped_mask, width, height
                    )
                    if not np.any(resized_mask):
                        crop_height, crop_width = cropped_mask.shape
                        raise ValueError(
                            f"Resizing removed all valid face pixels in frame {frame_index} "
                            f"of {video_path}: {np.count_nonzero(cropped_mask)} valid pixels "
                            f"within a {crop_width}x{crop_height} crop "
                            f"(face={np.count_nonzero(face_mask)} pixels, "
                            f"blurred_face={np.count_nonzero((face_mask > 0) & (blur_mask > 0))}, "
                            f"output={width}x{height})."
                        )
                previous_resized_mask = resized_mask.copy()
                if region_mode == "POLYGON":
                    yield np.concatenate((
                        resized_rgb,
                        (resized_mask > 0).astype(np.float32)[..., np.newaxis],
                    ), axis=-1)
                else:
                    yield resized_rgb
                frame_index += 1
        finally:
            capture.release()

        if frame_index != annotations["frame_count"]:
            raise ValueError(
                f"Video {video_path} has {frame_index} decoded frames, but its HDF5 "
                f"annotations contain {annotations['frame_count']}."
            )

    def preprocess(self, frames, bvps, config_preprocess):
        """Normalize and chunk already-cropped RGB frames and their validity masks."""
        if frames.ndim != 4 or frames.shape[-1] not in (3, 4):
            raise ValueError(
                "ISeeYou preprocessing expects cropped RGB frames with an optional "
                "validity mask."
            )

        signal_frames = frames[..., :3]
        region_mask = frames[..., 3:4] if frames.shape[-1] == 4 else None
        data = []
        for data_type in config_preprocess.DATA_TYPE:
            frame_copy = signal_frames.copy()
            if data_type == "Raw":
                data.append(frame_copy)
            elif data_type == "DiffNormalized":
                data.append(BaseLoader.diff_normalize_data(frame_copy))
            elif data_type == "Standardized":
                data.append(BaseLoader.standardized_data(frame_copy))
            else:
                raise ValueError(f"Unsupported data type: {data_type}")
        data = np.concatenate(data, axis=-1)
        if region_mask is not None:
            data = np.concatenate((data, region_mask), axis=-1)

        if bvps is not None:
            if config_preprocess.LABEL_TYPE == "Raw":
                pass
            elif config_preprocess.LABEL_TYPE == "DiffNormalized":
                bvps = BaseLoader.diff_normalize_label(bvps)
            elif config_preprocess.LABEL_TYPE == "Standardized":
                bvps = BaseLoader.standardized_label(bvps)
            else:
                raise ValueError(f"Unsupported label type: {config_preprocess.LABEL_TYPE}")

        if config_preprocess.DO_CHUNK:
            return self.chunk(data, bvps, config_preprocess.CHUNK_LENGTH)
        return np.array([data]), np.array([bvps]) if bvps is not None else None

    @staticmethod
    def read_wave(bvp_file):
        """Read a ground-truth BVP signal."""
        with open(bvp_file, "r") as file:
            first_line = file.readline()
        return np.asarray([float(value) for value in first_line.split()])
