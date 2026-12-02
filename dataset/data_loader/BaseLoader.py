"""The Base Class for data-loading.

Provides a pytorch-style data-loader for end-to-end training pipelines.
Extend the class to support specific datasets.
Dataset already supported: UBFC-rPPG, PURE, SCAMPS, BP4D+, and UBFC-PHYS.

"""
import csv
import glob
import os
import re
from math import ceil
from scipy import signal
from scipy import sparse
from unsupervised_methods.methods import POS_WANG
from unsupervised_methods import utils
import math
import multiprocessing as mp

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

class BaseLoader(Dataset):
    """The base class for data loading based on pytorch Dataset.

    The dataloader supports both providing data for pytorch training and common data-preprocessing methods,
    including reading files, resizing each frame, chunking, and video-signal synchronization.
    """

    @staticmethod
    def add_data_loader_args(parser):
        """Adds arguments to parser for training process"""
        parser.add_argument(
            "--cached_path", default=None, type=str)
        parser.add_argument(
            "--preprocess", default=None, action='store_true')
        return parser

    def __init__(self, dataset_name, raw_data_path, config_data, device=None):
        """Inits dataloader with lists of files.

        Args:
            dataset_name(str): name of the dataloader.
            raw_data_path(string): path to the folder containing all data.
            config_data(CfgNode): data settings(ref:config.py).
        """
        self.inputs = list()
        self.labels = list()
        self.dataset_name = dataset_name
        self.raw_data_path = raw_data_path
        self.cached_path = config_data.CACHED_PATH
        self.file_list_path = config_data.FILE_LIST_PATH
        self.preprocessed_data_len = 0
        self.data_format = config_data.DATA_FORMAT
        self.do_preprocess = config_data.DO_PREPROCESS
        self.config_data = config_data
        self.device = device

        if self.do_preprocess:
            if 'Y5F' in self.config_data.PREPROCESS.CROP_FACE.BACKEND:
                self.Y5FObj = None

        assert (config_data.BEGIN < config_data.END)
        assert (config_data.BEGIN > 0 or config_data.BEGIN == 0)
        assert (config_data.END < 1 or config_data.END == 1)
        if config_data.DO_PREPROCESS:
            self.raw_data_dirs = self.get_raw_data(self.raw_data_path)
            self.preprocess_dataset(self.raw_data_dirs, config_data.PREPROCESS, config_data.BEGIN, config_data.END)
        else:
            if not os.path.exists(self.cached_path):
                print('CACHED_PATH:', self.cached_path)
                raise ValueError(self.dataset_name,
                                 'Please set DO_PREPROCESS to True. Preprocessed directory does not exist!')
            if not os.path.exists(self.file_list_path):
                print('File list does not exist... generating now...')
                self.raw_data_dirs = self.get_raw_data(self.raw_data_path)
                self.build_file_list_retroactive(self.raw_data_dirs, config_data.BEGIN, config_data.END)
                print('File list generated.', end='\n\n')

            self.load_preprocessed_data()
        print('Cached Data Path', self.cached_path, end='\n\n')
        print('File List Path', self.file_list_path)
        print(f" {self.dataset_name} Preprocessed Dataset Length: {self.preprocessed_data_len}", end='\n\n')

    def __len__(self):
        """Returns the length of the dataset."""
        return len(self.inputs)

    def __getitem__(self, index, include_label=True):
        """Return a video clip and, optionally, its corresponding signal label."""
        data = np.load(self.inputs[index])
        label = np.load(self.labels[index]) if include_label else None
        if self.data_format == 'NDCHW':
            data = np.transpose(data, (0, 3, 1, 2))
        elif self.data_format == 'NCDHW':
            data = np.transpose(data, (3, 0, 1, 2))
        elif self.data_format == 'NDHWC':
            pass
        else:
            raise ValueError('Unsupported Data Format!')
        data = np.float32(data)
        if label is not None:
            label = np.float32(label)
        # item_path is the location of a specific clip in a preprocessing output folder
        # For example, an item path could be /home/data/PURE_SizeW72_...unsupervised/501_input0.npy
        item_path = self.inputs[index]
        # item_path_filename is simply the filename of the specific clip
        # For example, the preceding item_path's filename would be 501_input0.npy
        item_path_filename = item_path.split(os.sep)[-1]
        # split_idx represents the point in the previous filename where we want to split the string 
        # in order to retrieve a more precise filename (e.g., 501) preceding the chunk (e.g., input0)
        split_idx = item_path_filename.rindex('_')
        # Following the previous comments, the filename for example would be 501
        filename = item_path_filename[:split_idx]
        # chunk_id is the extracted, numeric chunk identifier. Following the previous comments, 
        # the chunk_id for example would be 0
        chunk_id = item_path_filename[split_idx + 6:].split('.')[0]
        return data, label, filename, chunk_id

    def get_raw_data(self, raw_data_path):
        """Returns raw data directories under the path.

        Args:
            raw_data_path(str): a list of video_files.
        """
        raise Exception("'get_raw_data' Not Implemented")

    def split_raw_data(self, data_dirs, begin, end):
        """Returns a subset of data dirs, split with begin and end values, 
        and ensures no overlapping subjects between splits.

        Args:
            data_dirs(List[str]): a list of video_files.
            begin(float): index of begining during train/val split.
            end(float): index of ending during train/val split.
        """
        raise Exception("'split_raw_data' Not Implemented")

    def read_npy_video(self, video_file):
        """Reads a video file in the numpy format (.npy), returns frames(T,H,W,3)"""
        frames = np.load(video_file[0])
        if np.issubdtype(frames.dtype, np.integer) and np.min(frames) >= 0 and np.max(frames) <= 255:
            processed_frames = [frame.astype(np.uint8)[..., :3] for frame in frames]
        elif np.issubdtype(frames.dtype, np.floating) and np.min(frames) >= 0.0 and np.max(frames) <= 1.0:
            processed_frames = [(np.round(frame * 255)).astype(np.uint8)[..., :3] for frame in frames]
        else:
            raise Exception(f'Loaded frames are of an incorrect type or range of values! '\
            + f'Received frames of type {frames.dtype} and range {np.min(frames)} to {np.max(frames)}.')
        return np.asarray(processed_frames)

    def generate_pos_psuedo_labels(self, frames, fs=30):
        """Generated POS-based PPG Psuedo Labels For Training

        Args:
            frames(List[array]): a video frames.
            fs(int or float): Sampling rate of video
        Returns:
            env_norm_bvp: Hilbert envlope normalized POS PPG signal, filtered are HR frequency
        """

        # generate POS PPG signal
        WinSec = 1.6
        RGB = POS_WANG._process_video(frames)
        N = RGB.shape[0]
        H = np.zeros((1, N))
        l = math.ceil(WinSec * fs)

        for n in range(N):
            m = n - l
            if m >= 0:
                Cn = np.true_divide(RGB[m:n, :], np.mean(RGB[m:n, :], axis=0))
                Cn = np.asmatrix(Cn).H
                S = np.matmul(np.array([[0, 1, -1], [-2, 1, 1]]), Cn)
                h = S[0, :] + (np.std(S[0, :]) / np.std(S[1, :])) * S[1, :]
                mean_h = np.mean(h)
                for temp in range(h.shape[1]):
                    h[0, temp] = h[0, temp] - mean_h
                H[0, m:n] = H[0, m:n] + (h[0])

        bvp = H
        bvp = utils.detrend(np.asmatrix(bvp).H, 100)
        bvp = np.asarray(np.transpose(bvp))[0]

        # filter POS PPG w/ 2nd order butterworth filter (around HR freq)
        # min freq of 0.7Hz was experimentally found to work better than 0.75Hz
        # min_freq = 0.70
        # max_freq = 3
        # b, a = signal.butter(2, [(min_freq) / fs * 2, (max_freq) / fs * 2], btype='bandpass')
        # pos_bvp = signal.filtfilt(b, a, bvp.astype(np.double))
        pos_bvp = bvp

        # apply hilbert normalization to normalize PPG amplitude
        analytic_signal = signal.hilbert(pos_bvp) 
        amplitude_envelope = np.abs(analytic_signal) # derive envelope signal
        env_norm_bvp = pos_bvp/amplitude_envelope # normalize by env

        return np.array(env_norm_bvp) # return POS psuedo labels
    
    def preprocess_dataset(self, data_dirs, config_preprocess, begin, end):
        """Parses and preprocesses all the raw data based on split.

        Args:
            data_dirs(List[str]): a list of video_files.
            config_preprocess(CfgNode): preprocessing settings(ref:config.py).
            begin(float): index of begining during train/val split.
            end(float): index of ending during train/val split.
        """
        print('data dirs', data_dirs)
        data_dirs_split = self.split_raw_data(data_dirs, begin, end)  # partition dataset 
        print('data dirs splt', data_dirs_split)
        # send data directories to be processed
        file_list_dict = self.multi_process_manager(data_dirs_split, config_preprocess) 
        print('calling build file list', file_list_dict)
        self.build_file_list(file_list_dict)  # build file list
        self.load_preprocessed_data()  # load all data and corresponding labels (sorted for consistency)
        print("Total Number of raw files preprocessed:", len(data_dirs_split), end='\n\n')

    def preprocess(self, frames, bvps, config_preprocess):
        """Preprocesses a pair of data.

        Args:
            frames(np.array): Frames in a video.
            bvps(np.array or None): Blood volume pulse labels, if available.
            config_preprocess(CfgNode): preprocessing settings(ref:config.py).
        Returns:
            frame_clips(np.array): processed video data by frames
            bvps_clips(np.array or None): processed bvp (ppg) labels by frames
        """
        # resize frames and crop for face region
        frames = self.crop_face_resize(
            frames,
            config_preprocess.CROP_FACE.DO_CROP_FACE,
            config_preprocess.CROP_FACE.BACKEND,
            config_preprocess.CROP_FACE.USE_LARGE_FACE_BOX,
            config_preprocess.CROP_FACE.LARGE_BOX_COEF,
            config_preprocess.CROP_FACE.DETECTION.DO_DYNAMIC_DETECTION,
            config_preprocess.CROP_FACE.DETECTION.DYNAMIC_DETECTION_FREQUENCY,
            config_preprocess.CROP_FACE.DETECTION.USE_MEDIAN_FACE_BOX,
            config_preprocess.RESIZE.W,
            config_preprocess.RESIZE.H,
            config_preprocess.CROP_FACE.REGION.MODE)
        polygon_mode = config_preprocess.CROP_FACE.REGION.MODE.upper() == 'POLYGON'
        region_mask = frames[..., 3:] if polygon_mode else None
        signal_frames = frames[..., :3] if polygon_mode else frames

        # Check data transformation type
        data = list()  # Video data
        for data_type in config_preprocess.DATA_TYPE:
            f_c = signal_frames.copy()
            if data_type == "Raw":
                data.append(f_c)
            elif data_type == "DiffNormalized":
                data.append(BaseLoader.diff_normalize_data(f_c))
            elif data_type == "Standardized":
                data.append(BaseLoader.standardized_data(f_c))
            else:
                raise ValueError("Unsupported data type!")
        data = np.concatenate(data, axis=-1)  # concatenate all channels
        if region_mask is not None:
            data = np.concatenate((data, region_mask.astype(np.float32)), axis=-1)
        if bvps is not None:
            if config_preprocess.LABEL_TYPE == "Raw":
                pass
            elif config_preprocess.LABEL_TYPE == "DiffNormalized":
                bvps = BaseLoader.diff_normalize_label(bvps)
            elif config_preprocess.LABEL_TYPE == "Standardized":
                bvps = BaseLoader.standardized_label(bvps)
            else:
                raise ValueError("Unsupported label type!")

        if config_preprocess.DO_CHUNK:  # chunk data into snippets
            frames_clips, bvps_clips = self.chunk(
                data, bvps, config_preprocess.CHUNK_LENGTH)
        else:
            frames_clips = np.array([data])
            bvps_clips = np.array([bvps]) if bvps is not None else None

        return frames_clips, bvps_clips

    def _get_mediapipe_detector(self):
        if not hasattr(self, 'MPObj') or self.MPObj is None:
            try:
                import mediapipe as mp
                from mediapipe.tasks import python
                from mediapipe.tasks.python import vision
            except ImportError as error:
                raise ImportError(
                    "MediaPipe Face Landmarker requires the 'mediapipe' package "
                    "with the Tasks API. Install it with 'pip install mediapipe'."
                ) from error

            mp_config = self.config_data.PREPROCESS.CROP_FACE.MEDIAPIPE
            model_path = os.path.expanduser(mp_config.MODEL_PATH)
            if not os.path.isfile(model_path):
                raise FileNotFoundError(
                    "MediaPipe Face Landmarker model was not found at "
                    f"'{model_path}'. Download a compatible face_landmarker.task "
                    "file and set CROP_FACE.MEDIAPIPE.MODEL_PATH to its path."
                )

            self.MPModule = mp
            self.MPVision = vision
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                num_faces=mp_config.MAX_NUM_FACES,
                min_face_detection_confidence=mp_config.MIN_DETECTION_CONFIDENCE,
                min_face_presence_confidence=mp_config.MIN_FACE_PRESENCE_CONFIDENCE,
                min_tracking_confidence=mp_config.MIN_TRACKING_CONFIDENCE,
            )
            self.MPObj = vision.FaceLandmarker.create_from_options(options)
        return self.MPObj

    def _mediapipe_face_detection(self, frame, last_detection):
        detector = self._get_mediapipe_detector()
        mp = self.MPModule
        region_config = self.config_data.PREPROCESS.CROP_FACE.REGION
        frame_height, frame_width = frame.shape[:2]
        frame_rgb = frame[:, :, :3].astype(np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect(mp_image)
        if not result.face_landmarks:
            print('No face detected in the frame.')
            if last_detection:
                last_face_region, last_mask = last_detection
                if last_mask is not None:
                    print('Using last mediapipe detection')
                    return last_face_region, last_mask
            else:
                # cv2.imshow("Frame", frame)
                # cv2.waitKey(0)
                # cv2.destroyAllWindows()
                np.save("/tmp/frame_pipeline.npy", frame[:, :, :3])
                raise Exception('No face detected, no last detection')
                # return [0, 0, frame_width, frame_height], None

        mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
        for face_landmarks in result.face_landmarks:
            normalized_landmarks = np.asarray(
                [[landmark.x, landmark.y] for landmark in face_landmarks],
                dtype=np.float32,
            )
            self._draw_mediapipe_face_mask(mask, normalized_landmarks, region_config)

        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return [0, 0, frame_width, frame_height], None
        return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)], mask

    @staticmethod
    def _draw_mediapipe_face_mask(mask, normalized_landmarks, region_config):
        frame_height, frame_width = mask.shape
        normalized_landmarks = np.asarray(normalized_landmarks)
        if normalized_landmarks.ndim != 2 or normalized_landmarks.shape[1] < 2:
            raise ValueError(
                "MediaPipe landmarks must have shape (landmark_count, 2 or more)."
            )

        points = np.column_stack((
            np.clip(normalized_landmarks[:, 0] * frame_width, 0, frame_width - 1),
            np.clip(normalized_landmarks[:, 1] * frame_height, 0, frame_height - 1),
        )).astype(np.int32)
        face_oval_indices = np.asarray([
            10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
            397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
            172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
        ], dtype=np.int32)
        left_eye_indices = np.asarray([
            263, 249, 390, 373, 374, 380, 381, 382, 359, 466, 388, 387,
            386, 385, 384, 398,
        ], dtype=np.int32)
        right_eye_indices = np.asarray([
            33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160,
            159, 158, 157, 173,
        ], dtype=np.int32)
        lip_indices = np.asarray([
            61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308,
            324, 318, 402, 317, 14, 87, 178, 88, 95, 78,
        ], dtype=np.int32)

        if points.shape[0] <= max(
            face_oval_indices.max(), left_eye_indices.max(),
            right_eye_indices.max(), lip_indices.max()
        ):
            raise ValueError("Not enough landmarks to construct a MediaPipe face mask.")

        cv2.fillConvexPoly(mask, cv2.convexHull(points[face_oval_indices]), 1)
        if region_config.EXCLUDE_EYES:
            for indices in (left_eye_indices, right_eye_indices):
                cv2.fillConvexPoly(mask, cv2.convexHull(points[indices]), 0)
        if region_config.EXCLUDE_MOUTH:
            cv2.fillConvexPoly(mask, cv2.convexHull(points[lip_indices]), 0)
        return mask

    def face_detection(self, frame, backend, last_detection, use_larger_box=False, larger_box_coef=1.0,
                       return_polygon=False):
        """Face detection on a single frame.

        Args:
            frame(np.array): a single frame.
            backend(str): backend to utilize for face detection.
            use_larger_box(bool): whether to use a larger bounding box on face detection.
            larger_box_coef(float): Coef. of larger box.
            last_detection: coordinates of the last face detection
        Returns:
            face_box_coor(List[int]): coordinates of face bounding box.
        """
        face_mask = None
        if backend == "HC":
            # Use OpenCV's Haar Cascade algorithm implementation for face detection
            # This should only utilize the CPU
            detector = cv2.CascadeClassifier(
            './dataset/haarcascade_frontalface_default.xml')

            # Computed face_zone(s) are in the form [x_coord, y_coord, width, height]
            # (x,y) corresponds to the top-left corner of the zone to define using
            # the computed width and height.
            face_zone = detector.detectMultiScale(frame[:, :, :3].astype(np.uint8))

            if len(face_zone) < 1:
                print("ERROR: No Face Detected")
                if last_detection:
                    face_box_coor = last_detection
                    print("Using last face detection")
                else:
                    face_box_coor = [0, 0, frame.shape[1], frame.shape[0]]
                    raise Exception("No face detected")
            elif len(face_zone) >= 2:
                # Find the index of the largest face zone
                # The face zones are boxes, so the width and height are the same
                max_width_index = np.argmax(face_zone[:, 2])  # Index of maximum width
                face_box_coor = face_zone[max_width_index]
                print("Warning: More than one faces are detected. Only cropping the biggest one.")
            else:
                face_box_coor = face_zone[0]     
        elif "Y5F" in backend:
            # Use a YOLO5Face trained on WiderFace dataset
            # This utilizes both the CPU and GPU
            if not hasattr(self, 'Y5FObj') or self.Y5FObj is None:
                from dataset.data_loader.face_detector.YOLO5Face import YOLO5Face
                # lazy-load the model in the subprocess
                self.Y5FObj = YOLO5Face(self.config_data.PREPROCESS.CROP_FACE.BACKEND, self.device)

            res = self.Y5FObj.detect_face(frame[:, :, :3].astype(np.uint8))

            if res != None:
                x_min, y_min, x_max, y_max = res

                # Convert to this toolbox's expected format
                # Expected format: [x_coord, y_coord, width, height]
                x = x_min
                y = y_min
                width = x_max - x_min
                height = y_max - y_min

                # Find the center of the face zone
                center_x = x + width // 2
                center_y = y + height // 2

                # Determine the size of the square (use the maximum of width and height)
                square_size = max(width, height)

                # Calculate the new coordinates for a square face zone
                new_x = center_x - (square_size // 2)
                new_y = center_y - (square_size // 2)
                face_box_coor = [new_x, new_y, square_size, square_size]
                # face_crop = frame[y_min:y_max, x_min:x_max]
                # cv2.imshow("Face", face_crop)
                # cv2.waitKey(0)
                # cv2.destroyAllWindows()

            else:
                print("ERROR: No Face Detected")
                if last_detection:
                    face_box_coor = last_detection
                    print("Using last face detection")
                else:
                    face_box_coor = [0, 0, frame.shape[1], frame.shape[0]]
                    cv2.imshow("Frame", frame)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                    raise Exception("No face detected")
        elif backend.upper() in ("MP", "MEDIAPIPE"):
            face_box_coor, face_mask = self._mediapipe_face_detection(frame, last_detection)
        else:
            raise ValueError("Unsupported face detection backend!")

        if use_larger_box:
            face_box_coor[0] = max(0, face_box_coor[0] - (larger_box_coef - 1.0) / 2 * face_box_coor[2])
            face_box_coor[1] = max(0, face_box_coor[1] - (larger_box_coef - 1.0) / 2 * face_box_coor[3])
            face_box_coor[2] = larger_box_coef * face_box_coor[2]
            face_box_coor[3] = larger_box_coef * face_box_coor[3]
        face_box_coor = [int(round(value)) for value in face_box_coor]
        if return_polygon:
            return face_box_coor, face_mask
        return face_box_coor

    def crop_face_resize(self, frames, use_face_detection, backend, use_larger_box, larger_box_coef, use_dynamic_detection,
                         detection_freq, use_median_box, width, height, region_mode='RECTANGLE'):
        """Crop face and resize frames.

        Args:
            frames(np.array): Video frames.
            use_dynamic_detection(bool): If False, all the frames use the first frame's bouding box to crop the faces
                                         and resizing.
                                         If True, it performs face detection every "detection_freq" frames.
            detection_freq(int): The frequency of dynamic face detection e.g., every detection_freq frames.
            width(int): Target width for resizing.
            height(int): Target height for resizing.
            use_larger_box(bool): Whether enlarge the detected bouding box from face detection.
            use_face_detection(bool):  Whether crop the face.
            larger_box_coef(float): the coefficient of the larger region(height and weight),
                                the middle point of the detected region will stay still during the process of enlarging.
        Returns:
            resized_frames(list[np.array(float)]): Resized and cropped frames
        """
        save_video_roi = True
        region_mode = region_mode.upper()
        if region_mode not in ('RECTANGLE', 'POLYGON'):
            raise ValueError("Unsupported region mode. Use 'RECTANGLE' or 'POLYGON'.")
        polygon_mode = region_mode == 'POLYGON'
        if polygon_mode and backend.upper() not in ('MP', 'MEDIAPIPE'):
            raise ValueError("POLYGON mode currently requires the MediaPipe backend.")
        if polygon_mode and self.config_data.PREPROCESS.CROP_FACE.REGION.SOURCE.upper() != 'MEDIAPIPE_FACE':
            raise ValueError(
                "Unsupported polygon source. Currently only 'MEDIAPIPE_FACE' is implemented."
            )

        # Face Cropping
        if use_dynamic_detection:
            num_dynamic_det = ceil(frames.shape[0] / detection_freq)
        else:
            num_dynamic_det = 1
        face_region_all = []
        face_mask_all = []
        # Perform face detection by num_dynamic_det" times.
        last_detection = None
        for idx in range(num_dynamic_det):
            if use_face_detection:
                detection = self.face_detection(
                    frames[detection_freq * idx], backend, last_detection, use_larger_box, larger_box_coef,
                    return_polygon=polygon_mode)
                last_detection = detection
                if polygon_mode:
                    face_region, face_mask = detection
                    face_region_all.append(face_region)
                    face_mask_all.append(face_mask)
                else:
                    face_region_all.append(detection)
            else:
                face_region_all.append([0, 0, frames.shape[1], frames.shape[2]])
                face_mask_all.append(np.ones(frames.shape[1:3], dtype=np.uint8) if polygon_mode else None)
        face_region_all = np.asarray(face_region_all, dtype='int')
        if use_median_box:
            # Generate a median bounding box based on all detected face regions
            face_region_median = np.median(face_region_all, axis=0).astype('int')

        # Frame Resizing
        total_frames, _, _, channels = frames.shape
        output_channels = channels + 1 if polygon_mode else channels
        resized_frames = np.zeros((total_frames, height, width, output_channels), dtype=np.float32)
        for i in range(0, total_frames):
            frame = frames[i]
            if use_dynamic_detection:  # use the (i // detection_freq)-th facial region.
                reference_index = i // detection_freq
            else:  # use the first region obtrained from the first frame.
                reference_index = 0
            if use_face_detection:
                if use_median_box and not polygon_mode:
                    face_region = face_region_median
                else:
                    face_region = face_region_all[reference_index]
                x_start = max(face_region[0], 0)
                y_start = max(face_region[1], 0)
                x_end = min(face_region[0] + face_region[2], frame.shape[1])
                y_end = min(face_region[1] + face_region[3], frame.shape[0])
                frame = frame[y_start:y_end, x_start:x_end]
                if polygon_mode:
                    mask = face_mask_all[reference_index]
                    if mask is None:
                        mask = np.ones(frame.shape[:2], dtype=np.uint8)
                    else:
                        mask = mask[y_start:y_end, x_start:x_end]
            resized_frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            if polygon_mode:
                resized_mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
                resized_frames[i, ..., :channels] = resized_frame
                resized_frames[i, ..., channels] = (resized_mask > 0).astype(np.float32)
            else:
                resized_frames[i] = resized_frame
        return resized_frames

    def chunk(self, frames, bvps, chunk_length):
        """Chunk the data into small chunks.

        Args:
            frames(np.array): video frames.
            bvps(np.array or None): blood volumne pulse labels, if available.
            chunk_length(int): the length of each chunk.
        Returns:
            frames_clips: all chunks of face cropped frames
            bvp_clips: all chunks of bvp frames
        """

        clip_num = frames.shape[0] // chunk_length
        frames_clips = [frames[i * chunk_length:(i + 1) * chunk_length] for i in range(clip_num)]
        if bvps is None:
            return np.array(frames_clips), None
        bvps_clips = [bvps[i * chunk_length:(i + 1) * chunk_length] for i in range(clip_num)]
        return np.array(frames_clips), np.array(bvps_clips)

    def save(self, frames_clips, bvps_clips, filename):
        """Save all the chunked data.

        Args:
            frames_clips(np.array): blood volumne pulse (PPG) labels.
            bvps_clips(np.array): the length of each chunk.
            filename: name the filename
        Returns:
            count: count of preprocessed data
        """

        if not os.path.exists(self.cached_path):
            os.makedirs(self.cached_path, exist_ok=True)
        count = 0
        for i in range(len(bvps_clips)):
            assert (len(self.inputs) == len(self.labels))
            input_path_name = self.cached_path + os.sep + "{0}_input{1}.npy".format(filename, str(count))
            label_path_name = self.cached_path + os.sep + "{0}_label{1}.npy".format(filename, str(count))
            self.inputs.append(input_path_name)
            self.labels.append(label_path_name)
            np.save(input_path_name, frames_clips[i])
            np.save(label_path_name, bvps_clips[i])
            count += 1
        return count

    def save_multi_process(self, frames_clips, bvps_clips, filename):
        """Save all the chunked data with multi-thread processing.

        Args:
            frames_clips(np.array): blood volumne pulse (PPG) labels.
            bvps_clips(np.array): the length of each chunk.
            filename: name the filename
        Returns:
            input_path_name_list: list of input path names
            label_path_name_list: list of label path names
        """
        if not os.path.exists(self.cached_path):
            os.makedirs(self.cached_path, exist_ok=True)
        if bvps_clips is not None and len(frames_clips) != len(bvps_clips):
            raise ValueError("The number of frame clips and label clips must match.")
        count = 0
        input_path_name_list = []
        label_path_name_list = []
        for i in range(len(frames_clips)):
            assert (len(self.inputs) == len(self.labels))
            input_path_name = self.cached_path + os.sep + "{0}_input{1}.npy".format(filename, str(count))
            input_path_name_list.append(input_path_name)
            np.save(input_path_name, frames_clips[i])
            if bvps_clips is not None:
                label_path_name = self.cached_path + os.sep + "{0}_label{1}.npy".format(filename, str(count))
                label_path_name_list.append(label_path_name)
                np.save(label_path_name, bvps_clips[i])
            count += 1
        return input_path_name_list, label_path_name_list

    def multi_process_manager(self, data_dirs, config_preprocess, multi_process_quota=1):
        """Allocate dataset preprocessing across multiple processes.

        Args:
            data_dirs(List[str]): a list of video_files.
            config_preprocess(Dict): a dictionary of preprocessing configurations
            multi_process_quota(Int): max number of sub-processes to spawn for multiprocessing
        Returns:
            file_list_dict(Dict): Dictionary containing information regarding processed data ( path names)
        """
        print('Preprocessing dataset...')
        file_num = len(data_dirs)
        print('file num', file_num)
        choose_range = range(0, file_num)
        pbar = tqdm(list(choose_range))

        # shared data resource
        manager = mp.Manager()  # multi-process manager
        file_list_dict = manager.dict()  # dictionary for all processes to store processed files
        p_list = []  # list of processes
        running_num = 0  # number of running processes

        # in range of number of files to process
        for i in choose_range:
            process_flag = True
            while process_flag:  # ensure that every i creates a process
                if running_num < multi_process_quota:  # in case of too many processes
                    # send data to be preprocessing task
                    p = mp.Process(target=self.preprocess_dataset_subprocess, 
                                args=(data_dirs,config_preprocess, i, file_list_dict))
                    p.start()
                    p_list.append(p)
                    running_num += 1
                    process_flag = False
                for p_ in p_list:
                    if not p_.is_alive():
                        p_list.remove(p_)
                        p_.join()
                        running_num -= 1
                        pbar.update(1)
        # join all processes
        for p_ in p_list:
            p_.join()
            pbar.update(1)
        pbar.close()

        print('mulit process manager', file_list_dict)

        return file_list_dict

    def build_file_list(self, file_list_dict):
        """Build a list of files used by the dataloader for the data split. Eg. list of files used for 
        train / val / test. Also saves the list to a .csv file.

        Args:
            file_list_dict(Dict): Dictionary containing information regarding processed data ( path names)
        Returns:
            None (this function does save a file-list .csv file to self.file_list_path)
        """
        file_list = []
        print('file list dict', file_list_dict)
        print(len(file_list_dict))
        # iterate through processes and add all processed file paths
        for process_num, file_paths in file_list_dict.items():
            file_list = file_list + file_paths

        if not file_list:
            if not file_list_dict:
                raise ValueError(f"Loader '{self.dataset_name}': No videos found to process. Please check if DATA_PATH is correct and BEGIN/END [{self.config_data.BEGIN}, {self.config_data.END}] covers available subjects in {self.raw_data_path}.")
            else:
                raise ValueError(f"Loader '{self.dataset_name}': Processing found no valid clips. This usually means your videos are shorter than your CHUNK_LENGTH ({self.config_data.PREPROCESS.CHUNK_LENGTH} frames). Try reducing CHUNK_LENGTH or setting DO_CHUNK to False.")

        file_list_df = pd.DataFrame(file_list, columns=['input_files'])
        os.makedirs(os.path.dirname(self.file_list_path), exist_ok=True)
        file_list_df.to_csv(self.file_list_path)  # save file list to .csv

    def build_file_list_retroactive(self, data_dirs, begin, end):
        """ If a file list has not already been generated for a specific data split build a list of files 
        used by the dataloader for the data split. Eg. list of files used for 
        train / val / test. Also saves the list to a .csv file.

        Args:
            data_dirs(List[str]): a list of video_files.
            begin(float): index of begining during train/val split.
            end(float): index of ending during train/val split.
        Returns:
            None (this function does save a file-list .csv file to self.file_list_path)
        """

        # get data split based on begin and end indices.
        data_dirs_subset = self.split_raw_data(data_dirs, begin, end)

        # generate a list of unique raw-data file names
        filename_list = []
        for i in range(len(data_dirs_subset)):
            filename_list.append(data_dirs_subset[i]['index'])
        filename_list = list(set(filename_list))  # ensure all indexes are unique

        # generate a list of all preprocessed / chunked data files
        file_list = []
        for fname in filename_list:
            processed_file_data = list(glob.glob(self.cached_path + os.sep + "{0}_input*.npy".format(fname)))
            file_list += processed_file_data

        if not file_list:
            raise ValueError(self.dataset_name,
                             'File list empty. Check preprocessed data folder exists and is not empty.')

        file_list_df = pd.DataFrame(file_list, columns=['input_files'])
        os.makedirs(os.path.dirname(self.file_list_path), exist_ok=True)
        file_list_df.to_csv(self.file_list_path)  # save file list to .csv

    def load_preprocessed_data(self):
        """ Loads the preprocessed data listed in the file list.

        Args:
            None
        Returns:
            None
        """
        file_list_path = self.file_list_path  # get list of files in
        file_list_df = pd.read_csv(file_list_path)
        inputs = file_list_df['input_files'].tolist()
        if not inputs:
            raise ValueError(self.dataset_name + ' dataset loading data error!')
        inputs = sorted(inputs)  # sort input file name list
        labels = [input_file.replace("input", "label") for input_file in inputs]
        self.inputs = inputs
        self.labels = labels
        self.preprocessed_data_len = len(inputs)

    @staticmethod
    def diff_normalize_data(data):
        """Calculate discrete difference in video data along the time-axis and nornamize by its standard deviation."""
        n, h, w, c = data.shape
        diffnormalized_len = n - 1
        diffnormalized_data = np.zeros((diffnormalized_len, h, w, c), dtype=np.float32)
        diffnormalized_data_padding = np.zeros((1, h, w, c), dtype=np.float32)
        for j in range(diffnormalized_len):
            diffnormalized_data[j, :, :, :] = (data[j + 1, :, :, :] - data[j, :, :, :]) / (
                    data[j + 1, :, :, :] + data[j, :, :, :] + 1e-7)
        diffnormalized_data = diffnormalized_data / np.std(diffnormalized_data)
        diffnormalized_data = np.append(diffnormalized_data, diffnormalized_data_padding, axis=0)
        diffnormalized_data[np.isnan(diffnormalized_data)] = 0
        return diffnormalized_data

    @staticmethod
    def diff_normalize_label(label):
        """Calculate discrete difference in labels along the time-axis and normalize by its standard deviation."""
        diff_label = np.diff(label, axis=0)
        diffnormalized_label = diff_label / np.std(diff_label)
        diffnormalized_label = np.append(diffnormalized_label, np.zeros(1), axis=0)
        diffnormalized_label[np.isnan(diffnormalized_label)] = 0
        return diffnormalized_label

    @staticmethod
    def standardized_data(data):
        """Z-score standardization for video data."""
        data = data - np.mean(data)
        data = data / np.std(data)
        data[np.isnan(data)] = 0
        return data

    @staticmethod
    def standardized_label(label):
        """Z-score standardization for label signal."""
        label = label - np.mean(label)
        label = label / np.std(label)
        label[np.isnan(label)] = 0
        return label

    @staticmethod
    def resample_ppg(input_signal, target_length):
        """Samples a PPG sequence into specific length."""
        return np.interp(
            np.linspace(
                1, input_signal.shape[0], target_length), np.linspace(
                1, input_signal.shape[0], input_signal.shape[0]), input_signal)
