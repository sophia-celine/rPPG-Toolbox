
import glob
import os
import re
from multiprocessing import Pool, Process, Value, Array, Manager

import cv2
import numpy as np
from dataset.data_loader.BaseLoader import BaseLoader
from tqdm import tqdm


class testLoader(BaseLoader):
    """The data loader for the test dataset."""

    def __init__(
        self,
        name,
        data_path,
        config_data,
        device=None,
        evaluation_enabled=True,
    ):
        """Initializes an test dataloader.
            Args:
                data_path(str): path of a folder which stores raw video and bvp data.
                e.g. data_path should be "RawData" for below dataset structure:
                -----------------
                     RawData/
                     |   |-- subject1/
                     |       |-- vid.avi
                     |       |-- ground_truth.txt
                     |   |-- subject2/
                     |       |-- vid.avi
                     |       |-- ground_truth.txt
                     |...
                     |   |-- subjectn/
                     |       |-- vid.avi
                     |       |-- ground_truth.txt
                -----------------
                name(string): name of the dataloader.
                config_data(CfgNode): data settings(ref:config.py).
        """
        self.evaluation_enabled = evaluation_enabled
        if os.path.isdir(data_path):
            missing_labels = []
            for data_dir in self.get_raw_data(data_path):
                ground_truth_path = os.path.join(
                    data_dir["path"], "ground_truth.txt"
                )
                if self.evaluation_enabled and not os.path.isfile(ground_truth_path):
                    missing_labels.append(ground_truth_path)
            if missing_labels:
                raise FileNotFoundError(
                    "INFERENCE.EVAL=True requires a real ground_truth.txt for every "
                    f"test recording. Missing: {', '.join(missing_labels)}"
                )

        super().__init__(name, data_path, config_data, device)
        raw_data_dirs = getattr(self, "raw_data_dirs", None)
        if raw_data_dirs is None and os.path.isdir(data_path):
            raw_data_dirs = self.get_raw_data(data_path)
        if raw_data_dirs is None:
            raw_data_dirs = []
        self.source_video_paths = {}
        for data_dir in raw_data_dirs:
            avi_files = [
                os.path.join(data_dir["path"], file_name)
                for file_name in os.listdir(data_dir["path"])
                if file_name.lower().endswith(".avi")
                and os.path.isfile(os.path.join(data_dir["path"], file_name))
            ]
            try:
                self.source_video_paths[data_dir["index"]] = self._select_avi_video(
                    data_dir["path"], avi_files
                )
            except ValueError:
                continue

    @staticmethod
    def _select_avi_video(directory, avi_files):
        if not avi_files:
            raise ValueError(f"No AVI video found in directory: {directory}")

        avi_files = sorted(avi_files)
        if len(avi_files) == 1:
            return avi_files[0]

        l_videos = [
            video_path
            for video_path in avi_files
            if os.path.basename(video_path).startswith("L")
        ]
        if len(l_videos) == 1:
            return l_videos[0]
        if len(l_videos) > 1:
            raise ValueError(
                f"Multiple AVI videos starting with 'L' found in directory: {directory}\n"
                f"Matching videos: {l_videos}"
            )
        raise ValueError(
            f"Multiple AVI videos found in directory: {directory}\n"
            f"Videos found: {avi_files}"
        )

    def get_raw_data(self, data_path, suffix=None):
        """Returns data directories under the path (For ICU dataset)."""

        data_dirs = [
            os.path.join(data_path, name)
            for name in os.listdir(data_path)
            if os.path.isdir(os.path.join(data_path, name))
            and (suffix is None or name.endswith(suffix))
        ]

        if not data_dirs:
            raise ValueError(self.dataset_name + " data paths empty!")

        dirs = [
            {"index": os.path.basename(data_dir), "path": data_dir}
            for data_dir in data_dirs
        ]

        return dirs

    def split_raw_data(self, data_dirs, begin, end):
        """Returns a subset of data dirs, split with begin and end values."""
        if begin == 0 and end == 1:  # return the full directory if begin == 0 and end == 1
            return data_dirs

        file_num = len(data_dirs)
        choose_range = range(int(begin * file_num), int(end * file_num))
        data_dirs_new = []

        for i in choose_range:
            data_dirs_new.append(data_dirs[i])

        return data_dirs_new

    def __getitem__(self, index):
        data, label, filename, chunk_id = super().__getitem__(
            index, include_label=self.evaluation_enabled
        )
        source_video_path = self.source_video_paths.get(filename, "")
        if not self.evaluation_enabled:
            return data, filename, chunk_id, source_video_path
        return data, label, filename, chunk_id, source_video_path

    def preprocess_dataset_subprocess(self, data_dirs, config_preprocess, i, file_list_dict):
        """ invoked by preprocess_dataset for multi_process."""
        try:
            filename = os.path.split(data_dirs[i]['path'])[-1]
            saved_filename = data_dirs[i]['index']

            # Find AVI video
            avi_files = [
                os.path.join(data_dirs[i]['path'], file)
                for file in os.listdir(data_dirs[i]['path'])
                if file.lower().endswith('.avi')
                and os.path.isfile(os.path.join(data_dirs[i]['path'], file))
            ]

            if len(avi_files) == 0:
                raise ValueError(
                    f"No AVI video found in directory: {data_dirs[i]['path']}"
                )
            video_path = self._select_avi_video(
                data_dirs[i]['path'], avi_files
            )

            # Read Frames
            if 'None' in config_preprocess.DATA_AUG:
                # Utilize dataset-specific function to read video
                frames = self.read_video(
                    video_path)
            elif 'Motion' in config_preprocess.DATA_AUG:
                # Utilize general function to read video in .npy format
                frames = self.read_npy_video(
                    glob.glob(os.path.join(data_dirs[i]['path'],'*.npy')))
            else:
                raise ValueError(f'Unsupported DATA_AUG specified for {self.dataset_name} dataset! Received {config_preprocess.DATA_AUG}.')

            # Read Labels only when evaluation is enabled.
            bvps = None
            if self.evaluation_enabled:
                ground_truth_path = os.path.join(
                    data_dirs[i]['path'], "ground_truth.txt"
                )
                if not os.path.isfile(ground_truth_path):
                    raise FileNotFoundError(
                        "INFERENCE.EVAL=True requires a real ground_truth.txt "
                        f"for {data_dirs[i]['path']}."
                    )
                bvps = self.read_wave(ground_truth_path)

                # Common fix: ensure label length matches frame count before chunking
                if len(bvps) != frames.shape[0]:
                    bvps = BaseLoader.resample_ppg(bvps, frames.shape[0])
                
            frames, bvps_clips = self.preprocess(frames, bvps, config_preprocess)
            input_name_list, label_name_list = self.save_multi_process(frames, bvps_clips, saved_filename)
            file_list_dict[i] = input_name_list
            print(f"Successfully finished processing {saved_filename}")

        except Exception as e:
            print(f"\n[ERROR] Subprocess {i} failed for {data_dirs[i]['path']}: {e}")
            import traceback
            traceback.print_exc()

    @staticmethod
    def read_video(video_file):
        """Reads a video file, returns frames(T, H, W, 3) """
        VidObj = cv2.VideoCapture(video_file)
        total_frames = int(VidObj.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_width = int(VidObj.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(VidObj.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = 0.25
        width = int(orig_width*scale)
        height = int(orig_height*scale)
        print(f"Reading {video_file}: {total_frames} frames. Resizing from {orig_width}x{orig_height} to {width}x{height}")
        
        VidObj.set(cv2.CAP_PROP_POS_MSEC, 0)

        # Optimization: Pre-allocate array to prevent OOM crash during conversion
        if total_frames > 0:
            frames = np.zeros((total_frames, height, width, 3), dtype=np.uint8)
            for i in range(total_frames):
                success, frame = VidObj.read()
                if not success:
                    frames = frames[:i] # Truncate if codec lied about frame count
                    break
                resized_frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                frames[i] = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        else:
            # Fallback if frame count is unknown
            frames_list = []
            while True:
                success, frame = VidObj.read()
                if not success: break
                resized_frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
                frames_list.append(cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB))
            frames = np.asarray(frames_list)

        VidObj.release()
        print(f'Finished reading video. Array shape: {frames.shape}')
        return frames

    @staticmethod
    def read_wave(bvp_file):
        """Reads a bvp signal file."""
        with open(bvp_file, "r") as f:
            str1 = f.read()
            str1 = str1.split("\n")
            bvp = [float(x) for x in str1[0].split()]
        return np.asarray(bvp)
