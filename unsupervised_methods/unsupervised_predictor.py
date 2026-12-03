"""Unsupervised learning methods including POS, GREEN, CHROME, ICA, LGI and PBV."""
import numpy as np
import os
from evaluation.post_process import *
from unsupervised_methods.methods.CHROME_DEHAAN import *
from unsupervised_methods.methods.GREEN import *
from unsupervised_methods.methods.ICA_POH import *
from unsupervised_methods.methods.LGI import *
from unsupervised_methods.methods.PBV import *
from unsupervised_methods.methods.POS_WANG import *
from unsupervised_methods.methods.OMIT import *
from tqdm import tqdm
from evaluation.BlandAltmanPy import BlandAltman
import matplotlib.pyplot as plt

# Define all unsupervised methods for combined plotting
ALL_UNSUPERVISED_METHODS = ["POS", "CHROM", "ICA", "GREEN", "LGI", "PBV", "OMIT"]
# Determine subplot grid dimensions (e.g., 2 rows, 4 columns for 7 methods)
N_ROWS_SPECTROGRAM_PLOT = (len(ALL_UNSUPERVISED_METHODS) + 3) // 4 # Ceiling division for rows
N_COLS_SPECTROGRAM_PLOT = 4 # Fixed columns for better layout


def _prepare_unsupervised_frames(data_input, data_format, polygon_mode=False):
    """Convert loader output to (T, H, W, RGB[, mask]) for unsupervised methods."""
    if data_format == "NDHWC":
        frames = data_input
    elif data_format == "NDCHW":
        if data_input.ndim != 4:
            raise ValueError(f"NDCHW input must have shape (T,C,H,W), got {data_input.shape}.")
        frames = np.transpose(data_input, (0, 2, 3, 1))
    elif data_format == "NCDHW":
        if data_input.ndim != 4:
            raise ValueError(f"NCDHW input must have shape (C,T,H,W), got {data_input.shape}.")
        frames = np.transpose(data_input, (1, 2, 3, 0))
    else:
        raise ValueError(f"Unsupported DATA_FORMAT '{data_format}'.")

    if frames.ndim != 4 or frames.shape[-1] < 3:
        raise ValueError(
            "Unsupervised methods require (T,H,W,3) or (T,H,W,4) input; "
            f"received {frames.shape}."
        )
    if polygon_mode and frames.shape[-1] > 3:
        return np.concatenate((frames[..., :3], frames[..., -1:]), axis=-1).astype(np.float32)
    return np.asarray(frames[..., :3], dtype=np.float32)


def unsupervised_predict(config, data_loader, method_name):
    """ Model evaluation on the testing dataset."""
    if data_loader["unsupervised"] is None:
        raise ValueError("No data for unsupervised method predicting")
    print("===Unsupervised Method ( " + method_name + " ) Predicting ===")
    predict_hr_peak_all = []
    gt_hr_peak_all = []
    predict_hr_fft_all = []
    gt_hr_fft_all = []
    SNR_all = []
    MACC_all = []
    bvp_results_by_video = {}
    sbar = tqdm(data_loader["unsupervised"], ncols=80)
    for it, test_batch in enumerate(sbar):
        batch_size = test_batch[0].shape[0]
        for idx in range(batch_size):
            data_input = _prepare_unsupervised_frames(
                test_batch[0][idx].cpu().numpy(),
                config.UNSUPERVISED.DATA.DATA_FORMAT,
                config.UNSUPERVISED.DATA.PREPROCESS.CROP_FACE.REGION.MODE.upper() == "POLYGON",
            )
            if config.INFERENCE.EVAL:
                labels_input = test_batch[1][idx].cpu().numpy()
            
            bvp_signals_for_all_methods = {}
            bvp_for_current_method_arg = None # This will store the BVP for the method_name passed to the function

             # Calculate BVP for all methods for spectrogram plotting and also identify the one for metrics
            for current_method_name_iter in ALL_UNSUPERVISED_METHODS:
                BVP = None
                if current_method_name_iter == "POS":
                    BVP = POS_WANG(data_input, config.UNSUPERVISED.DATA.FS)
                elif current_method_name_iter == "CHROM":
                    BVP = CHROME_DEHAAN(data_input, config.UNSUPERVISED.DATA.FS)
                elif current_method_name_iter == "ICA":
                    BVP = ICA_POH(data_input, config.UNSUPERVISED.DATA.FS)
                elif current_method_name_iter == "GREEN":
                    BVP = GREEN(data_input)
                elif current_method_name_iter == "LGI":
                    BVP = LGI(data_input)
                elif current_method_name_iter == "PBV":
                    BVP = PBV(data_input)
                elif current_method_name_iter == "OMIT":
                    BVP = OMIT(data_input)
                else:
                    raise ValueError(f"Unsupervised method name '{current_method_name_iter}' not recognized!")
                                
                bvp_signals_for_all_methods[current_method_name_iter] = BVP

                # If this BVP corresponds to the method_name argument, store it for later metrics
                if current_method_name_iter == method_name:
                    bvp_for_current_method_arg = BVP
            
            # Check if the BVP for the specified method_name was found
            if bvp_for_current_method_arg is None:
                raise ValueError(f"BVP signal for method '{method_name}' (from function argument) was not generated. "
                                 "Ensure it's in 'ALL_UNSUPERVISED_METHODS' list.")

            # Label-free inference batches omit the label field, shifting metadata one position earlier.
            metadata_index = 2 if config.INFERENCE.EVAL else 1
            if len(test_batch) > metadata_index + 2:
                subject_name = test_batch[metadata_index][idx]
                chunk_id = test_batch[metadata_index + 1][idx]
                source_video_path = test_batch[metadata_index + 2][idx]
            else:
                subject_name = f'subject{it + 1}'
                chunk_id = '0'
                source_video_path = ''

            if source_video_path:
                video_name = os.path.splitext(os.path.basename(source_video_path))[0]
                video_key = os.path.normcase(os.path.abspath(source_video_path))
            else:
                video_name = str(subject_name)
                video_key = video_name
            bvp_results_by_video.setdefault(video_key, {
                "video_name": video_name,
                "chunks": [],
            })["chunks"].append((str(chunk_id), bvp_for_current_method_arg))

            if config.INFERENCE.EVAL:
                video_frame_size = data_input.shape[0]
                print(f"Video frame size: {video_frame_size}, Window frame size: {config.INFERENCE.EVALUATION_WINDOW.WINDOW_SIZE * config.UNSUPERVISED.DATA.FS}")
                if config.INFERENCE.EVALUATION_WINDOW.USE_SMALLER_WINDOW:
                    window_frame_size = config.INFERENCE.EVALUATION_WINDOW.WINDOW_SIZE * config.UNSUPERVISED.DATA.FS
                    print(f"Using smaller window size: {window_frame_size}")
                    if window_frame_size > video_frame_size:
                        window_frame_size = video_frame_size
                else:
                    window_frame_size = video_frame_size

                for i in range(0, len(BVP), window_frame_size):
                    BVP_window = bvp_for_current_method_arg[i:i+window_frame_size]
                    label_window = labels_input[i:i+window_frame_size]

                    if len(BVP_window) < 9:
                        print(f"Window frame size of {len(BVP_window)} is smaller than minimum pad length of 9. Window ignored!")
                        continue

                    if config.INFERENCE.EVALUATION_METHOD == "peak detection":
                        gt_hr, pre_hr, SNR, macc = calculate_metric_per_video(BVP_window, label_window, diff_flag=False,
                                                                        fs=config.UNSUPERVISED.DATA.FS, hr_method='Peak')
                        gt_hr_peak_all.append(gt_hr)
                        predict_hr_peak_all.append(pre_hr)
                        SNR_all.append(SNR)
                        MACC_all.append(macc)
                    elif config.INFERENCE.EVALUATION_METHOD == "FFT":
                        gt_fft_hr, pre_fft_hr, SNR, macc = calculate_metric_per_video(BVP_window, label_window, diff_flag=False,
                                                                        fs=config.UNSUPERVISED.DATA.FS, hr_method='FFT')
                        gt_hr_fft_all.append(gt_fft_hr)
                        predict_hr_fft_all.append(pre_fft_hr)
                        SNR_all.append(SNR)
                        MACC_all.append(macc)
                    else:
                        raise ValueError("Inference evaluation method name wrong!")
        print("Used Unsupervised Method: " + method_name)

    results_root = config.UNSUPERVISED.DATA.RESULTS_PATH
    if not results_root:
        raise ValueError("UNSUPERVISED.DATA.RESULTS_PATH must not be empty.")
    def chunk_order(item):
        chunk_id = item[0]
        try:
            return 0, int(chunk_id)
        except ValueError:
            return 1, chunk_id

    for video_result in bvp_results_by_video.values():
        ordered_chunks = sorted(video_result["chunks"], key=chunk_order)
        bvp_signal = np.concatenate([signal for _, signal in ordered_chunks])
        video_name = video_result["video_name"]
        results_folder = os.path.join(results_root, video_name)
        os.makedirs(results_folder, exist_ok=True)
        out_path = os.path.join(
            results_folder, f"BVP_{method_name}_{video_name}.txt"
        )
        np.savetxt(out_path, bvp_signal, fmt="%.7e")
        print(f"Saved BVP for method '{method_name}' to {out_path}")

    if not config.INFERENCE.EVAL:
        print("Evaluation is disabled. BVP signals have been saved")
        return

    # Filename ID to be used in any results files (e.g., Bland-Altman plots) that get saved
    if config.TOOLBOX_MODE == 'unsupervised_method':
        filename_id = method_name + "_" + config.UNSUPERVISED.DATA.DATASET
    else:
        raise ValueError('unsupervised_predictor.py evaluation only supports unsupervised_method!')

    if config.INFERENCE.EVALUATION_METHOD == "peak detection":
        predict_hr_peak_all = np.array(predict_hr_peak_all)
        gt_hr_peak_all = np.array(gt_hr_peak_all)
        SNR_all = np.array(SNR_all)
        MACC_all = np.array(MACC_all)
        num_test_samples = len(predict_hr_peak_all)
        for metric in config.UNSUPERVISED.METRICS:
            if metric == "MAE":
                MAE_PEAK = np.mean(np.abs(predict_hr_peak_all - gt_hr_peak_all))
                standard_error = np.std(np.abs(predict_hr_peak_all - gt_hr_peak_all)) / np.sqrt(num_test_samples)
                print("Peak MAE (Peak Label): {0} +/- {1}".format(MAE_PEAK, standard_error))
            elif metric == "RMSE":
                # Calculate the squared errors, then RMSE, in order to allow
                # for a more robust and intuitive standard error that won't
                # be influenced by abnormal distributions of errors.
                squared_errors = np.square(predict_hr_peak_all - gt_hr_peak_all)
                RMSE_PEAK = np.sqrt(np.mean(squared_errors))
                standard_error = np.sqrt(np.std(squared_errors) / np.sqrt(num_test_samples))
                print("PEAK RMSE (Peak Label): {0} +/- {1}".format(RMSE_PEAK, standard_error))
            elif metric == "MAPE":
                MAPE_PEAK = np.mean(np.abs((predict_hr_peak_all - gt_hr_peak_all) / gt_hr_peak_all)) * 100
                standard_error = np.std(np.abs((predict_hr_peak_all - gt_hr_peak_all) / gt_hr_peak_all)) / np.sqrt(num_test_samples) * 100
                print("PEAK MAPE (Peak Label): {0} +/- {1}".format(MAPE_PEAK, standard_error))
            elif metric == "Pearson":
                Pearson_PEAK = np.corrcoef(predict_hr_peak_all, gt_hr_peak_all)
                correlation_coefficient = Pearson_PEAK[0][1]
                standard_error = np.sqrt((1 - correlation_coefficient**2) / (num_test_samples - 2))
                print("PEAK Pearson (Peak Label): {0} +/- {1}".format(correlation_coefficient, standard_error))
            elif metric == "SNR":
                SNR_FFT = np.mean(SNR_all)
                standard_error = np.std(SNR_all) / np.sqrt(num_test_samples)
                print("FFT SNR (FFT Label): {0} +/- {1} (dB)".format(SNR_FFT, standard_error))
            elif metric == "MACC":
                MACC_avg = np.mean(MACC_all)
                standard_error = np.std(MACC_all) / np.sqrt(num_test_samples)
                print("MACC (avg): {0} +/- {1}".format(MACC_avg, standard_error))
            elif "BA" in metric:
                compare = BlandAltman(gt_hr_peak_all, predict_hr_peak_all, config, averaged=True)
                compare.scatter_plot(
                    x_label='GT PPG HR [bpm]',
                    y_label='rPPG HR [bpm]',
                    show_legend=True, figure_size=(5, 5),
                    the_title=f'{filename_id}_Peak_BlandAltman_ScatterPlot',
                    file_name=f'{filename_id}_Peak_BlandAltman_ScatterPlot.pdf')
                compare.difference_plot(
                    x_label='Difference between rPPG HR and GT PPG HR [bpm]',
                    y_label='Average of rPPG HR and GT PPG HR [bpm]',
                    show_legend=True, figure_size=(5, 5),
                    the_title=f'{filename_id}_Peak_BlandAltman_DifferencePlot',
                    file_name=f'{filename_id}_Peak_BlandAltman_DifferencePlot.pdf')
            else:
                raise ValueError("Wrong Test Metric Type")
    elif config.INFERENCE.EVALUATION_METHOD == "FFT":
        predict_hr_fft_all = np.array(predict_hr_fft_all)
        np.savetxt(f"hr_results/HR_{method_name}.txt", predict_hr_fft_all, fmt='%.7e')
        gt_hr_fft_all = np.array(gt_hr_fft_all)
        np.savetxt(f"hr_results/GT_HR_{method_name}.txt", gt_hr_fft_all, fmt='%.7e')
        SNR_all = np.array(SNR_all)
        MACC_all = np.array(MACC_all)
        num_test_samples = len(predict_hr_fft_all)
        for metric in config.UNSUPERVISED.METRICS:
            if metric == "MAE":
                MAE_FFT = np.mean(np.abs(predict_hr_fft_all - gt_hr_fft_all))
                standard_error = np.std(np.abs(predict_hr_fft_all - gt_hr_fft_all)) / np.sqrt(num_test_samples)
                print("FFT MAE (FFT Label): {0} +/- {1}".format(MAE_FFT, standard_error))
            elif metric == "RMSE":
                # Calculate the squared errors, then RMSE, in order to allow
                # for a more robust and intuitive standard error that won't
                # be influenced by abnormal distributions of errors.
                squared_errors = np.square(predict_hr_fft_all - gt_hr_fft_all)
                RMSE_FFT = np.sqrt(np.mean(squared_errors))
                standard_error = np.sqrt(np.std(squared_errors) / np.sqrt(num_test_samples))
                print("FFT RMSE (FFT Label): {0} +/- {1}".format(RMSE_FFT, standard_error))
            elif metric == "MAPE":
                MAPE_FFT = np.mean(np.abs((predict_hr_fft_all - gt_hr_fft_all) / gt_hr_fft_all)) * 100
                standard_error = np.std(np.abs((predict_hr_fft_all - gt_hr_fft_all) / gt_hr_fft_all)) / np.sqrt(num_test_samples) * 100
                print("FFT MAPE (FFT Label): {0} +/- {1}".format(MAPE_FFT, standard_error))
            elif metric == "Pearson":
                Pearson_FFT = np.corrcoef(predict_hr_fft_all, gt_hr_fft_all)
                correlation_coefficient = Pearson_FFT[0][1]
                standard_error = np.sqrt((1 - correlation_coefficient**2) / (num_test_samples - 2))
                print("FFT Pearson (FFT Label): {0} +/- {1}".format(correlation_coefficient, standard_error))
            elif metric == "SNR":
                SNR_PEAK = np.mean(SNR_all)
                standard_error = np.std(SNR_all) / np.sqrt(num_test_samples)
                print("FFT SNR (FFT Label): {0} +/- {1} (dB)".format(SNR_PEAK, standard_error))
            elif metric == "MACC":
                MACC_avg = np.mean(MACC_all)
                standard_error = np.std(MACC_all) / np.sqrt(num_test_samples)
                print("MACC (avg): {0} +/- {1}".format(MACC_avg, standard_error))
            elif "BA" in metric:
                compare = BlandAltman(gt_hr_fft_all, predict_hr_fft_all, config, averaged=True)
                compare.scatter_plot(
                    x_label='GT PPG HR [bpm]',
                    y_label='rPPG HR [bpm]',
                    show_legend=True, figure_size=(5, 5),
                    the_title=f'{filename_id}_FFT_BlandAltman_ScatterPlot',
                    file_name=f'{filename_id}_FFT_BlandAltman_ScatterPlot.pdf')
                compare.difference_plot(
                    x_label='Difference between rPPG HR and GT PPG HR [bpm]', 
                    y_label='Average of rPPG HR and GT PPG HR [bpm]', 
                    show_legend=True, figure_size=(5, 5),
                    the_title=f'{filename_id}_FFT_BlandAltman_DifferencePlot',
                    file_name=f'{filename_id}_FFT_BlandAltman_DifferencePlot.pdf')
            else:
                raise ValueError("Wrong Test Metric Type")
    else:
        raise ValueError("Inference evaluation method name wrong!")
