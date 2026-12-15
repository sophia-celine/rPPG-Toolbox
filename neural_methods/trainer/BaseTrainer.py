import torch
from torch.autograd import Variable
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator
import os
import pickle
import numpy as np
import torch


class BaseTrainer:
    @staticmethod
    def add_trainer_args(parser):
        """Adds arguments to Paser for training process"""
        parser.add_argument('--lr', default=None, type=float)
        parser.add_argument('--model_file_name', default=None, type=float)
        return parser

    def __init__(self):
        pass

    def train(self, data_loader):
        pass

    def valid(self, data_loader):
        pass

    def test(self):
        pass

    @staticmethod
    def unpack_test_batch(test_batch, include_label=True):
        if len(test_batch) == 3:
            if include_label:
                raise ValueError(
                    "Evaluation requires labels, but the test batch contains none."
                )
            data, subject_names, chunk_ids = test_batch
            return data, None, subject_names, chunk_ids
        if len(test_batch) < 4:
            raise ValueError(
                f"Expected a test batch with 3 or at least 4 fields, got {len(test_batch)}."
            )
        data, labels, subject_names, chunk_ids = test_batch[:4]
        return data, labels if include_label else None, subject_names, chunk_ids

    def save_test_outputs(self, predictions, labels, config):
    
        output_dir = config.TEST.OUTPUT_SAVE_DIR
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        # Filename ID to be used in any output files that get saved
        if config.TOOLBOX_MODE == 'train_and_test':
            filename_id = self.model_file_name
        elif config.TOOLBOX_MODE == 'only_test':
            model_file_root = config.INFERENCE.MODEL_PATH.split("/")[-1].split(".pth")[0]
            filename_id = model_file_root + "_" + config.TEST.DATA.DATASET
        else:
            raise ValueError('Metrics.py evaluation only supports train_and_test and only_test!')
        output_path = os.path.join(output_dir, filename_id + '_outputs.pickle')

        data = dict()
        data['predictions'] = predictions
        data['labels'] = labels
        data['label_type'] = config.TEST.DATA.PREPROCESS.LABEL_TYPE
        data['fs'] = config.TEST.DATA.FS

        with open(output_path, 'wb') as handle: # save out frame dict pickle file
            pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)

        print('Saving outputs to:', output_path)

    def save_predicted_bvp_signals(self, predictions, config):
        """Save reconstructed prediction signals, one text file per video/trial."""
        results_path = ''
        if hasattr(config.TEST, 'RESULTS_PATH'):
            results_path = config.TEST.RESULTS_PATH
        if not results_path and hasattr(config.TEST.DATA, 'RESULTS_PATH'):
            results_path = config.TEST.DATA.RESULTS_PATH
        if not results_path:
            if not getattr(config.INFERENCE, 'EVAL', True):
                raise ValueError(
                    "Set TEST.RESULTS_PATH or TEST.DATA.RESULTS_PATH when "
                    "INFERENCE.EVAL is False."
                )
            return

        model_name = getattr(config.MODEL, 'NAME', 'Supervised')

        def chunk_sort_key(chunk_id):
            try:
                return 0, int(chunk_id)
            except (TypeError, ValueError):
                return 1, str(chunk_id)

        for trial_key, chunks in predictions.items():
            ordered_chunks = sorted(chunks.items(), key=lambda item: chunk_sort_key(item[0]))
            tensors = [chunk.detach().cpu() if isinstance(chunk, torch.Tensor) else torch.as_tensor(chunk) for _, chunk in ordered_chunks]
            if not tensors:
                continue
            signal = torch.cat(
                [tensor.reshape(-1) for tensor in tensors],
                dim=0,
            ).numpy().astype(np.float64)

            trial_name = os.path.basename(str(trial_key))
            video_folder = os.path.join(results_path, trial_name)
            os.makedirs(video_folder, exist_ok=True)
            output_path = os.path.join(
                video_folder,
                f"BVP_{model_name}_{trial_name}.txt",
            )
            np.savetxt(output_path, signal, fmt='%.7e')
            print(f"Saved BVP for method '{model_name}' to {output_path}")

    def plot_losses_and_lrs(self, train_loss, valid_loss, lrs, config):

        output_dir = os.path.join(config.LOG.PATH, config.TRAIN.DATA.EXP_DATA_NAME, 'plots')
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        # Filename ID to be used in plots that get saved
        if config.TOOLBOX_MODE == 'train_and_test':
            filename_id = self.model_file_name
        else:
            raise ValueError('Metrics.py evaluation only supports train_and_test and only_test!')
        
        # Create a single plot for training and validation losses
        plt.figure(figsize=(10, 6))
        epochs = range(0, len(train_loss))  # Integer values for x-axis
        plt.plot(epochs, train_loss, label='Training Loss')
        if len(valid_loss) > 0:
            plt.plot(epochs, valid_loss, label='Validation Loss')
        else:
            print("The list of validation losses is empty. The validation loss will not be plotted!")
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title(f'{filename_id} Losses')
        plt.legend()
        plt.xticks(epochs)

        # Set y-axis ticks with more granularity
        ax = plt.gca()
        ax.yaxis.set_major_locator(MaxNLocator(integer=False, prune='both'))

        loss_plot_filename = os.path.join(output_dir, filename_id + '_losses.pdf')
        plt.savefig(loss_plot_filename, dpi=300)
        plt.close()

        # Create a separate plot for learning rates
        plt.figure(figsize=(6, 4))
        scheduler_steps = range(0, len(lrs))
        plt.plot(scheduler_steps, lrs, label='Learning Rate')
        plt.xlabel('Scheduler Step')
        plt.ylabel('Learning Rate')
        plt.title(f'{filename_id} LR Schedule')
        plt.legend()

        # Set y-axis values in scientific notation
        ax = plt.gca()
        ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True, useOffset=False))
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0,0))  # Force scientific notation

        lr_plot_filename = os.path.join(output_dir, filename_id + '_learning_rates.pdf')
        plt.savefig(lr_plot_filename, bbox_inches='tight', dpi=300)
        plt.close()

        print('Saving plots of losses and learning rates to:', output_dir)
