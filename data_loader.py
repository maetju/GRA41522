import subprocess
import os
import sys
import pickle
import numpy as np
import tensorflow as tf


class WgetDownloader:
    """Downloader that uses wget to save files into a folder."""
    def __init__(self, folder="data"):
        self.folder = folder
        os.makedirs(self.folder, exist_ok=True)

    def download(self, url, output_filename):
        output_path = os.path.join(self.folder, output_filename)
        
        if os.path.exists(output_path):
            return output_path

        result = subprocess.run(
            ["wget", "-O", output_path, url],
            capture_output=True,
            text=True
        )
        
        return output_path


class DatasetDownloader:
    """Downloads dataset files."""
    def __init__(self, base_folder, files, filenames):
        self.base_folder = base_folder
        self.files = files
        self.filenames = filenames
        self.downloader = WgetDownloader(folder=base_folder)

    def download_all(self):
        result = {}
        for key in self.files:
            result[key] = self.downloader.download(self.files[key], self.filenames[key])
        return result



class MnistBwDownloader(DatasetDownloader):
    """Downloader for the black and white dataset"""
    FILES = {
        "train": "https://www.dropbox.com/scl/fi/fjye8km5530t9981ulrll/mnist_bw.npy?rlkey=ou7nt8t88wx1z38nodjjx6lch&st=5swdpnbr&dl=0",
        "test": "https://www.dropbox.com/scl/fi/dj8vbkfpf5ey523z6ro43/mnist_bw_te.npy?rlkey=5msedqw3dhv0s8za976qlaoir&st=nmu00cvk&dl=0",
        "labels": "https://www.dropbox.com/scl/fi/8kmcsy9otcxg8dbi5cqd4/mnist_bw_y_te.npy?rlkey=atou1x07fnna5sgu6vrrgt9j1&st=m05mfkwb&dl=0"
    }
    FILENAMES = {
        "train": "mnist_bw_train.npy",
        "test": "mnist_bw_test.npy",
        "labels": "mnist_bw_test_labels.npy"
    }

    def __init__(self, base_folder="data/mnist_bw"):
        super().__init__(base_folder, self.FILES, self.FILENAMES)


class MnistColorDownloader(DatasetDownloader):
    """Downloader for the color dataset"""
    FILES = {
        "train": "https://www.dropbox.com/scl/fi/w7hjg8ucehnjfv1re5wzm/mnist_color.pkl?rlkey=ya9cpgr2chxt017c4lg52yqs9&st=ev984mfc&dl=0",
        "test": "https://www.dropbox.com/scl/fi/w08xctj7iou6lqvdkdtzh/mnist_color_te.pkl?rlkey=xntuty30shu76kazwhb440abj&st=u0hd2nym&dl=0",
        "labels": "https://www.dropbox.com/scl/fi/fkf20sjci5ojhuftc0ro0/mnist_color_y_te.npy?rlkey=fshs83hd5pvo81ag3z209tf6v&st=99z1o18q&dl=0"
    }
    FILENAMES = {
        "train": "mnist_color_train.pkl",
        "test": "mnist_color_test.pkl",
        "labels": "mnist_color_test_labels.npy"
    }
    
    def __init__(self, base_folder="data/mnist_color"):
        super().__init__(base_folder, self.FILES, self.FILENAMES)
    

class MnistBwLoader:
    """This loads and preprocesses the black and white dataset."""
    def __init__(self, base_folder="data/mnist_bw"):
        self.downloader = MnistBwDownloader(base_folder=base_folder)
        self.data_paths = None

    def _process_data(self, data):
        processed_data = data.astype('float32') / 255.0
        processed_data = processed_data.reshape(processed_data.shape[0], -1)
        return processed_data
    
    def load_data(self):
        if self.data_paths is None:
            self.data_paths = self.downloader.download_all()

        train_raw = np.load(self.data_paths['train'])
        test_raw = np.load(self.data_paths['test'])
        test_labels = np.load(self.data_paths['labels'])

        train_processed = self._process_data(train_raw)
        test_processed = self._process_data(test_raw)

        train_dataset = tf.data.Dataset.from_tensor_slices((train_processed, train_processed))
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

        test_dataset = tf.data.Dataset.from_tensor_slices((test_processed, test_labels))
        test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)

        return train_dataset, test_dataset
    

class MnistColorLoader:
    """This loads and prepares the color dataset."""
    def __init__(self, base_folder="data/mnist_color"):
        self.downloader = MnistColorDownloader(base_folder=base_folder)
        self.data_paths = None

    def load_data(self, version_key='m1'):
        if self.data_paths is None:
            self.data_paths = self.downloader.download_all()

        with open(self.data_paths['train'], 'rb') as f:
            train_dict = pickle.load(f)
            
        with open(self.data_paths['test'], 'rb') as f:
            test_dict = pickle.load(f)

        test_labels = np.load(self.data_paths['labels'])
            
        train_data = train_dict[version_key]
        train_data = train_data[:50000] # the dataset is way to large for my laptop to handel.
        test_data = test_dict[version_key]

        train_dataset = tf.data.Dataset.from_tensor_slices((train_data, train_data))
        train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)

        test_dataset = tf.data.Dataset.from_tensor_slices((test_data, test_labels))
        test_dataset = test_dataset.prefetch(tf.data.AUTOTUNE)

        return train_dataset, test_dataset