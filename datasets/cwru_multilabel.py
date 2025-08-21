from scipy.io import loadmat
from torch.utils.data import Dataset
import numpy as np
import os, re
import errno
import urllib.request as urllib
from scipy.io import loadmat
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
import torch
import json


fault_locations = {"12FanEndFault": 1, "12DriveEndFault": 0, "48DriveEndFault": 0}
# https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures
faults_idx = {
    "Normal": 0,
    "InnerRace": 1,
    "OuterRace12": 2,
    "OuterRace3": 2,
    "OuterRace6": 2,
    "Ball": 3,
}

FOLDER = "cwru-multilabel"


def filter_key(keys):
    fkeys = []
    for key in keys:
        matchObj = re.match(r"(.*)FE_time", key, re.M | re.I)
        if matchObj:
            fkeys.append(matchObj.group(1))
    return fkeys[0] + "DE_time", fkeys[0] + "FE_time"


def get_class(exp, fault: str):
    fault_label = fault.split("-")
    fault = (
        fault_label[1]
        if len(fault_label) > 1 and fault_label[0] != "Normal"
        else "Normal"
    )

    if fault == "Normal":
        return 0

    return fault_locations[exp] + faults_idx[fault]


class CWRUCompleteSplit(Dataset):
    def __init__(
        self,
        rdir,
        split_ratio=0.2,
        exps=["12DriveEndFault", "48DriveEndFault", "12FanEndFault"],
        rpms=["1797", "1772", "1750", "1730"],
        window_size=2048,
        split="train",
        seed=41,
    ):
        super().__init__()
        self.split_ratio = split_ratio
        self.seed = seed
        self.split = split
        for exp in exps:
            if exp not in ("12DriveEndFault", "12FanEndFault", "48DriveEndFault"):
                print("wrong experiment name: {}".format(exp))
                return
        for rpm in rpms:
            if rpm not in ("1797", "1772", "1750", "1730"):
                print("wrong rpm value: {}".format(rpm))
                return

        fmeta = os.path.join(os.path.dirname("__file__"), "metadata.txt")
        all_lines = open(fmeta).readlines()
        infos = []
        for line in all_lines:
            l = line.split()
            if (l[0] in exps or l[0] == "NormalBaseline") and l[1] in rpms:
                if (
                    "Normal" in l[2]
                    or "0.007" in l[2]
                    or "0.014" in l[2]
                    or "0.021" in l[2]
                ):
                    fault_label = l[2].split("-")
                    fault = fault_label[1] if len(fault_label) > 1 else "Normal"
                    print(fault)
                    if faults_idx.get(fault, -1) != -1:
                        infos.append(l)

        self.window_size = window_size  # sequence length
        self.rdir = rdir
        infos = sorted(infos, key=lambda line: get_class(line[0], line[2]))
        print("Number of files: {}".format(len(infos)))
        # print("Number of classes: {}".format
        self._load_data(rdir, infos)
        # shuffle training and test arrays
        self._shuffle()
        self.all_labels = tuple(
            ((line[0] + line[2]), get_class(line[0], line[2])) for line in infos
        )
        self.classes = sorted(list(set(self.all_labels)), key=lambda label: label[1])
        self.num_classes = len(self.classes)

    def _mkdir(self, path):
        try:
            os.makedirs(path)
        except OSError as exc:
            if exc.errno == errno.EEXIST and os.path.isdir(path):
                pass
            else:
                print("can't create directory '{}''".format(path))
                exit(1)

    def _download(self, fpath, link, retryCount=1):
        print(link + " Downloading to: '{}'".format(fpath))
        try:
            urllib.urlretrieve(link, fpath)
        except:
            if retryCount > 0:
                os.remove(fpath)
                self._download(fpath, link, retryCount - 1)
            else:
                print("can't download file '{}'".format(link))
                exit(1)

    def _load_data(self, rdir, infos):
        if self._load_preprocessed():
            return

        X = np.zeros((0, self.window_size, 2))
        y = []

        for idx, info in enumerate(infos):
            # Directory of this file
            fdir = os.path.join(rdir, info[0], info[1])
            self._mkdir(fdir)
            fpath = os.path.join(fdir, info[2] + ".mat")

            if not os.path.exists(fpath):
                self._download(fpath, info[3].rstrip("\n"), 10)

            mat_dict = loadmat(fpath)
            key1, key2 = filter_key(mat_dict.keys())
            time_series = np.hstack((mat_dict[key1], mat_dict[key2]))

            n_samples = (
                len(time_series) - (len(time_series) % self.window_size)
            ) / self.window_size

            # Process training data
            clips = np.zeros((0, 2))
            for cut in shuffle(list(range(int(n_samples)))):
                clips = np.vstack(
                    (
                        clips,
                        time_series[
                            cut * self.window_size : (cut + 1) * self.window_size
                        ],
                    )
                )
            clips = clips.reshape(-1, self.window_size, 2)
            X = np.vstack((X, clips))
            y.extend([get_class(info[0], info[2]) for _ in range(len(clips))])

        X = X.reshape(-1, 2, self.window_size)
        self.X = X
        self.y = np.array(y)
        # self.presist()

    def ensure_dir(self, path):
        if not os.path.exists(path):
            os.makedirs(path)

    def _load_preprocessed(self):

        if not os.path.exists(
            os.path.join(self.rdir, FOLDER, "X.npy")
        ) or not os.path.exists(os.path.join(self.rdir, FOLDER, "y.npy")):
            return False

        self.X = np.load(os.path.join(self.rdir, FOLDER, "X.npy"))
        self.y = np.load(os.path.join(self.rdir, FOLDER, "y.npy"))

        return True

    def presist(self, whole_data=False):
        self.ensure_dir(os.path.join(self.rdir, FOLDER))
        np.save(os.path.join(self.rdir, FOLDER, "X.npy"), self.X)
        np.save(os.path.join(self.rdir, FOLDER, "y.npy"), self.y)

    def _shuffle(self):
        indices = np.arange(len(self.X))
        np.random.shuffle(indices)
        self.X = self.X[indices]
        self.y = np.array(tuple(self.y[i] for i in indices))

    def add_noise(self, snr_dB=6.0, augment=False, seed=44):
        # Calculate the noise power based on SNR
        ## P=10^{\frac{L_{P}}{10}} * P_{0}
        """
        Add Gaussian noise to the training data.

        Parameters
        ----------
        snr_dB : float
            Signal-to-noise ratio in decibels.
        noise_amplitude : float
            Amplitude of the added noise.

        Notes
        -----
        The noise power is calculated as 1 / (10 ** (snr_dB / 10)).

        The added noise is drawn from a standard normal distribution and is
        scaled by the amplitude and noise power.

        The training data is then shuffled to ensure that the noisy samples are
        distributed evenly.
        """
        np.random.seed(seed)
        signal = self.X
        signal_power = np.mean(signal**2)
        noise_power = signal_power * (10 ** -(snr_dB / 10))
        noise_std = np.sqrt(noise_power)
        noise = np.random.normal(0, noise_std, signal.shape)
        X_with_noise = signal + noise

        if augment:
            self.X = np.vstack((self.X, X_with_noise))
            self.y = np.hstack((self.y, self.y))
        else:
            self.X = X_with_noise
        self._shuffle()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return (
            torch.tensor(self.X[index]).float(),
            torch.tensor(self.y[index]).long(),
        )

    def __repr__(self):
        fmt_str = "Dataset " + self.__class__.__name__ + "\n"
        fmt_str += "    Number of datapoints: {}\n".format(self.__len__())
        fmt_str += "    Root Location: {}\n".format(self.root)
        return fmt_str

    def __str__(self):
        return self.__repr__()
