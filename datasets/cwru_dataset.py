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

# 12DriveEndFault and 48DriveEndFault are same, difference is in sample rate
exps_idx = {"12DriveEndFault": 0, "48DriveEndFault": 0, "12FanEndFault": 0}

# https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures
faults_idx = {
    "Normal": 0,
    "0.007-Ball": 1,
    "0.014-Ball": 2,
    "0.021-Ball": 3,
    "0.007-InnerRace": 4,
    "0.014-InnerRace": 5,
    "0.021-InnerRace": 6,
    "0.007-OuterRace3": 7,
    "0.007-OuterRace6": 7,
    "0.007-OuterRace12": 7,
    "0.014-OuterRace3": 8,
    "0.014-OuterRace12": 8,
    "0.014-OuterRace6": 8,
    "0.021-OuterRace6": 9,
    "0.021-OuterRace3": 9,
    "0.021-OuterRace12": 9,
}


def get_class_name(label):
    if label == 0:
        return "Normal"
    for fault in faults_idx:
        if fault == 0:
            continue
        for exp in exps_idx:
            if label == exps_idx[exp] + faults_idx[fault]:
                ## if fault name end with a number like OuterRace12, we need to remove the number
                return (
                    exp
                    + "_"
                    + fault.replace("OuterRace3", "OuterRace")
                    .replace("OuterRace6", "OuterRace")
                    .replace("OuterRace12", "OuterRace")
                )
    return "Unknown"


def filter_key(keys):
    fkeys = []
    for key in keys:
        matchObj = re.match(r"(.*)FE_time", key, re.M | re.I)
        if matchObj:
            fkeys.append(matchObj.group(1))
    return fkeys[0] + "DE_time", fkeys[0] + "FE_time"


def get_class(exp, fault):
    if fault == "Normal":
        return 0
    return exps_idx[exp] + faults_idx[fault]


class CWRU(Dataset):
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
                    if faults_idx.get(l[2], -1) != -1:
                        infos.append(l)

        self.window_size = window_size  # sequence length
        self.rdir = rdir
        infos = sorted(infos, key=lambda line: get_class(line[0], line[2]))

        self._load_data(rdir, infos)
        # shuffle training and test arrays
        self._shuffle()
        self.all_labels = tuple(
            ((line[0] + line[2]), get_class(line[0], line[2])) for line in infos
        )
        self.classes = sorted(list(set(self.all_labels)), key=lambda label: label[1])
        self.num_classes = len(self.classes)  # number of classes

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
        if self._load_preprocessed(whole_data=(self.split_ratio == 0.0)):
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
        if self.split_ratio == 0.0:
            self.X_train = X
            self.y_train = np.array(y)
        else:
            if self.split == "train":
                # X_train, X_test, y_train, y_test
                self.X_train, _, self.y_train, _ = train_test_split(
                    X,
                    np.array(y),
                    test_size=self.split_ratio,
                    random_state=self.seed,
                )
            else:
                _, self.X_test, _, self.y_test = train_test_split(
                    X,
                    np.array(y),
                    test_size=self.split_ratio,
                    random_state=self.seed,
                )

        self.presist(whole_data=(self.split_ratio == 0.0))

    def ensure_dir(self, path):
        if not os.path.exists(path):
            os.makedirs(path)

    def _load_preprocessed(self, whole_data=False):
        if whole_data:
            if not os.path.exists(
                os.path.join(self.rdir, "whole-data", "X_train.npy")
            ) or not os.path.exists(
                os.path.join(self.rdir, "whole-data", "y_train.npy")
            ):
                return False

            print("Loading preprocessed data...")
            self.X_train = np.load(os.path.join(self.rdir, "whole-data", "X_train.npy"))
            self.y_train = np.load(os.path.join(self.rdir, "whole-data", "y_train.npy"))
            return True

        ## All train/test split files must be present
        X_train_file = os.path.join(self.rdir, "train", "X_train.npy")
        X_test_file = os.path.join(self.rdir, "test", "X_test.npy")
        y_train_file = os.path.join(self.rdir, "train", "y_train.npy")
        y_test_file = os.path.join(self.rdir, "test", "y_test.npy")
        if (
            not (os.path.exists(X_train_file))
            or not (os.path.exists(X_test_file))
            or not (os.path.exists(y_train_file))
            or not (os.path.exists(y_test_file))
        ):
            return False

        if self.split == "train":
            self.X_train = np.load(os.path.join(self.rdir, "train", "X_train.npy"))
            self.y_train = np.load(os.path.join(self.rdir, "train", "y_train.npy"))
        else:
            self.X_test = np.load(os.path.join(self.rdir, "test", "X_test.npy"))
            self.y_test = np.load(os.path.join(self.rdir, "test", "y_test.npy"))

        return True

    def presist(self, whole_data=False):
        if whole_data:
            self.ensure_dir(os.path.join(self.rdir, "whole-data"))
            np.save(os.path.join(self.rdir, "whole-data", "X_train.npy"), self.X_train)
            np.save(os.path.join(self.rdir, "whole-data", "y_train.npy"), self.y_train)
            return

        if self.split == "train":
            self.ensure_dir(os.path.join(self.rdir, "train"))
            np.save(os.path.join(self.rdir, "train", "X_train.npy"), self.X_train)
            np.save(os.path.join(self.rdir, "train", "y_train.npy"), self.y_train)
        else:
            self.ensure_dir(os.path.join(self.rdir, "test"))
            np.save(os.path.join(self.rdir, "test", "X_test.npy"), self.X_test)
            np.save(os.path.join(self.rdir, "test", "y_test.npy"), self.y_test)

    def _shuffle(self):
        if self.split == "train":
            # Shuffle Training samples
            indices = np.arange(len(self.X_train))
            np.random.seed(0)
            np.random.shuffle(indices)
            self.X_train = self.X_train[indices]
            self.y_train = np.array(tuple(self.y_train[i] for i in indices))
        else:
            # Shuffle Test samples
            indices = np.arange(len(self.X_test))
            np.random.seed(0)
            np.random.shuffle(indices)
            self.X_test = self.X_test[indices]
            self.y_test = np.array(tuple(self.y_test[i] for i in indices))

    def add_noise_to_train_data(self, snr_dB=6.0, seed=44):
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
        if self.split != "train":
            raise ValueError("Can only add noise to training data.")

        np.random.seed(seed)
        signal = self.X_train
        signal_power = np.mean(signal**2)
        noise_power = signal_power * (10 ** -(snr_dB / 10))
        noise_std = np.sqrt(noise_power)
        noise = np.random.normal(0, noise_std, signal.shape)
        X_train_with_noise = signal + noise

        self.X_train = np.vstack((self.X_train, X_train_with_noise))
        self.y_train = np.hstack((self.y_train, self.y_train))
        self._shuffle()

    def add_noise_to_test_data(self, snr_dB=1.0, seed=44):
        # Calculate the noise power based on SNR
        ## P=10^{\frac{L_{P}}{10}} * P_{0}
        """
        Add Gaussian noise to the test data.

        Parameters
        ----------
        snr_dB : float, optional
            Signal-to-noise ratio in decibels. The default is 1.0.
        noise_amplitude : float, optional
            Amplitude of the added noise. The default is 1.0.

        Notes
        -----
        The noise power is calculated as 1 / (10 ** (snr_dB / 10)).

        The added noise is drawn from a standard normal distribution and is
        scaled by the amplitude and noise power.

        The test data is not shuffled after adding noise.
        """
        if self.split != "test":
            raise ValueError("Can only add noise to test data.")

        np.random.seed(seed)
        signal = self.X_test
        signal_power = np.mean(signal**2)
        noise_power = signal_power * (10 ** -(snr_dB / 10))
        noise_std = np.sqrt(noise_power)

        noise = np.random.normal(0, noise_std, signal.shape)
        self.X_test = signal + noise

    def __len__(self):
        if self.split == "train":
            return len(self.X_train)
        else:
            return len(self.X_test)

    def __getitem__(self, index):
        if self.split == "train":
            return (
                torch.tensor(self.X_train[index]).float(),
                torch.tensor(self.y_train[index]).long(),
            )
        else:
            return (
                torch.tensor(self.X_test[index]).float(),
                torch.tensor(self.y_test[index]).long(),
            )

    def __repr__(self):
        fmt_str = "Dataset " + self.__class__.__name__ + "\n"
        fmt_str += "    Number of datapoints: {}\n".format(self.__len__())
        fmt_str += "    Split: {}\n".format(tmp)
        fmt_str += "    Root Location: {}\n".format(self.root)
        return fmt_str

    def __str__(self):
        return self.__repr__()
