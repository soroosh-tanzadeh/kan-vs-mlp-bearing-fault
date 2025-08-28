from scipy.io import loadmat
from torch.utils.data import Dataset
import os, re
import urllib.request as urllib
import patoolib

import pandas as pd

pd.DataFrame

faults = {
    "Healthy": 0,
    "InnerRace": 1,
    "OuterRace": 2,
}


class PU_Dataset(Dataset):
    def __init__(self, rdir, seed):
        self.rdir = rdir
        self.seed = seed

        self.url_list = []

    def _download(self):
        if not os.path.exists(self.rdir):
            os.makedirs(self.rdir)

        for line in open("pu_metadata.txt"):
            fault, name, url = line.strip().split()
            self.url_list.append((fault, name, url))

        for fault, name, url in self.url_list:
            ## Check if fault directory exists
            fault_dir = os.path.join(self.rdir, fault)
            mustDownload = False
            if not os.path.exists(fault_dir):
                mustDownload = True
                os.makedirs(fault_dir)

            ## Check if directory of dataset exists in fault directory
            dataset_dir = os.path.join(fault_dir, name)
            if not os.path.exists(dataset_dir):
                os.makedirs(dataset_dir)
                ## if directory does is empty, we must download
                if len(os.listdir(dataset_dir)) == 0:
                    mustDownload = True

            if mustDownload:
                fpath = os.path.join(self.rdir, f"{name}.rar")
                if not os.path.exists(fpath):
                    print(f"Downloading {name}...")
                    urllib.urlretrieve(url, fpath)
                    print("Download complete.")

                print(f"Extracting {name}...")
                patoolib.extract_archive(fpath, outdir=fault_dir)
                print("Extraction complete.")

                os.remove(fpath)

    def _find_files(self, directory, pattern="*.mat"):
        files = []
        for root, dirs, filenames in os.walk(directory):
            for filename in filenames:
                if re.match(pattern.replace("*", ".*"), filename):
                    files.append(os.path.join(root, filename))
        return files

    def slicer(self, time_series, seq_len):
        # Divide the data into sequences based on the sequence length and the length of the time series
        idx_last = -(time_series.shape[0] % seq_len)
        if idx_last < 0:
            clips = time_series[:idx_last].reshape(-1, seq_len)
        else:
            clips = time_series[idx_last:].reshape(-1, seq_len)
        return clips


## TODO

if __name__ == "__main__":

    dataset = PU_Dataset(rdir="data/PU", seed=42)
    # dataset._download()
    dataset._process_and_load()
