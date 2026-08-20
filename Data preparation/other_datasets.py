from logging import root

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sympy import evaluate, true
import wfdb
from wfdb import processing

from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay, auc
import warnings
import tqdm

import mne
from pathlib import Path
from scipy.signal import welch






class MITBIHDataset:
    def __init__(self, data_dir, fs=360):
        self.data_dir = Path(data_dir)
        self.fs = fs
        self.common_ids = self.find_file_ids()
        
    def find_file_ids(self):
        
        dat_files = list(self.data_dir.glob("*.dat"))
        atr_files = list(self.data_dir.glob("*.atr"))

        sig_file = [file.stem for file in dat_files]
        ann_file = [file.stem for file in atr_files]
        common_ids = sorted( set(sig_file) & set(ann_file))
        print(f"Found {len(common_ids)} subjects in the dataset.")
        
        return common_ids
    
        
    def load_record(self):

        X_360Hz = []
        X_filt =[]
        rpeaks360 = []
        rpeaks_filt = []
        for id in self.common_ids:
            signal= wfdb.rdrecord(f'{self.data_dir}/{id}')
            ecg_mlII = np.array(signal.p_signal[:, 0])
            fd = mne.filter.filter_data(ecg_mlII, sfreq=360, l_freq=10, h_freq=45, fir_design='firwin', verbose=False)
            ann = wfdb.rdann(f'{self.data_dir}/{id}', 'atr').sample[1:]
            
            # Windowing 
            windowed_signal, temp_rpeaks360 = self.create_windows(ecg_mlII,ann,360, 2.78, 20, 2.78)
            windowed_signal_filt, temp_rpeaks_filt = self.create_windows(fd,ann,360, 2.78, 20, 2.78)

            X_360Hz.append(windowed_signal)
            rpeaks360.append(temp_rpeaks360)
            X_filt.append(windowed_signal_filt)
            rpeaks_filt.append(temp_rpeaks_filt)
        
        
        X_360Hz = np.concatenate(X_360Hz, axis=0)
        rpeaks360 = np.concatenate(rpeaks360, axis=0)
        X_filt = np.concatenate(X_filt, axis=0)
        rpeaks_filt = np.concatenate(rpeaks_filt, axis=0)
        return X_360Hz, rpeaks360, X_filt, rpeaks_filt

    
    def create_windows(self,ecg, rpeaks=None, fs=360, window_sec=10, sigma_ms=20, stride_sec=5):
          """Create sliding windows from the ECG signal and corresponding targets.
          
          returns:
              X (np.ndarray): Array of ECG windows.
          """
          
          window_size = int(window_sec * fs)      
          stride = int(stride_sec * fs)
    
    
          X = []
          Y = []
          real_targets = []
          for start in range(0, len(ecg) - window_size + 1, stride):
              end = start + window_size
    
              
              # Select global R-peaks inside this window.
              mask = (rpeaks >= start) & (rpeaks < end)
            #   global_window_rpeaks = rpeaks[mask]
              local_rpeaks  = rpeaks[mask] - start
    
              # Convert global sample numbers into local window positions.
            #   local_rpeaks = global_window_rpeaks - start
              x_win = ecg[start:end].astype(np.float32)
              # y_win = self.make_rpeak_target( signal_length=window_size, 
              #                                rpeaks=local_rpeaks, fs=fs, sigma_ms=sigma_ms )
              #y_win = target[start:end].astype(np.float32)
              
              X.append(x_win)
              #Y.append(y_win)
              real_targets.append(local_rpeaks)
              
          X = np.array(X)
          #Y = np.array(Y)
          real_targets = np.array(real_targets, dtype=object)
          
          
    
          return X, real_targets
    


root = r"E:\Bradshaw_HRfiles\Rpeak pipeline 2\Other-Datasets\MIT-BIH\mit-bih-arrhythmia-database-1.0.0"
# MITBIH = MITBIHDataset(data_dir=root, fs=360)
# MITBIH_360Hz, MITBIH_rpeaks360, MITBIH_filt, MITBIH_rpeaks_filt = MITBIH.load_record()


# np.save(r"Other-Datasets\MIT-BIH\MITBIH_360Hz.npy", MITBIH_360Hz)
# np.save(r"Other-Datasets\MIT-BIH\MITBIH_rpeaks360.npy", MITBIH_rpeaks360)
# np.save(r"Other-Datasets\MIT-BIH\MITBIH_filt.npy", MITBIH_filt)
# np.save(r"Other-Datasets\MIT-BIH\MITBIH_rpeaks_filt.npy", MITBIH_rpeaks_filt)



dt360 = np.load(r"Other-Datasets\MIT-BIH\MITBIH_360Hz.npy", allow_pickle=True)
dtfilt = np.load(r"Other-Datasets\MIT-BIH\MITBIH_filt.npy", allow_pickle=True)
rpeaks360 = np.load(r"Other-Datasets\MIT-BIH\MITBIH_rpeaks360.npy", allow_pickle=True)
plt.plot(dt360[0])
plt.plot(dtfilt[0])
plt.plot(rpeaks360[0], dt360[0][rpeaks360[0]], 'ro', markerfacecolor='Green', markersize=10, label='R-peaks')
plt.legend(["360Hz", "Filtered"])
plt.show()
