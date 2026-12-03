import mne
from mne.datasets import eegbci
from mne.decoding import CSP
import numpy as np
from scipy.signal import welch
from sklearn.svm import SVC
from sklearn.model_selection import cross_val_score
import warnings

warnings.filterwarnings('ignore')

# 1. 数据读取与基本配置
raw_fnames = eegbci.load_data(1, [4, 8, 12])
raw = mne.io.concatenate_raws([mne.io.read_raw_edf(f, preload=True) for f in raw_fnames])

# 清洗通道名并设置电极位置
raw.rename_channels(lambda x: x.strip('.').upper().replace('FP', 'Fp').replace('Z', 'z'))
raw.set_montage('colin27_1005')

# 2. 滤波处理
# 带通滤波 1-40Hz，滤除极低频和高频噪音；陷波 50Hz 去除工频干扰
raw.filter(l_freq=1.0, h_freq=40.0)
raw.notch_filter(freqs=50.0)

# 3. 切片处理 (Epochs)
events, event_id = mne.events_from_annotations(raw)
event_id = {'T1': event_id['T1'], 'T2': event_id['T2']}
# 截取事件发生后 0.5s 到 3.5s 的数据，避开视觉刺激初期的干扰
epochs = mne.Epochs(raw, events, event_id, tmin=0.5, tmax=3.5, preload=True)

X = epochs.get_data() 
y = epochs.events[:, 2] - event_id['T1']

print(f"Data shape: X={X.shape}, y={y.shape}")

# 4. 提取空间特征 (CSP)
csp = CSP(n_components=4, reg=None, log=True, norm_trace=False)
X_csp = csp.fit_transform(X, y)
print(f"CSP features shape: {X_csp.shape}")

# 5. 提取频域特征 (基于 Welch 方法的 PSD)
fs = int(raw.info['sfreq'])
f, Pxx = welch(X, fs=fs, nperseg=fs*2, axis=-1)

# 提取 Alpha (8-13Hz) 和 Beta (14-30Hz) 频段能量
alpha_idx = np.where((f >= 8) & (f <= 13))[0]
beta_idx = np.where((f >= 14) & (f <= 30))[0]

alpha_power = np.mean(Pxx[:, :, alpha_idx], axis=-1)
beta_power = np.mean(Pxx[:, :, beta_idx], axis=-1)

# 拼接频域特征
X_fft = np.concatenate([alpha_power, beta_power], axis=1)
print(f"FFT features shape: {X_fft.shape}")

# 6. 特征融合与分类 (SVM)
X_combined = np.concatenate([X_csp, X_fft], axis=1)
print(f"Combined features shape: {X_combined.shape}")

clf = SVC(kernel='linear', C=1.0)

# 5折交叉验证
scores = cross_val_score(clf, X_combined, y, cv=5)

print(f"SVM Cross-validation Accuracy: {scores.mean() * 100:.2f}%")