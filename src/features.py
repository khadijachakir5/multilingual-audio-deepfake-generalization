import numpy as np
import librosa
from scipy.fft import dct
from scipy.interpolate import CubicSpline
from scipy.stats import skew, kurtosis

SR = 16_000
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = 2048
DURATION = 4.0
MIN_DUR = 1.0

N_MFCC = 20
N_MELS = 40

N_LFCC = 20
N_LINEAR = 40

N_CQCC = 20
BINS_PER_OCTAVE = 96
N_OCTAVES = 9
CQCC_FMIN = 32.7
CQCC_N_BINS = 761
CQCC_D = 16

F0_MIN = 60.0
F0_MAX = 500.0

CPP_F0_MIN = 60.0
CPP_F0_MAX = 500.0
CPP_TREND_QMIN = 0.001
CPP_TREND_QMAX = 0.050

FAMILY_DIMS = {
    "MFCC": 40, "LFCC": 40, "CQCC": 40,
    "GD": 7, "PR": 8, "PD": 6,
