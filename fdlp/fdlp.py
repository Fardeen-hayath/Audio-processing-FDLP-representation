#!/usr/bin/env python
# coding: utf-8
"""
Frequency Domain Linear Prediction (FDLP) Implementation

The importable feature API lives here; examples and command-line workflows are
kept in separate notebook and experiment files.

Based on the PhD dissertation:
"Signal Analysis Using Autoregressive Models of Amplitude Modulation"
by Sriram Ganapathy (Johns Hopkins University, 2012).
"""

import os
from typing import Dict, Literal, Optional, Tuple, Union

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import pandas as pd
import soundfile as sf
from scipy.signal import detrend
from scipy.signal import resample_poly
from scipy.signal.windows import hamming
from scipy.fftpack import dct
import librosa

ARSolver = Literal["normal_eq", "lstsq"]


def hz2mel(f, htk=False):
    """
    Convert frequencies (in Hz) to mel scale.
    """
    f = np.asanyarray(f)
    if htk:
        return 2595.0 * np.log10(1.0 + f / 700.0)

    f_0 = 0.0
    f_sp = 200.0 / 3.0
    brkfrq = 1000.0
    brkpt = (brkfrq - f_0) / f_sp
    logstep = np.exp(np.log(6.4) / 27.0)

    z = np.zeros_like(f, dtype=float)
    linpts = f < brkfrq
    z[linpts] = (f[linpts] - f_0) / f_sp
    z[~linpts] = brkpt + np.log(f[~linpts] / brkfrq) / np.log(logstep)
    return z


def melweights_mod(flen, sr, nbands=36, dB=48):
    """
    Generate Gaussian Mel filter weights for FDLP across DCT frequency bins.
    """
    nfreqs = flen
    maxmel = hz2mel(sr / 2.0)
    step = maxmel / (nbands - 1)

    freqs_hz = np.linspace(0, sr / 2.0, nfreqs)
    bin_mel = hz2mel(freqs_hz)
    lin = 10.0 ** (-dB / 20.0)

    wts = []
    idx = np.zeros((nbands, 2), dtype=int)

    for i in range(nbands):
        f_mel_mid = i * step
        weight = np.exp(-0.5 * ((bin_mel - f_mel_mid) ** 2))
        valid_idx = np.where(weight >= lin)[0]
        if len(valid_idx) == 0:
            valid_idx = np.array([0, 0])
        idx[i, 0] = valid_idx[0]
        idx[i, 1] = valid_idx[-1]
        wts.append(weight[valid_idx])

    return wts, idx


def bandlimit_wtsremoval(wts, idx, flen, sr, minfreq=0, maxfreq=8000):
    """
    Band-limit the weights by keeping only sub-bands whose center peaks fall within [minfreq, maxfreq].
    """
    new_wts = []
    new_idx = []

    for i in range(len(wts)):
        start, end = idx[i]
        peak_offset = int(np.argmax(wts[i]))
        peak_idx = start + peak_offset
        peak_freq = peak_idx * (sr / 2.0) / flen

        if minfreq <= peak_freq <= maxfreq:
            new_wts.append(wts[i])
            new_idx.append([start, end])

    return new_wts, np.array(new_idx, dtype=int)


def ditherit_2(x, db=None, dtype=None, amp=None, mode=None, **kwargs):
    """
    Dithers a signal by adding low-level random noise.
    """
    if db is None:
        db = amp if amp is not None else -1
    if dtype is None:
        dtype = mode if mode is not None else "db"

    x = np.asarray(x, dtype=float)
    if dtype.lower() == "db":
        noise = (10.0 ** (db / 20.0)) * np.random.randn(*x.shape)
        return x + noise
    elif dtype.lower() == "bit":
        noise = np.round(2.0 * db * np.random.rand(*x.shape) - db)
        return x + noise
    return x


def enframe(x, win, inc=None):
    """
    Split a 1D signal into overlapping frames using zero-copy stride views.
    """
    x = np.asarray(x).flatten()
    nx = len(x)
    frame_len = int(win) if np.isscalar(win) else len(win)

    if inc is None:
        inc = frame_len
    inc = int(inc)

    nf = int(np.floor((nx - frame_len + inc) / inc))
    if nf <= 0:
        return np.zeros((0, frame_len))

    f = np.ascontiguousarray(sliding_window_view(x, frame_len)[::inc][:nf])

    if not np.isscalar(win) and len(win) > 1:
        w = np.asarray(win).flatten()
        f = f * w[np.newaxis, :]

    return f


def frame_new(x, FRAME, R):
    """
    Frame input signal into overlapping blocks of length FRAME with overlap R.
    """
    x = np.asarray(x).flatten()
    NB_FR = int(np.ceil((len(x) - FRAME) / (FRAME - R) + 1))
    req_len = int(FRAME + (NB_FR - 1) * (FRAME - R))
    add_samp = req_len - len(x)

    if add_samp > 0:
        pad = np.zeros(add_samp)
        pad = ditherit_2(pad, amp=1.0, mode="bit")
        x = np.concatenate((x, pad))

    if NB_FR > 0:
        xtr = enframe(x, FRAME, FRAME - R).T
    else:
        raise ValueError("Cannot create frames — check frame and overlap parameters.")

    return xtr, add_samp


def frame_signal(x, frame_len, overlap):
    """
    Creates overlapping frames of a 1D envelope using zero-copy stride views.
    """
    step = frame_len - overlap
    num_frames = int(np.floor((len(x) - overlap) / step))
    if num_frames <= 0:
        return np.zeros((0, frame_len))
    return sliding_window_view(x, frame_len)[::step][:num_frames]


def arfit_2(
    v: np.ndarray,
    pmin: int,
    pmax: Optional[int] = None,
    selector: Optional[str] = None,
    ar_solver: ARSolver = "normal_eq",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit an autoregressive model using regularized normal equations or least squares.

    ``normal_eq`` is the default solver used by the classification experiments.
    ``lstsq`` preserves the least-squares behavior used by the original demos.
    """
    if ar_solver not in ("normal_eq", "lstsq"):
        raise ValueError("ar_solver must be 'normal_eq' or 'lstsq'")

    p = int(pmin)
    v = np.asarray(v, dtype=float)
    if v.ndim == 1:
        v = v.reshape(-1, 1)

    n, m = v.shape
    p = min(p, max(1, (n - 2) // m))

    if m == 1:
        Z = np.ascontiguousarray(sliding_window_view(v[:-1, 0], p)[:, ::-1])
    else:
        Z = np.zeros((n - p, m * p))
        for j in range(p):
            Z[:, j * m : (j + 1) * m] = v[p - j - 1 : n - j - 1, :]

    Y = v[p:, :]

    if ar_solver == "lstsq":
        coef, _, _, _ = np.linalg.lstsq(Z, Y, rcond=None)
    else:
        # Solve normal equations with a small ridge for numerical stability.
        ZtZ = Z.T @ Z
        ZtZ.flat[:: ZtZ.shape[0] + 1] += 1e-10
        try:
            coef = np.linalg.solve(ZtZ, Z.T @ Y)
        except np.linalg.LinAlgError:
            coef, _, _, _ = np.linalg.lstsq(Z, Y, rcond=None)

    E = Y - Z @ coef
    w = np.zeros((1, m))
    A = coef.T
    dof = max(1, (n - p) - (m * p))
    C = (E.T @ E) / dof

    detC = np.linalg.det(C)
    Cnorm = C if detC <= 0 else C / (detC ** (1.0 / m))
    return w, A, C, Cnorm


def estimate_mvar_ARFIT_fast_2(AModel, Q, N, E=None, do_gain_norm=True):
    """
    Vectorized evaluation of the all-pole envelope in the dual time domain.
    """
    d = Q.shape[0]
    p = AModel.shape[1] // d

    I = np.eye(d)
    AR = np.hstack([I, -AModel])
    AR_mod = np.reshape(AR, (d * d, p + 1), order="F")

    A_fft = np.fft.fft(AR_mod, n=2 * N - 1, axis=1)[:, :N]

    if d == 1:
        # Fast vectorized scalar inverse: 2 * Q[0,0] / |A_fft|^2
        denom_fft = np.real(A_fft * np.conj(A_fft))
        denom_fft[denom_fft == 0] = 1e-12
        x = (2.0 * Q[0, 0]) / denom_fft
    else:
        # Batched matrix inversion across all N frequency bins simultaneously
        A_mats = A_fft.T.reshape((N, d, d), order="F")
        H_mats = np.linalg.inv(A_mats)
        HQH = H_mats @ Q[np.newaxis, :, :] @ np.conj(np.swapaxes(H_mats, 1, 2))
        x = 2.0 * np.real(np.diagonal(HQH, axis1=1, axis2=2)).T

    if do_gain_norm:
        # Proposition 3: Gain normalization suppresses convolutive artifacts
        denom = np.sum(x, axis=1, keepdims=True)
        denom[denom == 0] = 1e-12
        x = x / denom

    return x


def env_hlpc_vAR(Y, nAR, N, do_gain_norm=True, ar_solver: ARSolver = "normal_eq"):
    """
    Extracts sub-band Hilbert envelope using all-pole modeling.
    """
    Y = np.atleast_2d(Y)
    if Y.shape[1] > Y.shape[0]:
        Y = Y.T

    E = np.sum(Y ** 2, axis=0)
    _, A, C, _ = arfit_2(Y, nAR, nAR, "zero", ar_solver=ar_solver)
    return estimate_mvar_ARFIT_fast_2(A, C, N, E, do_gain_norm)


def fdlpfit_full_sig_vAR(
    x: np.ndarray,
    sr: int = 16000,
    dB: float = 48,
    do_gain_norm: bool = False,
    band_decom: str = "mel",
    npts: Optional[int] = None,
    nochan: int = 1,
    ar_solver: ARSolver = "normal_eq",
    nbands: int = 36,
) -> np.ndarray:
    """
    Decomposes the DCT of the signal into sub-bands and computes all-pole Hilbert envelopes.
    """
    x = np.atleast_2d(x)
    _, flen = x.shape

    # 1. Discrete Cosine Transform (DCT)
    x_dct = dct(x, axis=1, norm="ortho")

    # 2. Sub-band filter weights
    wts, idx = melweights_mod(flen, sr, nbands=nbands, dB=dB)
    factor = 300
    fp = max(round(flen / factor), 1)
    wts, idx = bandlimit_wtsremoval(wts, idx, flen, sr, 0, sr / 2.0)

    nb = len(idx)
    if npts is None:
        npts = flen

    ENVall = np.zeros((nb * nochan, npts))
    K = 1

    for I in range(0, nb, K):
        currBands = list(range(I, min(I + K, nb)))
        arrCurrBands = []
        lenCurrBands = min([idx[b][1] - idx[b][0] for b in currBands])

        for b in currBands:
            temp = x_dct[:, idx[b][0] : idx[b][1] + 1] * wts[b][np.newaxis, :]
            temp = temp[:, :lenCurrBands]
            arrCurrBands.append(temp)

        arrCurrBands = np.vstack(arrCurrBands)
        tempENV = env_hlpc_vAR(arrCurrBands, fp, npts, do_gain_norm, ar_solver=ar_solver)
        start_idx = (I // K) * K * nochan
        ENVall[start_idx : start_idx + K * nochan, :] = tempENV

    return ENVall.T


def fdlp_env_comp_100hz(
    x: np.ndarray,
    sr: int = 16000,
    num_ceps: int = 14,
    flag_delta: bool = False,
    do_gain_norm: bool = False,
    nochan: int = 1,
    ar_solver: ARSolver = "normal_eq",
    nbands: int = 36,
) -> np.ndarray:
    """
    Extracts short-term integrated sub-band energy from the FDLP envelope (100 Hz frame rate).
    """
    x = np.asarray(x).flatten()
    dB = 48
    flen_orig = int(0.025 * sr)
    fhop_orig = int(0.010 * sr)
    fnum = int(np.floor((len(x) - flen_orig) / fhop_orig) + 1)
    send = (fnum - 1) * fhop_orig + flen_orig

    factor = 40
    flen = int(np.floor(0.025 * sr / factor))
    fhop = int(np.floor(0.010 * sr / factor))
    fdlplen = len(x)
    npts = int(np.floor(fdlplen / factor))

    ENV = fdlpfit_full_sig_vAR(
        x,
        sr,
        dB,
        do_gain_norm,
        "mel",
        npts,
        nochan,
        ar_solver=ar_solver,
        nbands=nbands,
    )
    ENV = np.array(ENV).T
    nb = ENV.shape[0]
    fdlp_spec = ENV[:, : int(np.floor(send / factor))]

    wind = hamming(flen, sym=False)
    test_frames = frame_signal(fdlp_spec[0, :], flen, flen - fhop)
    actual_fnum = test_frames.shape[0]
    bandenergy = np.zeros((nb, actual_fnum))

    for band in range(nb):
        banddata = frame_signal(fdlp_spec[band, :], flen, flen - fhop)
        bandenergy[band, :] = np.dot(banddata, wind)

    return bandenergy ** 0.10


def generate_env_feats(
    A: np.ndarray,
    sr: int = 16000,
    nochan: int = 1,
    ar_solver: ARSolver = "normal_eq",
    nbands: int = 36,
) -> np.ndarray:
    """
    Extract FDLP envelope energies from channel-first audio samples.

    ``ar_solver`` selects the autoregressive fitting method. The default,
    ``"normal_eq"``, matches the classification implementation; use ``"lstsq"``
    to reproduce the original notebook solver.
    """
    do_gain_norm = True
    ceps = 14
    flen = int(0.025 * sr)
    fhop = int(0.010 * sr)
    total_samples = A.shape[1]

    fnum = int(np.floor((total_samples - flen) / fhop) + 1)
    send = int((fnum - 1) * fhop + flen)
    A = A[:, :send]

    fdlpwin = min(2 * sr, send)
    fdlpolap = int(0.020 * sr)

    X = []
    add_samp = None
    for j in range(nochan):
        x_frames, add_samp = frame_new(A[j, :], fdlpwin, fdlpolap)
        X.append(x_frames)
    X = np.stack(X, axis=0)

    cepstra = []
    for i in range(X.shape[2]):
        x = X[:, :, i]
        if i == X.shape[2] - 1 and add_samp:
            x = x[:, :-add_samp]
        x = detrend(x, axis=-1, type="constant")

        if x.shape[1] < 400:
            continue

        temp = fdlp_env_comp_100hz(
            x,
            sr,
            ceps,
            True,
            do_gain_norm,
            nochan,
            ar_solver=ar_solver,
            nbands=nbands,
        )
        cepstra.append(temp)

    if len(cepstra) == 0:
        return np.zeros((ceps, 1))

    return np.concatenate(cepstra, axis=1)


def aud_feats_no_vad_3Channel(
    infile: Union[str, os.PathLike],
    outfile: Union[str, os.PathLike],
    fs: int = 16000,
    ar_solver: ARSolver = "normal_eq",
    nbands: int = 36,
) -> np.ndarray:
    """
    Main entry point for extracting FDLP features from a .wav audio file.
    """
    infile = os.fspath(infile)
    outfile = os.fspath(outfile)
    if isinstance(fs, str):
        fs = int(fs)

    if not os.path.exists(infile):
        raise FileNotFoundError(f"Input file '{infile}' not found.")

    y1, _ = sf.read(infile)
    if y1.ndim == 1:
        y1 = y1[:, np.newaxis]

    # Convert to 16-bit PCM scale matching standard feature extractors
    samples = (y1.T * (2 ** 15)).astype(np.float64)
    nochan = samples.shape[0]

    cepstra = generate_env_feats(
        samples, fs, nochan, ar_solver=ar_solver, nbands=nbands
    )
    cepstra = np.log(np.maximum(cepstra, 1e-12))

    # Save features as numpy binary (.npy)
    os.makedirs(os.path.dirname(outfile) if os.path.dirname(outfile) else ".", exist_ok=True)
    npy_path = outfile.replace(".h5", ".npy")
    np.save(npy_path, cepstra)

    print(f"FDLP features successfully extracted (shape: {cepstra.shape}) and saved to: {npy_path}")
    return cepstra


def melfcc_python(
    samples: np.ndarray,
    sr: int = 16000,
    wintime: float = 0.025,
    hoptime: float = 0.010,
    numcep: int = 13,
    preemph: float = 0.97,
    minfreq: int = 200,
    maxfreq: int = 6500,
    nbands: int = 36,
    lifterexp: float = 0.6,
    sumpower: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Standard STFT-based Mel filterbank spectrogram and MFCC calculation.
    """
    if preemph != 0:
        samples = np.append(samples[0], samples[1:] - preemph * samples[:-1])

    nfft = int(sr * wintime)
    hop_length = int(sr * hoptime)
    S = np.abs(librosa.stft(samples, n_fft=nfft, hop_length=hop_length)) ** 2

    mel_basis = librosa.filters.mel(
        sr=sr, n_fft=nfft, n_mels=nbands, fmin=minfreq, fmax=maxfreq
    )
    mel_spec = np.dot(mel_basis, S)
    log_mel_spec = np.log(np.maximum(mel_spec, 1e-10))

    cepstra = librosa.feature.mfcc(S=log_mel_spec, n_mfcc=numcep, dct_type=2)

    if lifterexp != 0:
        n = np.arange(cepstra.shape[0])
        lifter = 1.0 + (cepstra.shape[0] / 2.0) * (np.sin(np.pi * n / cepstra.shape[0])) ** lifterexp
        cepstra *= lifter[:, np.newaxis]

    aspectrum = mel_spec if sumpower else np.sqrt(mel_spec)
    return cepstra, aspectrum, S


def process_list(
    in_list: Union[str, os.PathLike],
    ar_solver: ARSolver = "normal_eq",
    nbands: int = 36,
) -> Dict[str, np.ndarray]:
    """
    Processes each audio entry specified in the batch list.
    """
    df = pd.read_csv(in_list, sep=r"\s+", header=None, names=["xaa", "xab", "xac"])
    results = {}
    for i, row in df.iterrows():
        print(f"Processing {i + 1} of {len(df)}: {row['xaa']} ...")
        feats = aud_feats_no_vad_3Channel(
            row["xaa"], row["xab"], row["xac"], ar_solver=ar_solver, nbands=nbands
        )
        results[row["xaa"]] = feats
    return results


def extract_all(
    wav_path: Union[str, os.PathLike],
    target_sr: int = 16000,
    target_frames: int = 500,
    ar_solver: ARSolver = "normal_eq",
    nbands: int = 36,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load a five-second clip and return its waveform, log-Mel and log-FDLP data.

    Args:
        wav_path: Audio file path.
        target_sr: Sample rate used for feature extraction.
        target_frames: Number of output frames for both feature matrices.
        ar_solver: ``"normal_eq"`` (default) or ``"lstsq"`` for AR fitting.
        nbands: Number of Mel sub-bands for both log-Mel and log-FDLP features.

    Returns:
        - raw waveform (float32, shape (target_sr * 5,))
        - log-mel spectrogram (float32, shape (nbands, target_frames))
        - log-FDLP envelope features (float32, shape (nbands, target_frames))
    """
    y_orig, sr_orig = sf.read(wav_path, dtype="float32")
    if y_orig.ndim > 1:
        y_orig = y_orig.mean(axis=1)

    if sr_orig == target_sr:
        y = y_orig
    elif sr_orig == 44100 and target_sr == 16000:
        y = resample_poly(y_orig, up=160, down=441)
    else:
        y = librosa.resample(y_orig, orig_sr=sr_orig, target_sr=target_sr)

    target_len = target_sr * 5
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)))
    else:
        y = y[:target_len]

    # 1. Log-Mel Spectrogram -> shape (nbands, target_frames)
    _, mel_spec, _ = melfcc_python(
        y,
        sr=target_sr,
        wintime=0.025,
        hoptime=0.010,
        minfreq=0,
        maxfreq=target_sr // 2,
        nbands=nbands,
    )
    log_mel = np.log(np.maximum(mel_spec, 1e-10))
    log_mel = librosa.util.fix_length(log_mel, size=target_frames, axis=1)

    # 2. FDLP Representation -> shape (nbands, target_frames)
    samples_pcm = (y[np.newaxis, :] * (2**15)).astype(np.float64)
    fdlp_raw = generate_env_feats(
        samples_pcm, sr=target_sr, nochan=1, ar_solver=ar_solver, nbands=nbands
    )
    log_fdlp = np.log(np.maximum(fdlp_raw, 1e-12))
    log_fdlp = librosa.util.fix_length(log_fdlp, size=target_frames, axis=1)

    return y.astype(np.float32), log_mel.astype(np.float32), log_fdlp.astype(np.float32)