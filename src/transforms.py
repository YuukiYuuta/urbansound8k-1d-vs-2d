"""Waveform normalization, augmentation, Log-Mel frontend and model inputs.

torchaudio is not available for torch >= 2.12, so the Log-Mel frontend is
implemented with torch.stft and a librosa Mel filterbank. It has no trainable
parameters and runs on the GPU.
"""
from __future__ import annotations

import librosa
import numpy as np
import torch
import torch.nn as nn

from .dataset import GPUData


class LogMelFrontend(nn.Module):
    """Computes log-Mel spectrograms from waveforms.

    The window and the Mel filterbank are stored as non-persistent buffers.
    """

    def __init__(self,
                 sr: int,
                 n_fft: int,
                 win_length: int,
                 hop_length: int,
                 n_mels: int,
                 f_min: float,
                 f_max: float,
                 power: float = 2.0,
                 center: bool = True,
                 pad_mode: str = "reflect",
                 log_eps: float = 1e-6,
                 window: str = "hamming",
                 **_):
        """Initializes the frontend.

        Args:
            sr: Sampling rate in Hz.
            n_fft: FFT size in samples.
            win_length: Window length in samples. Must not exceed n_fft.
            hop_length: Hop size in samples.
            n_mels: Number of Mel bands.
            f_min: Lowest frequency of the Mel filterbank in Hz.
            f_max: Highest frequency of the Mel filterbank in Hz.
            power: Exponent applied to the magnitude spectrogram.
            center: Whether torch.stft pads the signal so frames are centered.
            pad_mode: Padding mode used by torch.stft.
            log_eps: Constant added before the logarithm.
            window: Window type. Only "hamming" is supported.
            **_: Extra config keys that are ignored.
        """
        super().__init__()
        assert win_length <= n_fft
        assert window == "hamming"
        self.n_fft, self.win_length, self.hop_length = n_fft, win_length, hop_length
        self.power, self.center, self.pad_mode, self.log_eps = power, center, pad_mode, log_eps
        self.register_buffer("window",
                             torch.hamming_window(win_length, periodic=True),
                             persistent=False)
        # Filterbank of shape (n_mels, n_fft // 2 + 1).
        fb = librosa.filters.mel(sr=sr,
                                 n_fft=n_fft,
                                 n_mels=n_mels,
                                 fmin=f_min,
                                 fmax=f_max)
        self.register_buffer("mel_fb",
                             torch.from_numpy(fb).float(),
                             persistent=False)

    @torch.autocast("cuda", enabled=False)
    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        """Computes the log-Mel spectrogram of a waveform batch.

        Args:
            wave: Waveform tensor of shape (B, N).

        Returns:
            Log-Mel spectrogram of shape (B, 1, n_mels, frames).
        """
        spec = torch.stft(wave.float(),
                          n_fft=self.n_fft,
                          hop_length=self.hop_length,
                          win_length=self.win_length,
                          window=self.window,
                          center=self.center,
                          pad_mode=self.pad_mode,
                          return_complex=True)
        # spec has shape (B, F, T).
        spec = spec.abs().pow(self.power)
        # mel has shape (B, n_mels, T).
        mel = torch.matmul(self.mel_fb, spec)
        return torch.log(mel + self.log_eps).unsqueeze(1)


def augment_waveform(wave: torch.Tensor, sr: int, max_shift_s: float,
                     gain_db: float,
                     generator: torch.Generator) -> torch.Tensor:
    """Applies a random circular time shift and a random gain to each clip.

    Used for training only.

    Args:
        wave: Waveform tensor of shape (B, N).
        sr: Sampling rate in Hz.
        max_shift_s: Maximum absolute time shift in seconds.
        gain_db: Maximum absolute gain in dB.
        generator: Random generator for the shifts and gains.

    Returns:
        Augmented waveform of shape (B, N).
    """
    b, n = wave.shape
    dev = wave.device
    max_shift = int(round(max_shift_s * sr))
    shifts = torch.randint(-max_shift,
                           max_shift + 1, (b, 1),
                           generator=generator).to(dev)
    gather_idx = (torch.arange(n, device=dev).unsqueeze(0) - shifts) % n
    wave = torch.gather(wave, 1, gather_idx)
    gains_db = (torch.rand(
        (b, 1), generator=generator) * 2 - 1).to(dev) * gain_db
    return wave * torch.pow(10.0, gains_db / 20.0)


class InputBuilder:
    """Turns a batch of dataset indices into model inputs for a model type.

    Normalization statistics are computed from the training indices only,
    never from validation or test data.
    """

    def __init__(self,
                 cfg: dict,
                 data: GPUData,
                 model_name: str,
                 train_idx: np.ndarray | None,
                 seed: int,
                 stats: dict[str, torch.Tensor] | None = None):
        """Fits normalization stats on `train_idx`, or loads `stats`.

        Args:
            cfg: Parsed experiment config.
            data: GPU-resident dataset.
            model_name: Model type, for example "1d" or "fusion".
            train_idx: Training indices used to fit the statistics. Not used
                when `stats` is given.
            seed: Seed for the augmentation random generator.
            stats: Precomputed normalization statistics, for example from a
                checkpoint.
        """
        self.cfg, self.data, self.model_name = cfg, data, model_name
        self.sr = cfg["audio"]["sr"]
        self.eps = cfg["normalization"]["eps"]
        self.aug = cfg["augmentation"]
        self.generator = torch.Generator().manual_seed(seed)
        self.uses_wave = model_name in ("1d", "2d", "fusion")
        self.frontend = LogMelFrontend(sr=self.sr, **cfg["logmel"]).to(
            data.device) if model_name in ("2d", "fusion") else None
        self.stats: dict[str, torch.Tensor] = {}
        if stats is not None:
            self.load_stats(stats)
        elif self.uses_wave:
            self._fit_stats(train_idx)

    @torch.no_grad()
    def _fit_stats(self, train_idx: np.ndarray, chunk: int = 512) -> None:
        idx = torch.as_tensor(train_idx, device=self.data.device)
        s = ss = 0.0
        count = 0
        for i in range(0, len(idx), chunk):
            w = self.data.wave[idx[i:i + chunk]].double()
            s += w.sum().item()
            ss += (w * w).sum().item()
            count += w.numel()
        mean = s / count
        std = float(np.sqrt(max(ss / count - mean * mean, 0.0)))
        self.stats["wave_mean"] = torch.tensor(mean, device=self.data.device)
        self.stats["wave_std"] = torch.tensor(std, device=self.data.device)
        if self.frontend is not None:
            ms = mss = None
            count = 0
            for i in range(0, len(idx), chunk):
                # Log-Mel of shape (B, 1, M, T).
                m = self.frontend(
                    self._norm_wave(self.data.wave[idx[i:i + chunk]])).double()
                bs = m.sum(dim=(0, 1, 3))
                bss = (m * m).sum(dim=(0, 1, 3))
                ms = bs if ms is None else ms + bs
                mss = bss if mss is None else mss + bss
                count += m.shape[0] * m.shape[3]
            mel_mean = ms / count
            mel_std = (mss / count - mel_mean**2).clamp_min(0).sqrt()
            self.stats["mel_mean"] = mel_mean.float().view(1, 1, -1, 1)
            self.stats["mel_std"] = mel_std.float().view(1, 1, -1, 1)

    def load_stats(self, stats: dict[str, torch.Tensor]) -> None:
        """Moves precomputed normalization statistics to the data device.

        Args:
            stats: Mapping from statistic name to tensor.
        """
        self.stats = {k: v.to(self.data.device) for k, v in stats.items()}

    def _norm_wave(self, w: torch.Tensor) -> torch.Tensor:
        return (w - self.stats["wave_mean"]) / (self.stats["wave_std"] +
                                                self.eps)

    def _logmel(self, w: torch.Tensor) -> torch.Tensor:
        m = self.frontend(w)
        return (m - self.stats["mel_mean"]) / (self.stats["mel_std"] + self.eps)

    @torch.no_grad()
    def __call__(self, batch_idx: torch.Tensor,
                 train: bool) -> tuple[torch.Tensor, ...]:
        """Builds the model inputs for a batch of dataset indices.

        Args:
            batch_idx: Dataset indices of the batch.
            train: Whether to apply training-time augmentation.

        Returns:
            Tuple of model inputs. For "1d" this is a waveform of shape
            (B, 1, N); for "2d" a normalized log-Mel tensor; for "fusion" a
            waveform and a log-Mel tensor; for "matrix" the precomputed
            GAF/MTF images.
        """
        if self.model_name == "matrix":
            return (self.data.gafmtf[batch_idx].float(),)
        w = self._norm_wave(self.data.wave[batch_idx])
        if train:
            w = augment_waveform(w, self.sr, self.aug["max_shift_s"],
                                 self.aug["gain_db"], self.generator)
        if self.model_name == "1d":
            return (w.unsqueeze(1),)
        if self.model_name == "2d":
            return (self._logmel(w),)
        # The same augmented slice feeds both streams.
        return (w.unsqueeze(1), self._logmel(w))
