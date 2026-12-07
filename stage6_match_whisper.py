"""
Phase 2 CAPSTONE — match your from-scratch pipeline to Whisper's ACTUAL extractor.

We rebuild Whisper's log_mel_spectrogram() by hand (80 mel bands, its exact log
normalization), then compare to whisper.audio.log_mel_spectrogram() itself — the
literal function Whisper runs on every audio input. If they match, you built the
real thing.

Whisper's constants (confirmed from its source): SR=16000, N_FFT=400 (25ms),
HOP=160 (10ms), n_mels=80.  Its filterbank = librosa.filters.mel(16000, 400, 80).
"""
import numpy as np
import torch
import librosa
import matplotlib.pyplot as plt
import whisper.audio as wa

SR, N_FFT, HOP, N_MELS = 16000, 400, 160, 80

signal, _ = librosa.load("speech.wav", sr=SR)

# =========================================================================
# YOUR pipeline — rebuilt to match Whisper's exact recipe (from its source)
# =========================================================================
def my_whisper_logmel(audio):
    # 1. STFT: hann window, 25ms / 10ms — same as all your stages.
    #    Whisper's torch.stft uses center=True: it pads N_FFT//2 zeros on BOTH
    #    sides so each window is CENTERED on its timestamp. Match that or every
    #    frame is offset by 200 samples (the bug we found: max diff 1.15).
    pad = N_FFT // 2
    audio = np.pad(audio, (pad, pad), mode="reflect")   # torch.stft default = reflect pad
    window = np.hanning(N_FFT)
    cols = []
    for start in range(0, len(audio) - N_FFT + 1, HOP):
        frame = audio[start:start + N_FFT] * window
        cols.append(np.abs(np.fft.rfft(frame)) ** 2)   # power (Stage 3+power)
    magnitudes = np.array(cols).T                       # (201, frames)
    magnitudes = magnitudes[:, :-1]                     # Whisper drops the last frame

    # 2. mel warp — Whisper uses librosa's mel filters (its own comment says so)
    filters = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS)  # (80, 201)
    mel_spec = filters @ magnitudes                     # (80, frames)  Stage 4

    # 3. Whisper's EXACT log normalization (copied from its source):
    log_spec = np.log10(np.clip(mel_spec, 1e-10, None))        # log10
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)      # floor 8 decades down
    log_spec = (log_spec + 4.0) / 4.0                          # scale to ~[-?, +1]
    return log_spec

mine = my_whisper_logmel(signal)

# =========================================================================
# WHISPER'S OWN extractor — the literal function it uses
# =========================================================================
theirs = wa.log_mel_spectrogram(signal, n_mels=N_MELS).numpy()   # (80, frames)

# align frame counts (edge handling can differ by 1 frame)
n = min(mine.shape[1], theirs.shape[1])
mine_a, theirs_a = mine[:, :n], theirs[:, :n]

max_diff = np.abs(mine_a - theirs_a).max()
mean_diff = np.abs(mine_a - theirs_a).mean()
print(f"My log-mel shape:      {mine.shape}")
print(f"Whisper's log-mel:     {theirs.shape}")
print(f"MEAN abs difference:   {mean_diff:.6f}")
print(f"MAX  abs difference:   {max_diff:.6f}")
print("=> Essentially identical." if max_diff < 0.01 else "=> Differences remain; inspect.")

# =========================================================================
# Visual proof: yours, Whisper's, and their difference
# =========================================================================
fig, axes = plt.subplots(3, 1, figsize=(12, 9))
axes[0].imshow(mine_a, origin="lower", aspect="auto", cmap="magma")
axes[0].set_title("YOURS — hand-built (80-mel, Whisper recipe)")
axes[1].imshow(theirs_a, origin="lower", aspect="auto", cmap="magma")
axes[1].set_title("WHISPER'S — whisper.audio.log_mel_spectrogram()")
im = axes[2].imshow(np.abs(mine_a - theirs_a), origin="lower", aspect="auto",
                    cmap="magma", vmin=0, vmax=0.05)
axes[2].set_title(f"DIFFERENCE (max={max_diff:.5f}) — should be near-black = they match")
axes[2].set_xlabel("Time frames")
for a in axes: a.set_ylabel("Mel band")
fig.colorbar(im, ax=axes[2], label="abs diff")
plt.tight_layout()
plt.savefig("stage6_match_whisper.png", dpi=100)
print("Saved stage6_match_whisper.png")
