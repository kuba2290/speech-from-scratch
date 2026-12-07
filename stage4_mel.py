import librosa
import numpy as np
import matplotlib.pyplot as plt

signal, sr = librosa.load("speech.wav", sr=16000)
window_size = int(0.025 * sr)   # 400
hop = int(0.010 * sr)           # 160

# --- Rebuild the linear spectrogram (Stage 3), as a power spectrogram ---
columns = []
for start in range(0, len(signal) - window_size, hop):
    sl = signal[start:start + window_size]
    mag = np.abs(np.fft.rfft(sl))
    columns.append(mag ** 2)            # power = magnitude squared (standard for mel)
linear_spec = np.array(columns).T       # (201 freq bins, ~1482 time frames)

# --- Build the mel filterbank: the tool that WARPS frequency to match human ears ---
# 40 triangular filters. They are NARROW and packed together down low (fine detail),
# and WIDE and spread apart up high (coarse detail) - exactly how your ears work.
n_mels = 40
mel_fb = librosa.filters.mel(sr=sr, n_fft=window_size, n_mels=n_mels)  # (40, 201)
print(f"Mel filterbank shape: {mel_fb.shape}  -> {n_mels} filters, each summing over the 201 linear bins")

# Apply the filterbank: each filter sums the energy in its band -> 40 mel bands
mel_spec = mel_fb @ linear_spec         # (40, ~1482)
print(f"Mel spectrogram shape: {mel_spec.shape}  (40 mel bands tall now, not 201)")

# --- Visualize the filterbank itself so you SEE the warping ---
freqs = np.fft.rfftfreq(window_size, d=1 / sr)
plt.figure(figsize=(12, 4))
for i in range(n_mels):
    plt.plot(freqs, mel_fb[i])
plt.xlabel("Frequency (Hz)"); plt.ylabel("Filter weight")
plt.title("The 40 mel filters — NARROW & dense low (fine detail), WIDE & sparse high (coarse)")
plt.tight_layout()
plt.savefig("stage4_filterbank.png", dpi=100)
print("Saved stage4_filterbank.png")

# --- Compare linear vs mel spectrogram side by side ---
times = np.arange(mel_spec.shape[1]) * hop / sr
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 9))

ax1.pcolormesh(times, freqs, np.log(linear_spec + 1e-9), shading="auto", cmap="magma")
ax1.set_title("BEFORE — linear frequency (speech crammed at bottom)")
ax1.set_ylabel("Frequency (Hz)")

ax2.pcolormesh(times, np.arange(n_mels), np.log(mel_spec + 1e-9), shading="auto", cmap="magma")
ax2.set_title("AFTER — mel scale (low frequencies stretched open, readable)")
ax2.set_ylabel("Mel band (0=low .. 39=high)")
ax2.set_xlabel("Time (seconds)")
for ax in (ax1, ax2):
    ax.axvline(3.80, color="cyan", ls="--", alpha=0.7)
    ax.axvline(10.55, color="lime", ls="--", alpha=0.7)

plt.tight_layout()
plt.savefig("stage4_mel.png", dpi=100)
print("Saved stage4_mel.png")
