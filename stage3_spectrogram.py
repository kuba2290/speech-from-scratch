import librosa
import numpy as np
import matplotlib.pyplot as plt

signal, sr = librosa.load("speech.wav", sr=16000)

# --- The two knobs from the module ---
window_size = int(0.025 * sr)   # 25 ms = 400 samples  (each FFT looks at this much)
hop = int(0.010 * sr)           # 10 ms = 160 samples  (slide forward this much each step)
#   window (400) > hop (160)  ->  windows OVERLAP. That overlap is the "frames" idea:
#   nothing at a boundary gets missed because the next window re-covers part of the last.

# --- Slide the window across the WHOLE clip, FFT each position ---
columns = []                    # each entry = one 25ms slice's frequency recipe
for start in range(0, len(signal) - window_size, hop):
    sl = signal[start:start + window_size]
    mag = np.abs(np.fft.rfft(sl))     # the same FFT you ran in Stage 2, just automated
    columns.append(mag)

# Stack the recipes side by side into an image:  rows = frequency, columns = time
spectrogram = np.array(columns).T     # transpose so freq is vertical, time is horizontal
print(f"Spectrogram shape: {spectrogram.shape}  (freq_bins={spectrogram.shape[0]}, time_frames={spectrogram.shape[1]})")
print(f"That's {spectrogram.shape[1]} separate FFTs, one every 10 ms.")

freqs = np.fft.rfftfreq(window_size, d=1 / sr)   # 0..8000 Hz
times = np.arange(spectrogram.shape[1]) * hop / sr

# --- Plot. We take log so the quiet-but-important high frequencies are visible ---
plt.figure(figsize=(13, 6))
plt.pcolormesh(times, freqs, np.log(spectrogram + 1e-9), shading="auto", cmap="magma")
plt.colorbar(label="log energy")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")
plt.title("Spectrogram — every 25ms FFT stacked over time. Now you can SEE phonemes.")

# Mark the vowel (3.80s) and sibilant (10.55s) slices you found earlier
plt.axvline(3.80, color="cyan", ls="--", alpha=0.7)
plt.text(3.85, 7300, "vowel\n(low energy)", color="cyan", fontsize=9)
plt.axvline(10.55, color="lime", ls="--", alpha=0.7)
plt.text(10.60, 7300, "sibilant\n(high energy)", color="lime", fontsize=9)

plt.tight_layout()
plt.savefig("stage3_spectrogram.png", dpi=100)
print("Saved stage3_spectrogram.png")
