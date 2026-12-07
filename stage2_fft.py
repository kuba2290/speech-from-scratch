import librosa
import numpy as np
import matplotlib.pyplot as plt

signal, sr = librosa.load("speech.wav", sr=16000)

# --- Grab ONE short slice where speech is happening ---
# 25 ms is the standard window size. At 16000 Hz, 25 ms = 400 samples.
window_size = int(0.025 * sr)          # 0.025 s * 16000 = 400 samples
start = int(1.0 * sr)                  # start at the 1.0-second mark (mid-speech)
slice_ = signal[start : start + window_size]   # 400 amplitude numbers

print(f"Window size: {window_size} samples ({window_size/sr*1000:.0f} ms)")
print(f"Slice shape: {slice_.shape}")

# --- Run the FFT: turn 400 amplitude numbers into a frequency recipe ---
fft_result = np.fft.rfft(slice_)       # rfft = FFT for real-valued audio
magnitude = np.abs(fft_result)         # how MUCH of each frequency (strip phase)

# rfft gives us frequencies from 0 up to sr/2 (= 8000 Hz). Build that axis:
freqs = np.fft.rfftfreq(window_size, d=1/sr)   # actual Hz for each bin

print(f"Number of frequency bins: {len(magnitude)}")
print(f"Frequency range: {freqs[0]:.0f} Hz to {freqs[-1]:.0f} Hz")

# --- Plot: the slice (time domain) vs its frequency recipe (frequency domain) ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

t = np.arange(window_size) / sr * 1000   # ms
ax1.plot(t, slice_)
ax1.set_title("ONE 25 ms slice — time domain (amplitude)")
ax1.set_xlabel("Time (ms)"); ax1.set_ylabel("Amplitude")

ax2.plot(freqs, magnitude)
ax2.set_title("Same slice — frequency domain (FFT: which frequencies are inside)")
ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Magnitude (how much)")

plt.tight_layout()
plt.savefig("stage2_fft.png", dpi=100)
print("Saved stage2_fft.png")
