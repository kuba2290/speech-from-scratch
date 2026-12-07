import librosa
import matplotlib.pyplot as plt
import numpy as np

# Load audio. sr=16000 resamples to 16 kHz — the rate most speech models expect.
# 'signal' is a 1-D NumPy array of amplitude samples. 'sr' is samples per second.
signal, sr = librosa.load("speech.wav", sr=16000)

print(f"Sample rate: {sr} Hz")
print(f"Number of samples: {len(signal)}")
print(f"Duration: {len(signal) / sr:.2f} seconds")
print(f"Signal shape: {signal.shape}, dtype: {signal.dtype}")
print(f"Min amplitude: {signal.min():.3f}, Max: {signal.max():.3f}")

# Plot amplitude over time
time_axis = np.arange(len(signal)) / sr   # convert sample index -> seconds
plt.figure(figsize=(12, 4))
plt.plot(time_axis, signal, linewidth=0.5)
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Raw waveform — 'how loud, when'")
plt.tight_layout()
plt.savefig("stage1_waveform.png", dpi=100)
print("Saved stage1_waveform.png")
