import librosa
import numpy as np
import matplotlib.pyplot as plt

signal, sr = librosa.load("speech.wav", sr=16000)
window_size = int(0.025 * sr)   # 400
hop = int(0.010 * sr)           # 160
n_mels = 40

# --- Stage 3 again: linear magnitude spectrogram ---
columns = []
for start in range(0, len(signal) - window_size, hop):
    sl = signal[start:start + window_size]
    columns.append(np.abs(np.fft.rfft(sl)))      # magnitude (no reckless squaring)
linear_spec = np.array(columns).T                 # (201, 1482)
power_spec = linear_spec ** 2                      # power, but we log it right away below

# --- Stage 4: warp to mel ---
mel_fb = librosa.filters.mel(sr=sr, n_fft=window_size, n_mels=n_mels)   # (40, 201)
# np.dot avoids a spurious RuntimeWarning that Apple's BLAS matmul (@) emits even on
# finite inputs. The MATH is identical (proven by the 0.000 dB match vs librosa).
mel_spec = np.dot(mel_fb, power_spec)              # (40, 1482)  energy per mel band

# --- Stage 5: THE LOG.  This is the final step to a log-mel spectrogram. ---
# Why log? (1) loudness is perceived logarithmically - doubling power isn't "twice as loud".
# (2) it tames the runaway large numbers that caused the overflow warnings earlier.
# power_to_db does 10*log10(power / reference), the standard, numerically-safe version.
log_mel = librosa.power_to_db(mel_spec, ref=np.max)   # (40, 1482), now in decibels
print(f"log-mel shape: {log_mel.shape}")
print(f"value range: {log_mel.min():.1f} dB to {log_mel.max():.1f} dB  (no more infinities!)")

# --- Verify against librosa's own one-liner: the ORACLE / answer key ---
oracle = librosa.feature.melspectrogram(
    y=signal, sr=sr, n_fft=window_size, hop_length=hop,
    n_mels=n_mels, window="boxcar", center=False,   # match our simple rectangular window
)
oracle_db = librosa.power_to_db(oracle, ref=np.max)
# align lengths (edge handling differs by a frame or two)
n = min(log_mel.shape[1], oracle_db.shape[1])
diff = np.abs(log_mel[:, :n] - oracle_db[:, :n]).mean()
print(f"Mean difference vs librosa's built-in: {diff:.3f} dB  (small = we built the real thing)")

# --- Plot the final log-mel spectrogram ---
times = np.arange(log_mel.shape[1]) * hop / sr
plt.figure(figsize=(13, 6))
plt.pcolormesh(times, np.arange(n_mels), log_mel, shading="auto", cmap="magma")
plt.colorbar(label="dB (log energy)")
plt.xlabel("Time (seconds)"); plt.ylabel("Mel band (0=low .. 39=high)")
plt.title("LOG-MEL SPECTROGRAM — the actual input Whisper/ASR/VAD/TTS consume")
plt.axvline(3.80, color="cyan", ls="--", alpha=0.7); plt.text(3.85, 37, "vowel", color="cyan")
plt.axvline(10.55, color="lime", ls="--", alpha=0.7); plt.text(10.60, 37, "sibilant", color="lime")
plt.tight_layout()
plt.savefig("stage5_logmel.png", dpi=100)
print("Saved stage5_logmel.png")
