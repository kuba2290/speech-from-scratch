import librosa
import numpy as np
import matplotlib.pyplot as plt

signal, sr = librosa.load("speech.wav", sr=16000)
window_size = int(0.025 * sr)   # 400 samples = 25 ms

def fft_of_slice(start_sec):
    """Grab a 25 ms slice starting at start_sec and return (freqs, magnitude)."""
    start = int(start_sec * sr)
    sl = signal[start:start + window_size]
    mag = np.abs(np.fft.rfft(sl))
    freqs = np.fft.rfftfreq(window_size, d=1 / sr)
    return freqs, mag, sl

# --- Auto-find a "low-energy-dominant" slice (vowel) and a "high-energy" slice (sibilant) ---
# We scan the whole clip, and for each 25ms slice measure how much of its energy is
# HIGH frequency (>4000 Hz) vs total. Sibilants score high; vowels score low.
hop = window_size
best_vowel = (1.0, 1.0)      # (start_sec, high_ratio) - want LOW ratio
best_sib   = (1.0, 0.0)      # (start_sec, high_ratio) - want HIGH ratio
freqs_full = np.fft.rfftfreq(window_size, d=1 / sr)
high_mask = freqs_full > 4000

for start in range(0, len(signal) - window_size, hop):
    sl = signal[start:start + window_size]
    if np.abs(sl).mean() < 0.02:      # skip near-silence
        continue
    mag = np.abs(np.fft.rfft(sl))
    total = mag.sum() + 1e-9
    high_ratio = mag[high_mask].sum() / total
    sec = start / sr
    if high_ratio < best_vowel[1]:
        best_vowel = (sec, high_ratio)
    if high_ratio > best_sib[1]:
        best_sib = (sec, high_ratio)

print(f"Most vowel-like slice at {best_vowel[0]:.2f}s (only {best_vowel[1]*100:.0f}% energy above 4kHz)")
print(f"Most sibilant-like slice at {best_sib[0]:.2f}s ({best_sib[1]*100:.0f}% energy above 4kHz)")

fv, mv, _ = fft_of_slice(best_vowel[0])
fs, ms, _ = fft_of_slice(best_sib[0])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
ax1.plot(fv, mv, color="tab:blue")
ax1.set_title(f"VOWEL slice ({best_vowel[0]:.2f}s) — energy bunched LOW")
ax1.set_ylabel("Magnitude")
ax1.axvline(4000, color="red", ls="--", alpha=0.6)
ax1.text(4100, ax1.get_ylim()[1]*0.8, "4000 Hz\n(phone cutoff)", color="red", fontsize=9)

ax2.plot(fs, ms, color="tab:orange")
ax2.set_title(f"SIBILANT slice ({best_sib[0]:.2f}s) — energy spread HIGH (this is what phones lose)")
ax2.set_xlabel("Frequency (Hz)"); ax2.set_ylabel("Magnitude")
ax2.axvline(4000, color="red", ls="--", alpha=0.6)
ax2.text(4100, ax2.get_ylim()[1]*0.8, "4000 Hz\n(phone cutoff)", color="red", fontsize=9)

plt.tight_layout()
plt.savefig("stage2b_vowel_vs_sibilant.png", dpi=100)
print("Saved stage2b_vowel_vs_sibilant.png")
