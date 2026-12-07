import numpy as np
import matplotlib.pyplot as plt

sr = 16000
dur = 0.5
t = np.linspace(0, dur, int(sr * dur), endpoint=False)

def tone(freq):      # a pure single-frequency beep
    return 0.5 * np.sin(2 * np.pi * freq * t)
def silence():
    return np.zeros_like(t)

# Build a signal that spells out a KNOWN story in time:
#  [200Hz low beep] [silence] [2000Hz high beep] [silence] [low+high together] [rising sweep]
sweep = 0.5 * np.sin(2 * np.pi * (200 + (3000-200) * (t/dur)) * t)   # 200 -> 3000 Hz glide
signal = np.concatenate([
    tone(200),          # 1: LOW beep
    silence(),          # 2: silence
    tone(2000),         # 3: HIGH beep
    silence(),          # 4: silence
    tone(200)+tone(2000),  # 5: LOW and HIGH at the same time
    sweep,              # 6: slide from low up to high
])

# --- Make the spectrogram (same pipeline you already built) ---
win, hop = 400, 160
cols = []
for s in range(0, len(signal) - win, hop):
    cols.append(np.abs(np.fft.rfft(signal[s:s+win] * np.hanning(win))))
spec = np.array(cols).T
freqs = np.fft.rfftfreq(win, d=1/sr)
times = np.arange(spec.shape[1]) * hop / sr

plt.figure(figsize=(13, 5))
plt.pcolormesh(times, freqs, np.log(spec + 1e-9), shading="auto", cmap="magma")
plt.ylim(0, 3500)
plt.colorbar(label="log energy (bright=loud)")
plt.xlabel("Time (seconds)  →  read LEFT to RIGHT like a timeline")
plt.ylabel("Frequency (Hz)  →  BOTTOM=low pitch, TOP=high pitch")
plt.title("READING PRACTICE — you KNOW what each section is; find it in the picture")
labels = ["1: LOW\nbeep", "2:\nsilence", "3: HIGH\nbeep", "4:\nsilence", "5: LOW+HIGH\ntogether", "6: slide\nlow→high"]
for i, lab in enumerate(labels):
    plt.axvline((i+1)*dur, color="cyan", ls=":", alpha=0.4)
    plt.text(i*dur + 0.05, 3200, lab, color="cyan", fontsize=9)
plt.tight_layout()
plt.savefig("read_practice.png", dpi=100)
print("Saved read_practice.png")
