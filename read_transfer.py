import numpy as np, librosa
import matplotlib.pyplot as plt

sr = 16000
# --- clean beeps (known answers) ---
dur = 0.4
t = np.linspace(0, dur, int(sr*dur), endpoint=False)
def tone(f): return 0.5*np.sin(2*np.pi*f*t)
sil = np.zeros_like(t)
beeps = np.concatenate([tone(200), sil, tone(2000)])

# --- a chunk of REAL speech from your clip (grab a ~1.5s voiced stretch) ---
sig, _ = librosa.load("speech.wav", sr=sr)
speech = sig[int(3.3*sr):int(4.8*sr)]

# gap between them, then stitch: beeps | gap | speech
gap = np.zeros(int(0.3*sr))
combined = np.concatenate([beeps, gap, speech])

win, hop = 400, 160
cols = [np.abs(np.fft.rfft(combined[s:s+win]*np.hanning(win)))
        for s in range(0, len(combined)-win, hop)]
spec = np.array(cols).T
freqs = np.fft.rfftfreq(win, d=1/sr)
times = np.arange(spec.shape[1])*hop/sr

plt.figure(figsize=(13,5))
plt.pcolormesh(times, freqs, np.log(spec+1e-9), shading="auto", cmap="magma")
plt.ylim(0, 4000)
plt.colorbar(label="bright = loud")
plt.xlabel("Time (s) — read left to right")
plt.ylabel("Frequency (Hz) — bottom=low, top=high")
plt.title("SAME 3 READS: clean beeps (left) vs REAL speech (right) — speech = fuzzy wiggling stacks")
beep_end = 3*dur + 0.3
plt.axvline(beep_end, color="cyan", ls="--", alpha=0.6)
plt.text(0.05, 3700, "KNOWN beeps:\nlow line, silence, high line", color="cyan", fontsize=9)
plt.text(beep_end+0.05, 3700, "REAL speech:\nstacks of wiggling bright bands (formants)\n+ dark gaps (silences)", color="cyan", fontsize=9)
plt.tight_layout()
plt.savefig("read_transfer.png", dpi=100)
print("Saved read_transfer.png")
