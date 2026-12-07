"""
STT Problem 1 — speech has NO word boundaries.

Say "how are you" naturally (not "how ... are ... you" — say it like a human:
"howareyou"). Then look at the spectrogram and TRY to draw a line between the
words. You can't. The word gaps aren't there. That's the whole problem.

Usage:
  python3 stt_problem1_no_word_gaps.py            # records 2.5s from your mic
  python3 stt_problem1_no_word_gaps.py howareyou.wav   # or use a file you have
"""
import sys
import numpy as np
import librosa
import matplotlib.pyplot as plt

SR, WIN, HOP, N_MELS = 16000, 400, 160, 40

# --- get audio: from a file arg, or record live ---
if len(sys.argv) > 1:
    signal, _ = librosa.load(sys.argv[1], sr=SR)
    source = sys.argv[1]
else:
    import sounddevice as sd
    DUR = 2.5
    print(f'Recording {DUR}s... say "how are you" NATURALLY (like one breath) now!')
    rec = sd.rec(int(DUR * SR), samplerate=SR, channels=1)
    sd.wait()
    signal = rec[:, 0]
    source = "your mic"
    print("Done recording.")

# --- your log-mel pipeline (Stages 3-5) ---
MEL_FB = librosa.filters.mel(sr=SR, n_fft=WIN, n_mels=N_MELS)
cols = []
for s in range(0, len(signal) - WIN, HOP):
    power = np.abs(np.fft.rfft(signal[s:s+WIN] * np.hanning(WIN))) ** 2
    mel = np.dot(MEL_FB, power)
    cols.append(np.clip(librosa.power_to_db(mel + 1e-10, ref=1.0), -80, 0))
logmel = np.array(cols).T
times = np.arange(logmel.shape[1]) * HOP / SR

# --- also compute the raw energy, to prove there are no silent gaps between words ---
frame_energy = logmel.mean(axis=0)   # loudness per frame

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True,
                               gridspec_kw={"height_ratios": [3, 1]})

ax1.pcolormesh(times, np.arange(N_MELS), logmel, shading="auto", cmap="magma")
ax1.set_ylabel("Mel band")
ax1.set_title(f'"how are you" from {source} — WHERE does one word end and the next begin?')

# The honest challenge: overlay where YOU might guess boundaries — but note there's
# nothing in the data telling you. We draw NOTHING automatic, on purpose.
ax2.plot(times, frame_energy, color="tab:blue")
ax2.axhline(-60, color="red", ls="--", alpha=0.5, label="a 'silence' threshold")
ax2.set_ylabel("Energy (dB)")
ax2.set_xlabel("Time (s)")
ax2.set_title("Loudness over time — look for 3 clear silent GAPS separating 3 words. "
              "(Spoiler: they're not there.)")
ax2.legend(loc="lower right", fontsize=8)

plt.tight_layout()
plt.savefig("stt_problem1.png", dpi=100)
print("Saved stt_problem1.png")
print("\nNow open stt_problem1.png and try to point to where 'how' ends and 'are' begins.")
print("The energy plot shows the sound is CONTINUOUS — no silent gaps between words.")
