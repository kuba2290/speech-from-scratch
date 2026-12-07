"""
Phase 3 capstone — DUMB vs SMART doorman, side by side, on the SAME audio.

  LEFT  banner = ENERGY VAD  (yours: loud enough -> SPEECH).  The dumb doorman.
  RIGHT banner = SILERO VAD  (tiny neural net that learned the SHAPE of a voice).

THE DEMO:
  - Talk        -> BOTH say SPEECH.  (both doormen agree on a real voice)
  - CLAP / tap  -> ENERGY says SPEECH (fooled!), SILERO stays silence (not fooled).
    ^ that split is the whole point: loudness != voice.
"""
import numpy as np
import sounddevice as sd
import librosa
import torch
import matplotlib.pyplot as plt

SR = 16000

# ---------- your energy VAD (log-mel -> mean dB -> threshold) ----------
WIN, HOP, N_MELS = 400, 160, 40
THRESHOLD_DB = -45.0
MEL_FB = librosa.filters.mel(sr=SR, n_fft=WIN, n_mels=N_MELS)

def energy_is_speech(frame):
    windowed = frame * np.hanning(WIN)
    power = np.abs(np.fft.rfft(windowed)) ** 2
    mel = np.dot(MEL_FB, power)
    log_mel = np.clip(librosa.power_to_db(mel + 1e-10, ref=1.0), -80, 0)
    e = float(np.mean(log_mel))
    return e > THRESHOLD_DB, e

# ---------- Silero neural VAD ----------
print("Loading Silero VAD...")
silero, _ = torch.hub.load("snakers4/silero-vad", "silero_vad", trust_repo=True)
SILERO_WIN = 512                 # Silero requires exactly 512 samples @16k
SILERO_THRESH = 0.5              # standard: P(speech) > 0.5 -> speech

def silero_prob(chunk512):
    with torch.no_grad():
        return silero(torch.from_numpy(chunk512.astype("float32")), SR).item()

# ---------- shared state ----------
HISTORY = 200
energy_hist = np.full(HISTORY, -80.0)
prob_hist = np.zeros(HISTORY)
energy_vad_hist = np.zeros(HISTORY)
silero_vad_hist = np.zeros(HISTORY)
buf_energy = np.zeros(WIN)       # buffer for the 400-sample energy path
buf_silero = np.zeros(0)         # buffer for the 512-sample silero path
last_prob = 0.0

def audio_callback(indata, frames, time_info, status):
    global buf_energy, buf_silero, energy_hist, prob_hist
    global energy_vad_hist, silero_vad_hist, last_prob
    samples = indata[:, 0]

    # --- energy path: 400-sample windows, hop 160 ---
    buf_energy = np.concatenate([buf_energy, samples])
    while len(buf_energy) >= WIN:
        is_sp, e = energy_is_speech(buf_energy[:WIN])
        buf_energy = buf_energy[HOP:]
        energy_hist = np.roll(energy_hist, -1);     energy_hist[-1] = e
        energy_vad_hist = np.roll(energy_vad_hist, -1); energy_vad_hist[-1] = is_sp
        # reuse the most recent silero prob for alignment on this timeline
        prob_hist = np.roll(prob_hist, -1);         prob_hist[-1] = last_prob
        silero_vad_hist = np.roll(silero_vad_hist, -1)
        silero_vad_hist[-1] = 1.0 if last_prob > SILERO_THRESH else 0.0

    # --- silero path: its own 512-sample chunks ---
    buf_silero = np.concatenate([buf_silero, samples])
    while len(buf_silero) >= SILERO_WIN:
        last_prob = silero_prob(buf_silero[:SILERO_WIN])
        buf_silero = buf_silero[SILERO_WIN:]

# ---------- plot ----------
fig, (ax_e, ax_s) = plt.subplots(2, 1, figsize=(11, 7))
x = np.linspace(-HISTORY*HOP/SR, 0, HISTORY)

(el,) = ax_e.plot(x, energy_hist, color="white", lw=1.5)
ax_e.axhline(THRESHOLD_DB, color="red", ls="--", lw=1.5, label=f"threshold {THRESHOLD_DB}dB")
e_shade = ax_e.fill_between(x, -80, -80, color="orange", alpha=0.3)
ax_e.set_ylim(-80, 0); ax_e.set_ylabel("Energy (dB)")
ax_e.set_title("DUMB doorman: ENERGY VAD (loudness only)"); ax_e.legend(loc="upper left", fontsize=8)

(sl,) = ax_s.plot(x, prob_hist, color="cyan", lw=1.5)
ax_s.axhline(SILERO_THRESH, color="red", ls="--", lw=1.5, label="threshold 0.5")
s_shade = ax_s.fill_between(x, 0, 0, color="lime", alpha=0.3)
ax_s.set_ylim(0, 1); ax_s.set_ylabel("P(speech)"); ax_s.set_xlabel("Time (s, 0=now)")
ax_s.set_title("SMART doorman: SILERO VAD (knows the shape of a voice)"); ax_s.legend(loc="upper left", fontsize=8)

banner_e = fig.text(0.28, 0.965, "⚪ silence", ha="center", fontsize=16, fontweight="bold", color="gray")
banner_s = fig.text(0.72, 0.965, "⚪ silence", ha="center", fontsize=16, fontweight="bold", color="gray")

stream = sd.InputStream(channels=1, samplerate=SR, callback=audio_callback, blocksize=SILERO_WIN)
stream.start()
print("Listening. Talk (both light up). Then CLAP -> watch LEFT trip, RIGHT stay calm. Close window to stop.")

timer = fig.canvas.new_timer(interval=33)
def update(*_):
    global e_shade, s_shade
    el.set_ydata(energy_hist); sl.set_ydata(prob_hist)
    e_shade.remove(); s_shade.remove()
    e_shade = ax_e.fill_between(x, -80, 0, where=energy_vad_hist > 0.5, color="orange", alpha=0.3)
    s_shade = ax_s.fill_between(x, 0, 1, where=silero_vad_hist > 0.5, color="lime", alpha=0.3)
    e_sp, s_sp = energy_vad_hist[-1] > 0.5, silero_vad_hist[-1] > 0.5
    banner_e.set_text("🟠 SPEECH" if e_sp else "⚪ silence"); banner_e.set_color("darkorange" if e_sp else "gray")
    banner_s.set_text("🟢 SPEECH" if s_sp else "⚪ silence"); banner_s.set_color("green" if s_sp else "gray")
    fig.canvas.draw_idle()
timer.add_callback(update); timer.start()

try:
    plt.show()
finally:
    stream.stop(); stream.close(); print("Stopped.")
