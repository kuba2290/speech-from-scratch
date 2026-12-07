"""
Phase 3 — LIVE VAD (Voice Activity Detector) on top of your log-mel pipeline.

A VAD answers ONE question every ~10ms: "is someone talking right now?"
This is the SIMPLEST kind — an ENERGY / loudness VAD (the old WebRTC-style
"doorman" from Module 1): loud enough -> SPEECH, else -> silence.

Watch two things:
  - top banner: 🟢 SPEECH  vs  ⚪ silence  (the doorman's decision)
  - bottom plot: your live energy line vs the red THRESHOLD it's compared to

Experiments:
  - talk normally      -> banner flips to SPEECH, energy line jumps over the red line
  - go quiet           -> drops back to silence
  - tap the desk / make noise WITHOUT talking -> watch it FALSELY say SPEECH.
    That false alarm is exactly why production uses smarter neural VADs (Silero).
"""
import numpy as np
import sounddevice as sd
import librosa
import matplotlib.pyplot as plt

# --- Same knobs as your stages ---
SR = 16000
WIN = 400
HOP = 160
N_MELS = 40
HISTORY = 200                     # ~2 seconds of scrolling

# --- VAD knobs (these map directly to Retell-style dials) ---
THRESHOLD_DB = -45.0              # loudness cutoff. Above = "speech". TUNE THIS to your room.
HANGOVER_FRAMES = 15             # ~150ms: keep saying SPEECH briefly after energy drops,
                                  # so short gaps between words don't flip us to silence.
                                  # (This is the "hangover"/padding idea from Module 1.)

MEL_FB = librosa.filters.mel(sr=SR, n_fft=WIN, n_mels=N_MELS)

image = np.full((N_MELS, HISTORY), -80.0)     # scrolling spectrogram
energy_history = np.full(HISTORY, -80.0)      # scrolling energy line
vad_history = np.zeros(HISTORY)               # 1 = speech, 0 = silence (for shading)
audio_buffer = np.zeros(WIN)
hangover_counter = 0                           # frames left to "hold" speech decision

def logmel_column(frame):
    windowed = frame * np.hanning(WIN)
    mag = np.abs(np.fft.rfft(windowed))
    power = mag ** 2
    mel = np.dot(MEL_FB, power)
    log_mel = librosa.power_to_db(mel + 1e-10, ref=1.0)
    return np.clip(log_mel, -80, 0)

def frame_energy(log_mel_col):
    """One loudness number for the chunk: the average dB across mel bands.
    (Simple + robust. Louder chunk -> higher number.)"""
    return float(np.mean(log_mel_col))

# --- Plot: spectrogram on top, energy+threshold on the bottom, banner across the top ---
fig, (ax_spec, ax_energy) = plt.subplots(2, 1, figsize=(11, 7),
                                         gridspec_kw={"height_ratios": [2, 1]})

im = ax_spec.imshow(image, origin="lower", aspect="auto", cmap="magma",
                    vmin=-80, vmax=0, extent=[-HISTORY*HOP/SR, 0, 0, N_MELS])
ax_spec.set_ylabel("Mel band (low..high)")
ax_spec.set_title("LIVE VAD — the doorman decides SPEECH vs silence every 10ms")

x = np.linspace(-HISTORY*HOP/SR, 0, HISTORY)
(energy_line,) = ax_energy.plot(x, energy_history, color="white", lw=1.5)
ax_energy.axhline(THRESHOLD_DB, color="red", ls="--", lw=1.5, label=f"threshold {THRESHOLD_DB} dB")
speech_shade = ax_energy.fill_between(x, -80, -80, color="lime", alpha=0.25)
ax_energy.set_ylim(-80, 0)
ax_energy.set_xlabel("Time (seconds, 0 = now)")
ax_energy.set_ylabel("Energy (dB)")
ax_energy.legend(loc="upper left", fontsize=8)

banner = fig.text(0.5, 0.965, "⚪ silence", ha="center", va="top",
                  fontsize=20, fontweight="bold", color="gray")

def audio_callback(indata, frames, time_info, status):
    global audio_buffer, image, energy_history, vad_history, hangover_counter
    samples = indata[:, 0]
    audio_buffer = np.concatenate([audio_buffer, samples])
    while len(audio_buffer) >= WIN:
        col = logmel_column(audio_buffer[:WIN])
        audio_buffer = audio_buffer[HOP:]
        e = frame_energy(col)

        # --- THE VAD DECISION ---
        loud_enough = e > THRESHOLD_DB
        if loud_enough:
            hangover_counter = HANGOVER_FRAMES     # refill the hold timer
        is_speech = loud_enough or hangover_counter > 0
        if not loud_enough and hangover_counter > 0:
            hangover_counter -= 1                  # coast down during a short gap

        # scroll everything left, add newest on the right
        image = np.roll(image, -1, axis=1);         image[:, -1] = col
        energy_history = np.roll(energy_history, -1); energy_history[-1] = e
        vad_history = np.roll(vad_history, -1);      vad_history[-1] = 1.0 if is_speech else 0.0

stream = sd.InputStream(channels=1, samplerate=SR, callback=audio_callback, blocksize=HOP)
stream.start()
print(f"Listening... threshold = {THRESHOLD_DB} dB. Talk, then go quiet, then tap the desk.")
print("If it says SPEECH constantly -> lower the threshold's magnitude (e.g. -40).")
print("If it never triggers -> raise it toward 0 (e.g. -50 -> -40 -> -35). Close window to stop.")

timer = fig.canvas.new_timer(interval=33)
def update(*_):
    global speech_shade
    im.set_data(image)
    energy_line.set_ydata(energy_history)
    # redraw the green "speech" shading under the energy line
    speech_shade.remove()
    speech_shade = ax_energy.fill_between(x, -80, 0, where=vad_history > 0.5,
                                          color="lime", alpha=0.25)
    now_speech = vad_history[-1] > 0.5
    banner.set_text("🟢 SPEECH" if now_speech else "⚪ silence")
    banner.set_color("green" if now_speech else "gray")
    fig.canvas.draw_idle()
timer.add_callback(update); timer.start()

try:
    plt.show()
finally:
    stream.stop(); stream.close()
    print("Stopped.")
