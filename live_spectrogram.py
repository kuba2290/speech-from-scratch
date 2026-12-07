"""
LIVE log-mel spectrogram from your mic — running YOUR Stage 3-5 pipeline.
Talk into the mic and watch your voice paint the picture:
  - say "ahhhh"  -> bright energy hugs the BOTTOM (vowel = low)
  - say "sssss"  -> bright energy jumps to the TOP  (sibilant = high)
  - go silent    -> the column goes dark
Press Ctrl+C in the terminal (or close the window) to stop.
"""
import numpy as np
import sounddevice as sd
import librosa
import matplotlib.pyplot as plt

# --- Same knobs as your stages ---
SR = 16000
WIN = 400            # 25 ms window (your Stage 3)
HOP = 160            # 10 ms hop
N_MELS = 40          # your Stage 4
HISTORY = 200        # how many time-columns to show (~2 seconds of scrolling)

# --- Your Stage 4 mel filterbank (built once, reused every frame) ---
MEL_FB = librosa.filters.mel(sr=SR, n_fft=WIN, n_mels=N_MELS)   # (40, 201)

# rolling image buffer: 40 mel bands tall, HISTORY frames wide, start silent (very low dB)
image = np.full((N_MELS, HISTORY), -80.0)

# a small ring buffer of incoming audio so we always have >= WIN samples to FFT
audio_buffer = np.zeros(WIN)

def logmel_column(frame):
    """YOUR pipeline (Stage 3->4->5) on one WIN-length chunk -> 40 log-mel values."""
    windowed = frame * np.hanning(WIN)                 # taper edges (reduces smearing)
    mag = np.abs(np.fft.rfft(windowed))                # Stage 2/3: FFT -> magnitude
    power = mag ** 2                                    # power
    mel = np.dot(MEL_FB, power)                         # Stage 4: warp to 40 mel bands
    log_mel = librosa.power_to_db(mel + 1e-10, ref=1.0) # Stage 5: log (dB)
    return np.clip(log_mel, -80, 0)

# --- Set up the live plot ---
fig, ax = plt.subplots(figsize=(11, 5))
im = ax.imshow(image, origin="lower", aspect="auto", cmap="magma",
               vmin=-80, vmax=0, extent=[-HISTORY*HOP/SR, 0, 0, N_MELS])
ax.set_xlabel("Time (seconds, 0 = now)   —   newest on the RIGHT")
ax.set_ylabel("Mel band (0 = low pitch .. 39 = high pitch)")
ax.set_title("LIVE log-mel — say 'ahhh' (bottom lights up) vs 'sssss' (top lights up)")
fig.colorbar(im, label="dB (bright = loud)")

def audio_callback(indata, frames, time_info, status):
    """Called by sounddevice every time a mic chunk arrives."""
    global audio_buffer, image
    samples = indata[:, 0]                              # mono
    audio_buffer = np.concatenate([audio_buffer, samples])
    # pull out as many 25ms windows as we can, stepping by HOP
    while len(audio_buffer) >= WIN:
        col = logmel_column(audio_buffer[:WIN])
        audio_buffer = audio_buffer[HOP:]              # slide forward by hop
        image = np.roll(image, -1, axis=1)             # scroll left
        image[:, -1] = col                             # newest column on the right

# start streaming from the mic
stream = sd.InputStream(channels=1, samplerate=SR, callback=audio_callback,
                        blocksize=HOP)
stream.start()
print("Listening... talk into the mic. Try 'ahhh' then 'sssss'. Close the window to stop.")

# refresh the display ~30x/sec
timer = fig.canvas.new_timer(interval=33)
def update(*_):
    im.set_data(image)
    fig.canvas.draw_idle()
timer.add_callback(update)
timer.start()

try:
    plt.show()          # blocks until you close the window
finally:
    stream.stop(); stream.close()
    print("Stopped.")
