# Speech from scratch

What a voice agent hears before any model gets involved, rebuilt one step at a
time in plain NumPy: raw waveform, FFT, spectrogram, mel filterbank, log-mel,
and finally the exact input Whisper is fed. Then two live voice activity
detectors, side by side, to show why "loud" is not the same as "speech".

I build production voice agents for a living. This is the learning project I
used to understand the audio layer underneath them instead of treating it as a
black box.

## The result

The hand-built pipeline, compared with `whisper.audio.log_mel_spectrogram()` on
the same clip. The bottom panel is the difference between the two (largest
absolute difference 0.038 on this clip).

![Hand-built log-mel vs Whisper's own extractor](stage6_match_whisper.png)

## The stages

Each script is short, heavily commented, and saves the plot next to it.

| Step | Script | What it shows |
|---|---|---|
| 1 | `stage1_waveform.py` | Audio is a 1-D array of amplitudes at 16 kHz |
| 2 | `stage2_fft.py` | One 25 ms slice turned into its frequency content |
| 2b | `stage2b_vowel_vs_sibilant.py` | Why "ah" sits low and "sss" sits high |
| 3 | `stage3_spectrogram.py` | Sliding the window (25 ms window, 10 ms hop) to get a spectrogram |
| 4 | `stage4_mel.py` | The mel filterbank, built by hand, and what it does to the spectrogram |
| 5 | `stage5_logmel.py` | Log compression: the feature most speech models consume |
| 6 | `stage6_match_whisper.py` | Whisper's recipe (80 mel bands, its normalisation) checked against Whisper itself |

Reading practice, to make sure the plots can actually be read:

- `read_practice.py` builds a signal with a known story (low beep, silence,
  high beep, both, rising sweep) and plots it.
- `read_transfer.py` puts clean beeps next to real speech.

## Why this matters for voice agents

`stt_problem1_no_word_gaps.py` records "how are you" and shows that the gaps
between words are not in the signal. Turn detection cannot just wait for
silence.

![No gaps between words](stt_problem1.png)

The live demos need a microphone:

- `live_spectrogram.py` draws the log-mel spectrogram of your voice in real time.
- `live_vad.py` is the simplest voice activity detector: energy over a threshold.
- `live_vad_showdown.py` runs that energy detector next to Silero VAD on the
  same audio. Talk and both fire. Clap and only the energy detector does. That
  gap is why production agents use a learned detector for barge-in.

## Running it

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The staged scripts read a file called `speech.wav` from the working directory.
It is not included; record 10 to 20 seconds of yourself talking and save it
under that name (any sample rate, it is resampled to 16 kHz).

```bash
python3 stage1_waveform.py
python3 stage6_match_whisper.py
python3 live_vad_showdown.py   # downloads Silero VAD through torch.hub on first run
```
