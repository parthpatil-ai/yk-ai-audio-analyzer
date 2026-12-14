"""
Phase 1 (shop counter version): recording -> transcript with SHOPKEEPER / CUSTOMER labels.

Setup in the shop: 1 shopkeeper, many customers coming and going, recorded at the counter.

Handles:
  - long recordings (hours) -> split into chunks (default 20 min)
  - unknown number of speakers (2..max_speakers) per chunk
  - finds the SHOPKEEPER in every chunk using a short voice sample of him
    (fallback: the person who talks the most)
  - customers labelled CUSTOMER_<chunk><letter>, e.g. CUSTOMER_3B

Output: transcripts/<recording>_partNN.txt   (one file per chunk, used by phase 2)

Usage:
    # one mic at the counter (most common)
    python phase1_transcribe.py ./recordings --shopkeeper-sample shopkeeper.wav --language hi

    # two mics: lapel mic on shopkeeper = left channel, counter mic = right channel
    python phase1_transcribe.py ./recordings --two-mic

Env: HF_TOKEN (Hugging Face, accept terms for pyannote/speaker-diarization-3.1
     and pyannote/wespeaker-voxceleb-resnet34-LM)
"""

try:  # load keys from a .env file if present
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


import argparse
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac", ".amr"}


# ------------------------------------------------------------ audio helpers

def _ensure_ffmpeg_on_path():
    """A terminal opened before ffmpeg was installed has an old PATH. On Windows,
    re-read the current PATH from the registry so ffmpeg is found anyway."""
    import shutil
    if shutil.which("ffmpeg"):
        return
    if os.name == "nt":
        import winreg
        parts = []
        for root, key in ((winreg.HKEY_CURRENT_USER, "Environment"),
                          (winreg.HKEY_LOCAL_MACHINE,
                           r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
            try:
                with winreg.OpenKey(root, key) as k:
                    parts.append(os.path.expandvars(winreg.QueryValueEx(k, "Path")[0]))
            except OSError:
                pass
        os.environ["PATH"] = os.pathsep.join([os.environ.get("PATH", "")] + parts)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg not found. Install it (Windows: winget install ffmpeg) "
                           "and restart the terminal.")


def ffmpeg(*args):
    _ensure_ffmpeg_on_path()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def duration(path):
    _ensure_ffmpeg_on_path()
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True, check=True)
    return float(out.stdout.strip())


def cut_wav(src, dst, start, length, channel=None):
    args = ["-ss", str(start), "-t", str(length), "-i", str(src)]
    args += ["-af", f"pan=mono|c0=c{channel}"] if channel is not None else ["-ac", "1"]
    args += ["-ar", "16000", str(dst)]
    ffmpeg(*args)


# ------------------------------------------------------------ models (loaded once)

_whisper = _diarizer = _embedder = None
_whisper_size = None
# one lock per model, so a background preload and a user click never load the same model twice
_locks = {"whisper": threading.Lock(), "diarizer": threading.Lock(), "embedder": threading.Lock()}

# Speaker separation looks at the audio through a 10 s window moved forward in steps of
# DIARIZE_STEP x 10 s. pyannote's default is 0.1 (1 s steps), which is slower than real time
# on a CPU. 0.25 (2.5 s steps) measured ~2.5x faster with the same speakers found;
# 0.5 was faster still but invented an extra speaker on short clips.
DIARIZE_STEP = float(os.environ.get("DIARIZE_STEP", "0.25"))


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def whisper(size):
    global _whisper, _whisper_size
    with _locks["whisper"]:
        if _whisper is None or _whisper_size != size:
            from faster_whisper import WhisperModel
            d = device()
            print(f"Loading Whisper {size} on {d}...")
            _whisper = WhisperModel(size, device=d,
                                    compute_type="float16" if d == "cuda" else "int8")
            _whisper_size = size
    return _whisper


def hf_token():
    t = os.environ.get("HF_TOKEN")
    if not t:
        sys.exit("Set HF_TOKEN (Hugging Face token) for speaker separation.")
    return t


def _from_pretrained(cls, name):
    """pyannote 4.x uses token=, 3.x uses use_auth_token=."""
    try:
        return cls.from_pretrained(name, token=hf_token())
    except TypeError:
        return cls.from_pretrained(name, use_auth_token=hf_token())


def diarizer():
    global _diarizer
    with _locks["diarizer"]:
        if _diarizer is None:
            import torch
            from pyannote.audio import Pipeline
            pipe = _from_pretrained(Pipeline, "pyannote/speaker-diarization-3.1")
            pipe.to(torch.device(device()))
            seg = getattr(pipe, "_segmentation", None)
            if seg is not None and hasattr(seg, "duration") and device() == "cpu":
                seg.step = DIARIZE_STEP * seg.duration
            _diarizer = pipe
    return _diarizer


def embedder():
    """Same voice-embedding model the diarization pipeline uses."""
    global _embedder
    with _locks["embedder"]:
        if _embedder is None:
            import torch
            from pyannote.audio import Inference, Model
            m = _from_pretrained(Model, "pyannote/wespeaker-voxceleb-resnet34-LM")
            inf = Inference(m, window="whole")
            inf.to(torch.device(device()))
            _embedder = inf
    return _embedder


def preload(whisper_size, speakers=True):
    """Load the models ahead of time (e.g. when the app starts) so the first click is fast."""
    whisper(whisper_size)
    if speakers and os.environ.get("HF_TOKEN"):
        diarizer()
        embedder()


def audio_dict(wav):
    """Give pyannote the samples directly (no need for its own audio decoder)."""
    import torch
    return {"waveform": torch.from_numpy(load_wav(wav)).unsqueeze(0), "sample_rate": 16000}


def diarize(wav, max_speakers):
    """Returns (annotation, embeddings) for pyannote 3.x and 4.x."""
    import pyannote.audio
    pipe, audio = diarizer(), audio_dict(wav)
    extra = {} if int(pyannote.audio.__version__.split(".")[0]) >= 4 else {"return_embeddings": True}
    out = pipe(audio, min_speakers=1, max_speakers=max_speakers, **extra)
    if isinstance(out, tuple):                       # pyannote 3.x
        return out
    if hasattr(out, "speaker_diarization"):          # pyannote 4.x DiarizeOutput
        return out.speaker_diarization, out.speaker_embeddings
    return out, None                                 # plain Annotation, no embeddings


def voice_print(wav):
    return np.asarray(embedder()(audio_dict(wav))).reshape(-1)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


# ------------------------------------------------------------ transcription

def load_wav(wav):
    """Read the 16 kHz mono 16-bit wav made by ffmpeg into float32 samples.
    (Passing samples instead of a path avoids faster-whisper's own decoder, which
    breaks with newer versions of the 'av' package.)"""
    import wave
    with wave.open(str(wav), "rb") as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(wav, size, language):
    segs, _ = whisper(size).transcribe(load_wav(wav), language=language,
                                       vad_filter=True, beam_size=5)
    return [{"start": s.start, "end": s.end, "text": s.text.strip()}
            for s in segs if s.text.strip()]


def label_chunk_one_mic(wav, part, args, shop_print):
    # speech-to-text and speaker separation are independent: run them at the same time
    # (measured ~25% faster than one after the other on a 4-core CPU)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_text = pool.submit(transcribe, wav, args.whisper_model, args.language)
        f_diar = pool.submit(diarize, wav, args.max_speakers)
        segments = f_text.result()
        diar, embeddings = f_diar.result()
    if not segments:
        return []

    speakers = diar.labels()
    turns = [(t.start, t.end, spk) for t, _, spk in diar.itertracks(yield_label=True)]

    # who is the shopkeeper in this chunk?
    talk = {s: sum(e - b for b, e, sp in turns if sp == s) for s in speakers}
    shop = None
    if shop_print is not None and embeddings is not None and len(speakers):
        sims = {s: cosine(shop_print, embeddings[i]) for i, s in enumerate(speakers)
                if not np.isnan(embeddings[i]).any()}
        if sims:
            best = max(sims, key=sims.get)
            if sims[best] >= args.match_threshold:
                shop = best
    if shop is None and talk:
        shop = max(talk, key=talk.get)  # fallback: talks the most

    names, letter = {shop: "SHOPKEEPER"}, ord("A")
    for seg in segments:
        best, best_ov = None, 0.0
        for b, e, sp in turns:
            ov = min(seg["end"], e) - max(seg["start"], b)
            if ov > best_ov:
                best, best_ov = sp, ov
        if best is None:
            seg["speaker"] = "UNKNOWN"
            continue
        if best not in names:
            names[best] = f"CUSTOMER_{part}{chr(letter)}"
            letter += 1
        seg["speaker"] = names[best]
    return segments


def label_chunk_two_mic(src, start, length, tmp, args):
    """Left = shopkeeper lapel mic, right = counter mic (customers)."""
    out = []
    for ch, who in ((0, "SHOPKEEPER"), (1, "CUSTOMER")):
        wav = Path(tmp) / f"ch{ch}.wav"
        cut_wav(src, wav, start, length, channel=ch)
        for s in transcribe(wav, args.whisper_model, args.language):
            out.append({**s, "speaker": who})
    # Note: counter mic also hears the shopkeeper; drop customer lines that duplicate him
    shop_times = [(s["start"], s["end"]) for s in out if s["speaker"] == "SHOPKEEPER"]
    def mostly_shop(s):
        ov = sum(max(0, min(s["end"], e) - max(s["start"], b)) for b, e in shop_times)
        return ov > 0.6 * (s["end"] - s["start"])
    out = [s for s in out if s["speaker"] == "SHOPKEEPER" or not mostly_shop(s)]
    return sorted(out, key=lambda s: s["start"])


def fmt(lines, offset):
    rows = []
    for l in lines:
        t = int(l["start"] + offset)
        rows.append(f"[{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}] {l['speaker']}: {l['text']}")
    return "\n".join(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--shopkeeper-sample", help="30-60 sec wav/mp3 of only the shopkeeper talking")
    p.add_argument("--two-mic", action="store_true",
                   help="stereo file: left=shopkeeper lapel mic, right=counter mic")
    p.add_argument("--language", default=None, help="'hi' for Hindi/Hinglish; default auto")
    p.add_argument("--whisper-model", default="large-v3")
    p.add_argument("--chunk-minutes", type=float, default=20)
    p.add_argument("--max-speakers", type=int, default=6, help="max people talking in one chunk")
    p.add_argument("--match-threshold", type=float, default=0.5,
                   help="voice similarity needed to accept a speaker as the shopkeeper")
    p.add_argument("--out", default="transcripts")
    args = p.parse_args()

    files = sorted(f for f in Path(args.folder).iterdir() if f.suffix.lower() in AUDIO_EXT)
    if not files:
        sys.exit("No audio files found.")
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    shop_print = None
    if args.shopkeeper_sample and not args.two_mic:
        with tempfile.TemporaryDirectory() as tmp:
            w = Path(tmp) / "sample.wav"
            ffmpeg("-i", args.shopkeeper_sample, "-ac", "1", "-ar", "16000", str(w))
            shop_print = voice_print(w)
        print("Shopkeeper voice sample loaded.")
    elif not args.two_mic:
        print("No shopkeeper sample: will assume the person talking most is the shopkeeper.")

    chunk = args.chunk_minutes * 60
    for f in files:
        total = duration(f)
        n_parts = max(1, int(np.ceil(total / chunk)))
        print(f"{f.name}: {total / 60:.1f} min, {n_parts} part(s)")
        for i in range(n_parts):
            start = i * chunk
            with tempfile.TemporaryDirectory() as tmp:
                if args.two_mic:
                    lines = label_chunk_two_mic(f, start, chunk, tmp, args)
                else:
                    wav = Path(tmp) / "chunk.wav"
                    cut_wav(f, wav, start, chunk)
                    lines = label_chunk_one_mic(wav, i + 1, args, shop_print)
            path = out_dir / f"{f.stem}_part{i + 1:02d}.txt"
            path.write_text(fmt(lines, start), encoding="utf-8")
            n_cust = len({l["speaker"] for l in lines if l["speaker"].startswith("CUSTOMER")})
            print(f"   part {i + 1}: {len(lines)} lines, ~{n_cust} customer voice(s) -> {path.name}")


if __name__ == "__main__":
    main()
