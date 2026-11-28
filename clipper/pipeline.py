"""End-to-end pipeline: link -> download -> transcript + hype signal -> AI pick -> 9:16 shorts."""
from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import dataclasses
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy.io import wavfile

from clipper import effects as FX
from clipper import reframe as RF

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / "workspace"

Progress = Callable[[str, float, str], None]  # (stage, fraction 0..1, message)


def _noop(stage: str, frac: float, msg: str) -> None:
    print(f"[{stage} {frac:4.0%}] {msg}")


# --------------------------------------------------------------------------- tools

_FFMPEG: Optional[str] = None


def find_ffmpeg() -> str:
    global _FFMPEG
    if _FFMPEG:
        return _FFMPEG
    exe = shutil.which("ffmpeg")
    if not exe and os.environ.get("LOCALAPPDATA"):
        hits = glob.glob(os.path.join(os.environ["LOCALAPPDATA"], "Microsoft", "WinGet", "Packages",
                                      "Gyan.FFmpeg*", "*", "bin", "ffmpeg.exe"))
        exe = hits[0] if hits else None
    if not exe:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    if not exe:
        raise RuntimeError("FFmpeg not found. Install it (Windows: `winget install Gyan.FFmpeg`).")
    _FFMPEG = exe
    return exe


def _ffmpeg(args: list[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    return subprocess.run([find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y", *args],
                          cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")


_ENCODER: Optional[list[str]] = None


def video_encoder() -> list[str]:
    """Use NVIDIA NVENC if it works on this machine, otherwise libx264."""
    global _ENCODER
    if _ENCODER is None:
        test = _ffmpeg(["-f", "lavfi", "-i", "color=s=256x256:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"])
        _ENCODER = (["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "21", "-b:v", "0"]
                    if test.returncode == 0 else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"])
    return _ENCODER


# --------------------------------------------------------------------------- data

@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Clip:
    start: float
    end: float
    title: str
    hook: str = ""
    reason: str = ""
    score: int = 0
    file: str = ""
    # edit spec (decided by the same Gemini call; validated by effects.sanitize)
    pacing: str = "normal"
    grade: str = "none"
    camera: str = "static"
    caption_style: str = "pop"
    emphasis: list = field(default_factory=list)
    effects: list = field(default_factory=list)
    framing: str = ""               # how the 9:16 frame was built (shown in the UI)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Settings:
    num_shorts: int = 5
    min_len: int = 20
    max_len: int = 60
    max_height: int = 1080
    layout: str = "blur"            # blur | crop | fit | split | speaker
    captions: bool = True
    hook_overlay: bool = True
    use_chat: bool = True
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    instructions: str = ""          # extra guidance for the AI, e.g. "funny moments only"
    whisper_model: str = "small"    # fallback transcription when YouTube has no captions
    effects: str = "auto"           # auto (AI decides per clip) | subtle | off
    sfx: bool = True                # sound accents
    progress_bar: bool = True
    density: str = "high"           # normal | high | max  — how often effects appear
    speed: float = 1.0              # 1.0-1.15 playback speed-up (pitch preserved)
    mirror: bool = False            # horizontal flip
    # split layout (webcam top / gameplay bottom), coordinates on a 1920x1080 frame
    cam_x: int = 40
    cam_y: int = 720
    cam_w: int = 420
    cam_h: int = 300
    cam_out_h: int = 672


@dataclass
class Result:
    video_id: str
    title: str
    url: str
    duration: float
    out_dir: str
    clips: list[Clip] = field(default_factory=list)
    used_ai: bool = False
    transcript_source: str = ""
    notes: list[str] = field(default_factory=list)

    def save(self) -> None:
        d = asdict(self)
        Path(self.out_dir, "results.json").write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def load(path: Path) -> "Result":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d["clips"] = [Clip(**c) for c in d["clips"]]
        return Result(**d)


# --------------------------------------------------------------------------- download

def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:80] or "video"


def pick_sub_lang(info: dict) -> Optional[str]:
    """Prefer manual subs in the video's language, then auto captions in its original language."""
    subs = sorted(k for k in (info.get("subtitles") or {}) if k != "live_chat")
    auto = set(info.get("automatic_captions") or {})
    lang = info.get("language") or ""
    base = lang.split("-")[0]
    if base:
        for k in subs:
            if k == lang or k.split("-")[0] == base:
                return k
        for k in (f"{base}-orig", lang, base):
            if k in auto:
                return k
    orig = sorted(k for k in auto if k.endswith("-orig"))
    if orig:
        return orig[0]
    if subs:
        return subs[0]
    return "en" if "en" in auto else None


def download(source: str, settings: Settings, progress: Progress = _noop) -> tuple[Path, dict]:
    """Download video (+captions, +live chat). Returns (work_dir, info). Local files are used in place."""
    WORKSPACE.mkdir(exist_ok=True)
    if os.path.isfile(source):
        p = Path(source).resolve()
        d = WORKSPACE / _safe(p.stem)
        d.mkdir(exist_ok=True)
        info = {"id": _safe(p.stem), "title": p.stem, "webpage_url": "", "_video": str(p)}
        return d, info

    import yt_dlp

    base = {"quiet": True, "no_warnings": True, "noplaylist": True, "noprogress": True,
            "ffmpeg_location": str(Path(find_ffmpeg()).parent)}
    progress("download", 0.0, "Reading video info…")
    with yt_dlp.YoutubeDL(base) as ydl:
        info = ydl.extract_info(source, download=False)
    d = WORKSPACE / _safe(f"{info.get('extractor_key', 'web')}_{info['id']}")
    d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").write_text(json.dumps({k: info.get(k) for k in
                                             ("id", "title", "duration", "webpage_url", "language",
                                              "description", "uploader")}, ensure_ascii=False, indent=2),
                                 encoding="utf-8")

    def finished_video() -> Optional[Path]:
        # only the final merged file counts — not partial (.part) or per-stream (vod.f137.mp4) files
        return next((d / f"vod.{ext}" for ext in ("mp4", "mkv", "webm") if (d / f"vod.{ext}").exists()), None)

    if finished_video():
        progress("download", 1.0, "Video already downloaded — reusing it.")
        info["_video"] = str(finished_video())
        return d, info

    sub_lang = pick_sub_lang(info)
    langs = [sub_lang] if sub_lang else []
    want_chat = settings.use_chat and "live_chat" in (info.get("subtitles") or {})

    def hook(s: dict) -> None:
        if s.get("status") == "downloading":
            total = s.get("total_bytes") or s.get("total_bytes_estimate") or 0
            got = s.get("downloaded_bytes") or 0
            frac = min(got / total, 1.0) if total else 0.0
            mb = got / 1e6
            progress("download", frac, f"Downloading {Path(s.get('filename', '')).name} — {mb:,.0f} MB")

    h = settings.max_height
    opts = {**base,
            "format": f"bv*[height<={h}]+ba/b[height<={h}]/bv*+ba/b",
            "merge_output_format": "mp4",
            "outtmpl": str(d / "vod.%(ext)s"),
            "writesubtitles": bool(langs),
            "writeautomaticsub": bool(langs),
            "subtitleslangs": langs,
            "subtitlesformat": "json3/srv3/vtt/best",
            "progress_hooks": [hook],
            # resilience against YouTube dropping long connections (WinError 10054 etc.)
            "http_chunk_size": 10 * 1024 * 1024,   # many short requests instead of one long stream
            "retries": 20, "fragment_retries": 20, "extractor_retries": 5, "file_access_retries": 5,
            "retry_sleep_functions": {"http": lambda n: min(2 ** n, 30), "fragment": lambda n: min(2 ** n, 30)},
            "socket_timeout": 30,
            "continuedl": True,                      # resume .part files
            "concurrent_fragment_downloads": 4}
    progress("download", 0.0, "Downloading video…")
    last_err = None
    for attempt in range(1, 6):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([info["webpage_url"]])
            break
        except yt_dlp.utils.DownloadError as e:
            last_err = e
            if finished_video():
                break
            progress("download", 0.0, f"Connection dropped — resuming download (attempt {attempt + 1}/5)…")
            time.sleep(5 * attempt)
    video = finished_video()
    if not video:
        raise RuntimeError(f"Download failed after several retries (network/YouTube issue): {last_err}")
    info["_video"] = str(video)

    if want_chat:  # optional extra — never fail the run because of chat
        progress("download", 1.0, "Downloading live-chat replay…")
        try:
            chat_opts = {**base, "skip_download": True, "writesubtitles": True, "subtitleslangs": ["live_chat"],
                         "outtmpl": str(d / "vod.%(ext)s"), "retries": 10, "socket_timeout": 30}
            with yt_dlp.YoutubeDL(chat_opts) as ydl:
                ydl.download([info["webpage_url"]])
        except Exception:
            pass
    progress("download", 1.0, "Download complete.")
    return d, info


# --------------------------------------------------------------------------- transcript

def parse_json3(path: Path) -> list[Word]:
    data = json.loads(path.read_text(encoding="utf-8"))
    words: list[Word] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        t0 = ev.get("tStartMs", 0) / 1000
        t_end = t0 + ev.get("dDurationMs", 0) / 1000
        items = [(t0 + s.get("tOffsetMs", 0) / 1000, s.get("utf8", "").strip())
                 for s in segs if s.get("utf8", "").strip()]
        for i, (st, txt) in enumerate(items):
            nxt = items[i + 1][0] if i + 1 < len(items) else t_end
            parts = txt.split()
            span = max(nxt - st, 0.05 * len(parts))
            for j, p in enumerate(parts):
                words.append(Word(st + span * j / len(parts), st + span * (j + 1) / len(parts), p))
    return _clean_words(words)


def parse_vtt(path: Path) -> list[Word]:
    """Fallback for plain VTT: spread each cue's words evenly over the cue."""
    words: list[Word] = []
    ts = r"(\d+):(\d{2}):(\d{2})\.(\d{3})"
    to_s = lambda m: int(m[0]) * 3600 + int(m[1]) * 60 + int(m[2]) + int(m[3]) / 1000
    lines = path.read_text(encoding="utf-8").splitlines()
    seen = set()
    for i, line in enumerate(lines):
        m = re.match(ts + r"\s+-->\s+" + ts, line)
        if not m:
            continue
        a, b = to_s(m.groups()[:4]), to_s(m.groups()[4:])
        text = []
        for l in lines[i + 1:]:
            if not l.strip():
                break
            text.append(re.sub(r"<[^>]+>", "", l))
        text = " ".join(text).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        parts = text.split()
        for j, p in enumerate(parts):
            words.append(Word(a + (b - a) * j / len(parts), a + (b - a) * (j + 1) / len(parts), p))
    return _clean_words(words)


def _drop_junk(words: list[Word]) -> list[Word]:
    """Remove caption artifacts: '>>' speaker markers, '[ __ ]' bleeps, [Music]/[Applause] tags."""
    out = []
    for w in words:
        t = w.text.strip()
        if re.fullmatch(r"\[.*\]|\(.*\)", t) or not re.sub(r"[\W_]", "", t):
            continue
        w.text = t.strip("[]")
        out.append(w)
    return out


def _clean_words(words: list[Word]) -> list[Word]:
    words = _drop_junk(words)
    words.sort(key=lambda w: w.start)
    out: list[Word] = []
    for w in words:
        if out and abs(out[-1].start - w.start) < 0.01 and out[-1].text == w.text:
            continue
        out.append(w)
    for i, w in enumerate(out):
        nxt = out[i + 1].start if i + 1 < len(out) else w.end
        w.end = max(w.start + 0.05, min(w.end, nxt if nxt > w.start else w.end, w.start + 1.2))
    return out


def transcribe_whisper(audio_wav: Path, model_size: str, progress: Progress, duration: float) -> list[Word]:
    from faster_whisper import WhisperModel
    progress("transcript", 0.0, f"No captions on the video — transcribing with Whisper ({model_size}, CPU)…")
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(audio_wav), word_timestamps=True, vad_filter=True)
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            if w.word.strip():
                words.append(Word(float(w.start), float(w.end), w.word.strip()))
        if duration:
            progress("transcript", min(seg.end / duration, 1.0), f"Transcribing… {seg.end / 60:.1f} / {duration / 60:.1f} min")
    return _clean_words(words)


def load_transcript(work_dir: Path, audio_wav: Path, settings: Settings, progress: Progress,
                    duration: float) -> tuple[list[Word], str]:
    cache = work_dir / "words.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        return _drop_junk([Word(**w) for w in d["words"]]), d["source"]
    words, source = [], ""
    for p in sorted(work_dir.glob("vod.*.json3")):
        words, source = parse_json3(p), f"YouTube captions ({p.suffixes[-2].strip('.')})"
        break
    if not words:
        for p in sorted(work_dir.glob("vod.*.vtt")):
            words, source = parse_vtt(p), "YouTube captions (vtt)"
            break
    if not words:
        try:
            words, source = transcribe_whisper(audio_wav, settings.whisper_model, progress, duration), "Whisper"
        except ImportError:
            return [], "none (install faster-whisper for videos without captions)"
    cache.write_text(json.dumps({"source": source, "words": [asdict(w) for w in words]}, ensure_ascii=False),
                     encoding="utf-8")
    return words, source


# --------------------------------------------------------------------------- hype signal

def extract_audio(video: Path, wav: Path) -> None:
    if wav.exists():
        return
    r = _ffmpeg(["-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)])
    if r.returncode != 0:
        raise RuntimeError(f"Audio extraction failed: {r.stderr[-500:]}")


def _z(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-6) if len(x) else x


def hype_curve(wav: Path, chat_file: Optional[Path]) -> tuple[np.ndarray, bool]:
    """Per-second hype score: loudness z-score, blended 60/40 with chat velocity when chat exists."""
    sr, audio = wavfile.read(str(wav))
    n = len(audio) // sr
    loud = np.empty(n, dtype=np.float32)
    block = 600
    for s in range(0, n, block):
        e = min(n, s + block)
        a = audio[s * sr:e * sr].astype(np.float32).reshape(e - s, sr)
        loud[s:e] = 20 * np.log10(np.sqrt(np.mean(a ** 2, axis=1)) + 1.0)
    hype = _z(loud)

    has_chat = False
    if chat_file and chat_file.exists():
        chat = np.zeros(n, dtype=np.float32)
        with open(chat_file, encoding="utf-8") as f:
            for line in f:
                try:
                    off = json.loads(line).get("replayChatItemAction", {}).get("videoOffsetTimeMsec")
                except json.JSONDecodeError:
                    continue
                if off is not None and 0 <= int(off) // 1000 < n:
                    chat[int(off) // 1000] += 1
        if chat.max() > 0:
            has_chat = True
            # chat lags the moment by a few seconds — shift it back
            chat = np.roll(chat, -5)
            hype = 0.6 * _z(chat) + 0.4 * hype
    k = 9
    return np.convolve(hype, np.ones(k) / k, mode="same"), has_chat


# --------------------------------------------------------------------------- selection

def _fmt(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def transcript_lines(words: list[Word], hype: np.ndarray) -> list[str]:
    """Group words into ~sentence lines tagged with start/end seconds and average hype."""
    lines, cur = [], []

    def flush():
        if not cur:
            return
        a, b = cur[0].start, cur[-1].end
        seg = hype[int(a):max(int(b), int(a) + 1)] if len(hype) else []
        h = float(np.mean(seg)) if len(seg) else 0.0
        lines.append(f"[{a:.1f}-{b:.1f}] (hype {h:+.1f}) " + " ".join(w.text for w in cur))
        cur.clear()

    for w in words:
        if cur and (w.start - cur[-1].end > 1.2 or w.start - cur[0].start > 12 or
                    (cur[-1].text[-1:] in ".?!" and w.start - cur[0].start > 3)):
            flush()
        cur.append(w)
    flush()
    return lines


FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]


def ai_select(info: dict, words: list[Word], hype: np.ndarray, settings: Settings,
              has_chat: bool) -> list[Clip]:
    from google import genai
    from google.genai import types
    from pydantic import BaseModel

    class Fx(BaseModel):
        type: str
        start: float
        end: float
        text: str

    class Pick(BaseModel):
        start: float
        end: float
        title: str
        hook: str
        reason: str
        score: int

    class PickEdit(Pick):
        pacing: str
        grade: str
        camera: str
        caption_style: str
        emphasis_words: list[str]
        effects: list[Fx]

    with_fx = settings.effects != "off"
    schema = PickEdit if with_fx else Pick

    lines = transcript_lines(words, hype)
    signal = "audio loudness + live-chat activity" if has_chat else "audio loudness"
    prompt = f"""You are a top short-form video editor (YouTube Shorts / TikTok / Reels).
Pick the {settings.num_shorts} BEST moments from this video to publish as standalone vertical shorts.

A great short:
- hooks the viewer in the first 2 seconds (a bold claim, a question, a reaction, a punchline setup),
- is self-contained: makes sense with zero context, starts at the beginning of a sentence and ends right after the payoff,
- has a clear payoff: insight, joke, surprise, strong emotion, drama, a clutch play, a quotable line,
- is between {settings.min_len} and {settings.max_len} seconds long.
Moments must not overlap. Spread picks across the video if quality is similar.

Each transcript line is: [start-end seconds] (hype score) text.
"hype" is a z-score of {signal}; high positive values (> +1) mean the moment is loud/exciting — a useful
hint, especially for gaming/streams, but content quality matters most.
{('Extra instructions from the creator: ' + settings.instructions) if settings.instructions.strip() else ''}

For each pick return:
- start, end: seconds, taken from the transcript timestamps,
- title: catchy short title (max 60 chars), in the video's language,
- hook: punchy on-screen text for the first seconds (max 7 words), in the video's language,
- reason: one sentence on why it will perform,
- score: predicted virality 1-100.
Sort by score, best first.
{FX.prompt_section(settings.density) if with_fx else ''}
VIDEO TITLE: {info.get('title', '')}
CHANNEL: {info.get('uploader', '')}
DESCRIPTION: {(info.get('description') or '')[:800]}
DURATION: {info.get('duration') or len(hype)} seconds

TRANSCRIPT:
""" + "\n".join(lines)

    client = genai.Client(api_key=settings.gemini_api_key,
                          http_options=types.HttpOptions(timeout=240_000))
    models = list(dict.fromkeys([settings.gemini_model, *FALLBACK_MODELS]))
    last_err = None
    for model in models:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model, contents=prompt,
                    config=types.GenerateContentConfig(response_mime_type="application/json",
                                                       response_schema=list[schema], temperature=0.4))
                picks = resp.parsed or [schema(**p) for p in json.loads(resp.text)]
                settings.gemini_model = model
                clips = []
                for p in picks:
                    c = Clip(p.start, p.end, p.title, p.hook, p.reason, int(p.score))
                    if with_fx:
                        c.pacing, c.grade, c.camera = p.pacing, p.grade, p.camera
                        c.caption_style, c.emphasis = p.caption_style, list(p.emphasis_words)
                        c.effects = [f.model_dump() for f in p.effects]
                    clips.append(c)
                return clips
            except Exception as e:
                last_err = e
                msg = str(e)
                if any(k in msg for k in ("404", "NOT_FOUND", "not supported", "503", "UNAVAILABLE")):
                    break  # model gone or overloaded -> try the next one
                time.sleep(8)  # rate limit / transient
    raise RuntimeError(f"Gemini request failed: {last_err}")


def hype_select(hype: np.ndarray, settings: Settings) -> list[Clip]:
    """Fallback (no AI): top non-overlapping hype peaks, as in the original scout script."""
    h = hype.copy()
    n = len(h)
    length = int(np.clip(45, settings.min_len, settings.max_len))
    clips = []
    for _ in range(settings.num_shorts):
        if n == 0:
            break
        peak = int(np.argmax(h))
        if h[peak] < -100:
            break
        start = max(0, min(peak - length // 2, n - length))
        end = min(n, start + length)
        c = Clip(float(start), float(end), f"Highlight at {_fmt(peak)}", "",
                 f"Hype peak ({hype[peak]:+.1f})", int(np.clip(50 + 15 * hype[peak], 1, 99)))
        c.pacing = "hype" if hype[peak] > 1.5 else "normal"
        c.effects = [{"type": "punch_zoom", "start": peak - 0.3, "end": peak + 0.9, "text": ""}]
        if c.pacing == "hype":
            c.effects.append({"type": "sfx_boom", "start": peak - 0.3, "end": peak + 0.9, "text": ""})
        clips.append(c)
        h[max(0, start - 30):min(n, end + 30)] = -999
    return clips


def refine(clips: list[Clip], words: list[Word], duration: float, settings: Settings,
           hype: Optional[np.ndarray] = None) -> list[Clip]:
    """Snap to word boundaries, enforce length limits, drop overlaps."""
    starts = np.array([w.start for w in words]) if words else np.array([])
    out: list[Clip] = []
    for c in sorted(clips, key=lambda c: -c.score):
        s, e = max(0.0, float(c.start)), min(duration, float(c.end))
        if e <= s:
            continue
        if len(starts):
            i = int(np.argmin(np.abs(starts - s)))
            if abs(starts[i] - s) < 2.5:
                s = max(0.0, words[i].start - 0.15)
            j = int(np.argmin(np.abs(np.array([w.end for w in words]) - e)))
            if abs(words[j].end - e) < 2.5 and words[j].end > s:
                e = min(duration, words[j].end + 0.35)
        if e - s < settings.min_len:
            e = min(duration, s + settings.min_len)
            s = max(0.0, e - settings.min_len)
        if e - s > settings.max_len:
            e = s + settings.max_len
        if any(s < o.end and e > o.start for o in out):
            continue
        c.start, c.end = round(s, 2), round(e, 2)
        FX.sanitize(c, settings.effects, settings.density)        # validate the LLM's plan
        FX.autofill(c, words, hype, settings.density, settings.effects)  # fill gaps locally (0 tokens)
        FX.sanitize(c, settings.effects, settings.density)        # re-validate the merged plan
        out.append(c)
        if len(out) >= settings.num_shorts:
            break
    return out


# --------------------------------------------------------------------------- rendering

def _ass_time(t: float) -> str:
    t = max(0.0, t)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _ass_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace("{", "(").replace("}", ")").replace("\n", " ")


_CAPTION_STYLES = {
    # name: (style fields up to Alignment, words per chunk, max chars, active-word override, emphasis colour)
    "pop":   ("Cap,Arial Black,86,&H00FFFFFF,&H0000E5FF,&H00000000,&H80000000,-1,0,0,0,100,100,1,0,1,7,3,2",
              3, 18, "\\c&H0000E5FF&\\fscx116\\fscy116\\t(0,90,\\fscx108\\fscy108)", "&H004DFF66&"),
    "neon":  ("Cap,Arial Black,84,&H00FFFFFF,&H0014FF39,&H00102A00,&H80000000,-1,0,0,0,100,100,1,0,1,7,2,2",
              3, 18, "\\c&H0014FF39&\\3c&H00003A0A&\\blur1\\fscx110\\fscy110", "&H00FF8AE0&"),
    "boxed": ("Cap,Arial,70,&H00FFFFFF,&H0000E5FF,&HB0000000,&HB0000000,-1,0,0,0,100,100,0,0,3,14,0,2",
              4, 24, "\\c&H0000E5FF&", "&H004DFF66&"),
    "clean": ("Cap,Arial,64,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,3,1,2",
              5, 30, "", "&H0080E5FF&"),
}


def _norm(w: str) -> str:
    return re.sub(r"[^\w]", "", w.lower())


def build_ass(clip: Clip, words: list[Word], settings: Settings) -> str:
    cap_margin = 520 if settings.layout != "split" else 1160
    style, per_chunk, max_chars, active, emph_col = _CAPTION_STYLES.get(clip.caption_style,
                                                                        _CAPTION_STYLES["pop"])
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: {style},70,70,{cap_margin},1
Style: Hook,Arial Black,68,&H00000000,&H00FFFFFF,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,3,18,0,8,90,90,230,1
""" + "\n".join(FX.ASS_STYLES) + """

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    dur = clip.duration
    if settings.hook_overlay and clip.hook.strip():
        ev.append(f"Dialogue: 1,{_ass_time(0)},{_ass_time(min(3.5, dur))},Hook,,0,0,0,,"
                  f"{{\\fad(150,250)}}{_ass_escape(clip.hook.upper())}")
    if settings.captions:
        emph = {_norm(w) for e in clip.emphasis for w in e.split()}
        upper = clip.caption_style != "clean"
        ws = [w for w in words if w.end > clip.start and w.start < clip.end]
        chunks, cur = [], []
        for w in ws:
            if cur and (len(cur) >= per_chunk or sum(len(x.text) + 1 for x in cur) + len(w.text) > max_chars
                        or w.start - cur[-1].end > 0.6 or cur[-1].text[-1:] in ".?!,"):
                chunks.append(cur)
                cur = []
            cur.append(w)
        if cur:
            chunks.append(cur)

        def word(x: Word, is_active: bool) -> str:
            t = _ass_escape(x.text.upper() if upper else x.text)
            if is_active and active:
                return f"{{{active}}}{t}{{\\r}}"
            if _norm(x.text) in emph:
                return f"{{\\c{emph_col}}}{t}{{\\r}}"
            return t

        for ci, ch in enumerate(chunks):
            chunk_end = ch[-1].end
            if ci + 1 < len(chunks):
                chunk_end = min(max(chunk_end, ch[-1].end + 0.3), chunks[ci + 1][0].start)
            if not active:  # calm style: one event per chunk, no word-by-word flicker
                a, b = ch[0].start - clip.start, chunk_end - clip.start
                if b > 0 and a < dur:
                    ev.append(f"Dialogue: 0,{_ass_time(a)},{_ass_time(min(b, dur))},Cap,,0,0,0,,"
                              f"{{\\fad(80,0)}}{' '.join(word(x, False) for x in ch)}")
                continue
            for i, w in enumerate(ch):
                a = w.start - clip.start
                b = (ch[i + 1].start if i + 1 < len(ch) else chunk_end) - clip.start
                if b <= 0 or a >= dur:
                    continue
                text = " ".join(word(x, k == i) for k, x in enumerate(ch))
                ev.append(f"Dialogue: 0,{_ass_time(a)},{_ass_time(min(b, dur))},Cap,,0,0,0,,{text}")
    hook_until = min(3.5, dur) if (settings.hook_overlay and clip.hook.strip()) else 0.0
    ev += FX.ass_events(clip, _ass_time, _ass_escape, hook_until)
    if settings.progress_bar:
        ev.append(FX.progress_bar_event(dur, _ass_time))
    return head + "\n".join(ev) + "\n"


def _layout_filter(settings: Settings) -> str:
    if settings.layout == "crop":
        return "[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,setsar=1[v0]"
    if settings.layout == "fit":
        return ("[0:v]scale=1080:1920:force_original_aspect_ratio=decrease,"
                "pad=1080:1920:(ow-iw)/2:(oh-ih)/2:black,setsar=1[v0]")
    if settings.layout == "split":
        ch = settings.cam_out_h - settings.cam_out_h % 2
        gh = 1920 - ch
        gw = min(1920, int(round(1080 * 1080 / gh / 2)) * 2)
        gx = (1920 - gw) // 2
        return (f"[0:v]scale=1920:1080,split[s1][s2];"
                f"[s1]crop={settings.cam_w}:{settings.cam_h}:{settings.cam_x}:{settings.cam_y},"
                f"scale=1080:{ch}:force_original_aspect_ratio=increase,crop=1080:{ch}[cam];"
                f"[s2]crop={gw}:1080:{gx}:0,scale=1080:{gh}[game];"
                f"[cam][game]vstack=inputs=2,setsar=1[v0]")
    # blur: blurred cover background + full frame centered
    return ("[0:v]split[bga][bgb];"
            "[bga]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=12:3,"
            "scale=1080:1920,eq=brightness=-0.08[bg];"
            "[bgb]scale=1080:1920:force_original_aspect_ratio=decrease[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2,setsar=1[v0]")


def render_clip(video: Path, clip: Clip, words: list[Word], settings: Settings, out_dir: Path, idx: int,
                with_effects: bool = True) -> Path:
    global _ENCODER
    name = f"short_{idx:02d}"
    out = out_dir / f"{name}.mp4"
    graph = None
    if settings.layout == "speaker":
        try:
            track = RF.analyze(find_ffmpeg(), video, clip.start, clip.duration)
        except Exception as e:
            track, clip.framing = None, f"speaker tracking failed ({e}) — blurred background"
        if track and track.face_ratio >= 0.25:
            RF.write_sendcmd(track, out_dir / f"{name}.cmd")
            graph = RF.layout_filter(track, f"{name}.cmd",
                                     _layout_filter(dataclasses.replace(settings, layout="blur")))
            tracked = float(track.crop_on.mean())
            clip.framing = (f"speaker-tracked full screen ({tracked:.0%} of the clip; "
                            f"shots without a speaker shown in full)")
        elif track:
            clip.framing = f"few faces ({track.face_ratio:.0%}) — blurred background"
        elif not clip.framing:
            clip.framing = "source not wide — blurred background"
    if graph is None:
        lay = "blur" if settings.layout == "speaker" else settings.layout
        graph = _layout_filter(dataclasses.replace(settings, layout=lay))
    fx_chain = FX.video_chain(clip) if with_effects else ""
    if settings.mirror and with_effects:
        fx_chain = "hflip" + ("," + fx_chain if fx_chain else "")
    graph += f";[v0]{fx_chain or 'null'}[v1]"
    (out_dir / f"{name}.ass").write_text(build_ass(clip, words, settings), encoding="utf-8")
    speed = min(max(settings.speed, 1.0), 1.25) if with_effects else 1.0
    graph += f";[v1]ass={name}.ass" + (f",setpts=PTS/{speed:.3f}" if speed != 1.0 else "") + "[v]"
    sfx_inputs, audio_graph = FX.audio_plan(clip, find_ffmpeg()) if (with_effects and settings.sfx) else ([], "")
    tempo = f",atempo={speed:.3f}" if speed != 1.0 else ""
    if audio_graph:
        graph += ";" + audio_graph[:-3] + tempo + "[a]"
    elif tempo:
        audio_graph = f"[0:a]anull{tempo}[a]"
        graph += ";" + audio_graph
    args = ["-ss", f"{clip.start:.2f}", "-t", f"{clip.duration:.2f}", "-i", str(video), *sfx_inputs,
            "-filter_complex", graph, "-map", "[v]", "-map", "[a]" if audio_graph else "0:a?", "-r", "30",
            *video_encoder(), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-movflags", "+faststart", out.name]
    r = _ffmpeg(args, cwd=out_dir)
    if r.returncode != 0 and "nvenc" in " ".join(video_encoder()):
        _ENCODER = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
        args = args[:args.index("-c:v")] + video_encoder() + args[args.index("-pix_fmt"):]
        r = _ffmpeg(args, cwd=out_dir)
    if r.returncode != 0:
        if with_effects and (fx_chain or audio_graph):  # guardrail: never lose a clip to an effect
            (out_dir / f"{name}.fx_error.txt").write_text(r.stderr[-3000:], encoding="utf-8")
            return render_clip(video, clip, words, settings, out_dir, idx, with_effects=False)
        raise RuntimeError(f"FFmpeg render failed for {name}: {r.stderr[-800:]}")
    return out


# --------------------------------------------------------------------------- orchestration

def run(source: str, settings: Settings, progress: Progress = _noop) -> Result:
    work_dir, info = download(source, settings, progress)
    video = Path(info["_video"])

    progress("analyze", 0.0, "Extracting audio…")
    wav = work_dir / "audio.wav"
    extract_audio(video, wav)
    chat = next(iter(work_dir.glob("vod.live_chat.json")), None) if settings.use_chat else None
    progress("analyze", 0.5, "Scoring hype (loudness" + (" + chat" if chat else "") + ")…")
    hype, has_chat = hype_curve(wav, chat)
    duration = float(info.get("duration") or len(hype))

    progress("transcript", 0.0, "Loading transcript…")
    words, source_name = load_transcript(work_dir, wav, settings, progress, duration)

    notes = []
    used_ai = False
    clips: list[Clip] = []
    if settings.gemini_api_key and words:
        progress("select", 0.2, f"Asking Gemini ({settings.gemini_model}) for the best moments…")
        try:
            clips = ai_select(info, words, hype, settings, has_chat)
            used_ai = True
            notes.append(f"Moments picked by {settings.gemini_model}.")
        except Exception as e:
            notes.append(f"AI selection failed, used hype peaks instead: {e}")
    elif not settings.gemini_api_key:
        notes.append("No Gemini API key — picked moments by audio/chat hype only.")
    else:
        notes.append(f"No transcript available ({source_name}) — picked moments by hype only.")
    if not clips:
        clips = hype_select(hype, settings)
    clips = refine(clips, words, duration, settings, hype)

    out_dir = work_dir / time.strftime("shorts_%Y%m%d_%H%M%S")
    out_dir.mkdir()
    result = Result(info["id"], info.get("title", ""), info.get("webpage_url", ""), duration, str(out_dir),
                    clips, used_ai, source_name, notes)
    for i, c in enumerate(clips, 1):
        progress("render", (i - 1) / len(clips), f"Rendering short {i}/{len(clips)}: {c.title}")
        c.file = str(render_clip(video, c, words, settings, out_dir, i))
        result.save()
    progress("render", 1.0, f"Done — {len(clips)} shorts ready.")
    result.save()
    return result


def previous_results() -> list[Path]:
    return sorted(WORKSPACE.glob("*/shorts_*/results.json"), key=lambda p: p.stat().st_mtime, reverse=True)
