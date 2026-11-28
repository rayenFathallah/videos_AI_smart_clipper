"""Auto-director: effect catalog, guardrails, and deterministic FFmpeg rendering of an LLM "edit spec".

The LLM only decides WHAT happens and WHEN (inside the same single call that picks the clips).
This module decides HOW it renders and enforces limits, so a bad response can never break a render.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

# ---------------------------------------------------------------- catalog
# type -> (min_dur, max_dur, allowed pacings, description shown to the LLM)
CALM, NORMAL, HYPE = "calm", "normal", "hype"
ALL = {CALM, NORMAL, HYPE}
CATALOG: dict[str, tuple[float, float, set, str]] = {
    # camera / motion
    "reframe":     (1.5, 6.0, ALL,            "jump-cut to a tighter, offset framing until the next sentence"),
    "punch_zoom":  (0.3, 2.0, {NORMAL, HYPE}, "sudden 1.15x zoom on a punchline, reveal or impact"),
    "zoom_in":     (1.0, 4.0, ALL,            "smooth push-in to build tension or stress a key statement"),
    "shake":       (0.2, 0.8, {HYPE},         "camera shake on an explosion, hit, scream, chaos"),
    # light / color
    "flash":       (0.1, 0.35, {HYPE},        "white flash on a hit, kill, sudden reveal"),
    "glitch":      (0.2, 0.6, {NORMAL, HYPE}, "RGB-split glitch on a fail, error, 'wait what?'"),
    "blur_pulse":  (0.3, 1.0, {NORMAL, HYPE}, "brief blur for confusion, dizziness, flashback"),
    "bw_moment":   (1.0, 5.0, ALL,            "black & white on a dramatic, poignant or serious line"),
    "color_pop":   (1.0, 4.0, ALL,            "saturation boost on an exciting or beautiful moment"),
    "dip_dark":    (0.3, 1.0, ALL,            "quick darken for a pause, a shift, an ominous beat"),
    "vignette":    (1.0, 6.0, ALL,            "dark edges to focus an intimate or intense line"),
    # graphics
    "text_pop":    (0.8, 2.5, {NORMAL, HYPE}, "big pop-up reaction text, e.g. 'NO WAY', '+$10,000' (text <= 20 chars)"),
    "lower_third": (2.0, 5.0, ALL,            "clean label for a topic, name, stat or tip (text <= 28 chars)"),
    # sound accents (only start matters)
    "sfx_whoosh":  (0.6, 0.6, ALL,            "whoosh for a transition, topic change or zoom"),
    "sfx_ding":    (1.2, 1.2, ALL,            "soft ding on a key fact, tip or 'aha'"),
    "sfx_pop":     (0.2, 0.2, {NORMAL, HYPE}, "pop to accompany a text_pop"),
    "sfx_riser":   (1.5, 1.5, {NORMAL, HYPE}, "tension riser that starts 1.5s before a reveal"),
    "sfx_boom":    (1.2, 1.2, {HYPE},         "deep bass boom on a big impact"),
}
GRADES = {"none", "vibrant", "warm", "cool", "moody", "bw"}
CAMERAS = {"static", "slow_push", "slow_pull"}
CAPTION_STYLES = {"pop", "clean", "boxed", "neon"}
# --- target spacing (seconds) between visual effects, by density and pacing
GAPS = {
    "normal": {CALM: 30.0, NORMAL: 12.0, HYPE: 7.0},
    "high":   {CALM: 9.0, NORMAL: 5.0, HYPE: 3.5},
    "max":    {CALM: 6.0, NORMAL: 3.5, HYPE: 2.5},
}


def caps(clip, density: str, intensity: str) -> tuple[int, int]:
    """Max visual effects / sound accents for this clip (scales with clip length)."""
    gap = GAPS.get(density, GAPS["high"])[clip.pacing]
    vis = math.ceil(max(clip.duration, 1) / gap * 1.35) + 1
    sfx = math.ceil(max(clip.duration, 1) / (gap * (3.0 if clip.pacing == CALM else 2.0)))
    if intensity == "subtle":
        vis, sfx = max(1, vis // 2), sfx // 2
    return vis, sfx


def prompt_section(density: str) -> str:
    g = GAPS.get(density, GAPS["high"])
    if density == "normal":
        budget = ("Only add what the content needs: calm clips often need 0-2 effects, normal 2-4, hype up to 7. "
                  "Never decorate for its own sake.")
    else:
        budget = (f"These shorts must look clearly EDITED (transformative, not re-uploaded). Aim for a visual "
                  f"accent about every {g[HYPE]:g}s for hype, {g[NORMAL]:g}s for normal, {g[CALM]:g}s for calm clips. "
                  f"Camera reframes/jump-cuts are added automatically by code, so spend your effects on what code "
                  f"cannot know: text_pop reactions and lower_third labels (use them generously, with real wording "
                  f"from the moment), sound accents, color moments, and zooms on the exact punchline words.")
    return f"""
EDITING — for each short also return an edit plan. {budget}
Tie every effect to a specific word or moment in the transcript; calm content gets gentle effects only.
- pacing: "calm" (talks, stories, podcasts, tutorials, emotional), "normal" (vlogs, commentary,
  explainers), "hype" (gaming action, reactions, comedy peaks, sports).
- grade (whole clip): none | vibrant | warm | cool | moody | bw
- camera (whole clip): static | slow_push (gentle push-in, great for calm talking heads) | slow_pull
- caption_style: pop (bold, active word highlighted, energetic) | clean (minimal white, calm/serious)
  | boxed (dark box, busy backgrounds) | neon (green highlight, gaming)
- emphasis_words: up to 5 key words spoken in the clip to color-highlight in captions.
- effects: timed accents, start/end in absolute video seconds inside the clip. Leave text "" unless needed.
""" + "\n".join(f"  - {k} ({a:g}-{b:g}s{', ' + '/'.join(sorted(p)) + ' only' if p != ALL else ''}): {d}"
                for k, (a, b, p, d) in CATALOG.items())


# ---------------------------------------------------------------- guardrails
def sanitize(clip, intensity: str = "auto", density: str = "high") -> None:
    """Validate/clamp the clip's edit spec in place. intensity: auto | subtle | off."""
    clip.pacing = clip.pacing if clip.pacing in (CALM, NORMAL, HYPE) else NORMAL
    clip.grade = clip.grade if clip.grade in GRADES else "none"
    clip.camera = clip.camera if clip.camera in CAMERAS else "static"
    clip.caption_style = clip.caption_style if clip.caption_style in CAPTION_STYLES else "pop"
    clip.emphasis = [w for w in (clip.emphasis or []) if isinstance(w, str) and w.strip()][:5]
    if intensity == "off":
        clip.effects, clip.grade, clip.camera = [], "none", "static"
        return
    max_vis, max_sfx = caps(clip, density, intensity)

    out, n_vis, n_sfx, n_txt = [], 0, 0, 0
    busy: dict[str, float] = {}       # type -> end of last kept effect of that type
    zoom_busy_until = -1.0
    for fx in sorted(clip.effects or [], key=lambda f: float(f.get("start", 0))):
        t = fx.get("type")
        if t not in CATALOG:
            continue
        lo, hi, allowed, _ = CATALOG[t]
        if clip.pacing not in allowed:
            continue
        try:
            s, e = float(fx.get("start", 0)), float(fx.get("end", 0))
        except (TypeError, ValueError):
            continue
        if (s < clip.start - 1 or s > clip.end) and 0 <= s <= clip.duration:
            s, e = s + clip.start, e + clip.start         # model gave clip-relative times
        if not (clip.start <= s < clip.end - 0.2):
            continue
        if e <= s or e > clip.end + 5:
            e = s + lo
        e = min(max(e, s + lo), s + hi, clip.end)
        if s < busy.get(t, -1):
            continue
        text = str(fx.get("text") or "").strip()
        if t in ("text_pop", "lower_third"):
            if not text:
                continue
            text = text[:20 if t == "text_pop" else 28]
        is_sfx = t.startswith("sfx_")
        if is_sfx:
            if n_sfx >= max_sfx:
                continue
            n_sfx += 1
        elif t in ("text_pop", "lower_third"):           # graphics: own budget, ~1 per 6 s
            if n_txt >= max(1, math.ceil(clip.duration / 6)):
                continue
            n_txt += 1
        else:
            if n_vis >= max_vis:
                continue
            if t in ("punch_zoom", "zoom_in"):
                if s < zoom_busy_until:
                    continue
                zoom_busy_until = e
            n_vis += 1
        busy[t] = e + (1.0 if t in ("flash", "shake", "punch_zoom", "glitch") else 0)
        out.append({"type": t, "start": round(s, 2), "end": round(e, 2), "text": text})
    clip.effects = out


# ---------------------------------------------------------------- deterministic gap filler (0 tokens)
FILL_ROTATION = {
    CALM:   ["reframe", "zoom_in", "reframe", "color_pop", "reframe", "vignette", "reframe", "dip_dark"],
    NORMAL: ["reframe", "punch_zoom", "reframe", "zoom_in", "color_pop", "reframe", "glitch", "punch_zoom"],
    HYPE:   ["punch_zoom", "reframe", "shake", "reframe", "zoom_in", "flash", "punch_zoom", "glitch",
             "reframe", "color_pop"],
}
FILL_LEN = {"punch_zoom": 0.8, "zoom_in": 2.2, "shake": 0.45, "flash": 0.15, "glitch": 0.35,
            "color_pop": 2.0, "vignette": 3.0, "dip_dark": 0.5}
VISUAL_EXCLUDE = ("sfx_", "lower_third", "text_pop")


def autofill(clip, words, hype, density: str, intensity: str = "auto") -> None:
    """Fill gaps the LLM left so there's an accent every GAPS[density][pacing] seconds.
    Effects land on natural moments: sentence starts, emphasized words, loudness peaks."""
    if intensity == "off" or density == "normal":
        return
    gap = GAPS.get(density, GAPS["high"])[clip.pacing]
    if intensity == "subtle":
        gap *= 1.8
    # whole-clip look: never leave it completely untouched
    if clip.grade == "none":
        clip.grade = "warm" if clip.pacing == CALM else "vibrant"
    if clip.camera == "static" and clip.pacing == CALM:
        clip.camera = "slow_push"

    ws = [w for w in words if clip.start + 0.3 <= w.start < clip.end - 0.8]
    emph = {e.lower().strip(".,!?") for e in " ".join(clip.emphasis).split()}
    cands: list[tuple[float, str]] = []         # (time, reason)
    for i, w in enumerate(ws):
        prev = ws[i - 1] if i else None
        if prev is None or prev.text[-1:] in ".?!" or w.start - prev.end > 0.45:
            cands.append((w.start, "sentence"))
        if w.text.lower().strip(".,!?") in emph:
            cands.append((w.start, "emphasis"))
    if hype is not None and len(hype):
        for sec in range(int(clip.start) + 1, min(int(clip.end) - 1, len(hype) - 1)):
            if hype[sec] > 0.8 and hype[sec] >= hype[sec - 1] and hype[sec] >= hype[sec + 1]:
                cands.append((float(sec), "peak"))
    cands.sort()

    rot = FILL_ROTATION[clip.pacing]
    k = int(clip.start) % len(rot)              # vary the starting point between clips
    frame_k = 0
    taken = sorted(f["start"] for f in clip.effects if not f["type"].startswith(VISUAL_EXCLUDE))
    zooms = [(f["start"], f["end"]) for f in clip.effects if f["type"] in ("punch_zoom", "zoom_in")]
    frames = [(f["start"], f["end"]) for f in clip.effects if f["type"] == "reframe"]
    overlaps = lambda spans, a, b: any(a < e + 0.3 and b > s - 0.3 for s, e in spans)
    last_kind = ""
    added: list[dict] = []
    cursor = clip.start
    while cursor < clip.end - 1.0:
        nxt = next((t for t in taken if t > cursor + 0.05), clip.end)
        if nxt - cursor <= gap:
            cursor = nxt
            continue
        target = cursor + gap * 0.85
        window = [c for c in cands if cursor + gap * 0.5 <= c[0] <= cursor + gap * 1.1]
        when, why = (min(window, key=lambda c: (c[1] == "sentence", abs(c[0] - target)))
                     if window else (target, "time"))
        if when >= clip.end - 0.8:
            break
        kind = rot[k % len(rot)]
        k += 1
        if why in ("emphasis", "peak") and clip.pacing != CALM and last_kind != "punch_zoom":
            kind = "punch_zoom"                 # key word / loud peak deserves the impact zoom
        if kind == last_kind:
            kind = rot[k % len(rot)]
            k += 1
        length = FILL_LEN.get(kind, 3.0)
        if kind in ("punch_zoom", "zoom_in") and overlaps(zooms, when, when + length):
            kind = "reframe" if not overlaps(frames, when, when + 3) else "color_pop"
        if kind == "reframe" and overlaps(frames, when, when + 1.5):
            kind = "color_pop"
        if kind == "reframe":
            nxt_sentence = next((c[0] for c in cands if c[1] == "sentence" and c[0] > when + 1.5), when + 4)
            dur = min(max(nxt_sentence - when, 1.5), 4.5, gap * 1.2)
            added.append({"type": "reframe", "start": when, "end": when + dur, "text": str(frame_k)})
            frames.append((when, when + dur))
            frame_k += 1
        else:
            added.append({"type": kind, "start": when, "end": when + FILL_LEN[kind], "text": ""})
            if kind in ("punch_zoom", "zoom_in"):
                zooms.append((when, when + FILL_LEN[kind]))
        last_kind = kind
        if kind in ("reframe", "zoom_in", "punch_zoom") and clip.pacing != CALM and len(added) % 2 == 1:
            added.append({"type": "sfx_whoosh", "start": max(clip.start, when - 0.15), "end": when + 0.45,
                          "text": ""})
        if kind == "shake":
            added.append({"type": "sfx_boom", "start": when, "end": when + 1.2, "text": ""})
        taken = sorted(taken + [when])
        cursor = when
    clip.effects = clip.effects + added


# ---------------------------------------------------------------- video filters
def _btw(a: float, b: float, var: str = "t") -> str:
    return f"between({var},{a:.2f},{b:.2f})"


def video_chain(clip) -> str:
    """Comma-separated filter chain applied to the composed 1080x1920 frame (before captions)."""
    rel = [dict(f, start=f["start"] - clip.start, end=f["end"] - clip.start) for f in clip.effects]
    by = lambda t: [f for f in rel if f["type"] == t]
    d = max(clip.duration, 0.1)
    chain = []

    # --- camera: one zoompan node (time = on/30 since fps=30 precedes it)
    T = "(on/30)"
    z = []
    if clip.camera == "slow_push":
        z.append(f"0.08*{T}/{d:.2f}")
    elif clip.camera == "slow_pull":
        z.append(f"0.08*(1-{T}/{d:.2f})")
    for f in by("punch_zoom"):
        a, b = f["start"], f["end"]
        z.append(f"0.15*{_btw(a, b, T)}*min(1,({T}-{a:.2f})/0.06)*min(1,({b:.2f}-{T})/0.12)")
    for f in by("zoom_in"):
        a, b = f["start"], f["end"]
        z.append(f"0.12*{_btw(a, b, T)}*({T}-{a:.2f})/{b - a:.2f}")
    pan_x, pan_y = [], []
    framings = [(0.13, 0.5, 0.42), (0.18, 0.35, 0.40), (0.10, 0.62, 0.45), (0.16, 0.5, 0.35)]
    for f in by("reframe"):
        try:
            zf, px, py = framings[int(f.get("text") or 0) % len(framings)]
        except ValueError:
            zf, px, py = framings[0]
        w = _btw(f["start"], f["end"], T)
        z.append(f"{zf}*{w}")
        pan_x.append(f"{px - 0.5:+.2f}*{w}")
        pan_y.append(f"{py - 0.5:+.2f}*{w}")
    shake_x, shake_y = [], []
    for f in by("shake"):
        w = _btw(f["start"], f["end"], T)
        z.append(f"0.05*{w}")
        shake_x.append(f"22*sin({T}*71)*{w}")
        shake_y.append(f"16*sin({T}*53+1)*{w}")
    if z:
        Z = "1+" + "+".join(z)
        X = (f"clip((iw-iw/zoom)*(0.5{''.join(pan_x)}){''.join('+' + s for s in shake_x)},"
             f"0,iw-iw/zoom)")
        Y = (f"clip((ih-ih/zoom)*(0.5{''.join(pan_y)}){''.join('+' + s for s in shake_y)},"
             f"0,ih-ih/zoom)")
        chain += ["fps=30", f"zoompan=z='{Z}':x='{X}':y='{Y}':d=1:s=1080x1920:fps=30"]

    # --- color: grade base values + timed flash / dip / bw / color_pop in one eq node
    base = {"none": (0, 1, 1), "vibrant": (0, 1.25, 1.06), "warm": (0.01, 1.1, 1.03), "cool": (0, 1.0, 1.04),
            "moody": (-0.04, 0.8, 1.12), "bw": (0, 0, 1.1)}[clip.grade]
    B = [f"{base[0]}"]
    for f in by("flash"):
        a, b = f["start"], f["end"]
        B.append(f"0.55*{_btw(a, b)}*(1-(t-{a:.2f})/{b - a:.2f})")
    for f in by("dip_dark"):
        a, b = f["start"], f["end"]
        B.append(f"-0.35*{_btw(a, b)}*(1-abs(2*(t-{a:.2f})/{b - a:.2f}-1))")
    pops = "+".join(_btw(f["start"], f["end"]) for f in by("color_pop"))
    bws = "+".join(_btw(f["start"], f["end"]) for f in by("bw_moment"))
    S = f"{base[1]}" + (f"*(1+0.5*min(1,{pops}))" if pops else "") + (f"*(1-min(1,{bws}))" if bws else "")
    if len(B) > 1 or pops or bws or clip.grade != "none":
        chain.append(f"eq=brightness='{'+'.join(B)}':saturation='{S}':contrast={base[2]}:eval=frame")
    if clip.grade == "warm":
        chain.append("colorbalance=rs=0.07:gs=0.02:bs=-0.07:rm=0.04:bm=-0.04")
    elif clip.grade == "cool":
        chain.append("colorbalance=rs=-0.05:bs=0.07:bm=0.04")

    def enable(t: str) -> str:
        return "+".join(_btw(f["start"], f["end"]) for f in by(t))

    if by("glitch"):
        chain.append(f"rgbashift=rh=-14:bh=14:enable='{enable('glitch')}'")
        chain.append(f"noise=alls=28:allf=t+u:enable='{enable('glitch')}'")
    if by("blur_pulse"):
        chain.append(f"gblur=sigma=14:enable='{enable('blur_pulse')}'")
    if clip.grade == "moody":
        chain.append("vignette=PI/4.5")
    elif by("vignette"):
        chain.append(f"vignette=PI/4:enable='{enable('vignette')}'")
    return ",".join(chain)


# ---------------------------------------------------------------- caption-layer graphics (ASS)
def ass_events(clip, ass_time, esc, hook_until: float = 0.0) -> list[str]:
    ev = []
    for f in clip.effects:
        a, b = f["start"] - clip.start, f["end"] - clip.start
        if f["type"] == "lower_third" and a < hook_until:  # don't fight the hook title for attention
            a, b = hook_until + 0.2, hook_until + 0.2 + (b - a)
            if b > clip.duration:
                continue
        txt = esc(f["text"].upper())
        if f["type"] == "text_pop":
            ev.append(f"Dialogue: 2,{ass_time(a)},{ass_time(b)},Pop,,0,0,0,,"
                      "{\\an5\\pos(540,760)\\frz-4\\fscx30\\fscy30\\t(0,110,\\fscx118\\fscy118)"
                      "\\t(110,200,\\fscx100\\fscy100)\\fad(0,180)}" + txt)
        elif f["type"] == "lower_third":
            ev.append(f"Dialogue: 2,{ass_time(a)},{ass_time(b)},LT,,0,0,0,,"
                      "{\\an4\\move(-700,430,60,430,0,280)\\fad(0,250)}" + esc(f["text"]))
    return ev


def progress_bar_event(dur: float, ass_time) -> str:
    ms = int(dur * 1000)
    return (f"Dialogue: 3,{ass_time(0)},{ass_time(dur)},Bar,,0,0,0,,"
            f"{{\\an7\\pos(0,1904)\\fscx0\\t(0,{ms},\\fscx100)\\p1}}m 0 0 l 1080 0 1080 16 0 16{{\\p0}}")


ASS_STYLES = [
    "Style: Pop,Arial Black,112,&H0000E5FF,&H00FFFFFF,&H00000000,&H90000000,-1,0,0,0,100,100,1,0,1,9,4,5,40,40,0,1",
    "Style: LT,Arial,54,&H00FFFFFF,&H00FFFFFF,&H00202020,&H00202020,-1,0,0,0,100,100,1,0,3,16,0,4,60,60,0,1",
    "Style: Bar,Arial,20,&H0000E5FF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
]


# ---------------------------------------------------------------- sound accents
SFX_DIR = Path(__file__).resolve().parent / "sfx"
SFX_SOURCES = {  # kind -> (lavfi source, extra audio filter)
    "sfx_boom":   ("aevalsrc='0.9*sin(2*PI*(48+70*exp(-9*t))*t)*exp(-3.5*t)':d=1.2:s=48000", ""),
    "sfx_ding":   ("aevalsrc='0.35*sin(2*PI*1320*t)*exp(-4*t)+0.18*sin(2*PI*2640*t)*exp(-6*t)':d=1.2:s=48000", ""),
    "sfx_pop":    ("aevalsrc='0.7*sin(2*PI*(900-2500*t)*t)*exp(-28*t)':d=0.2:s=48000", ""),
    "sfx_riser":  ("aevalsrc='0.25*(t/1.5)^2*(sin(2*PI*(220*t+260*t*t))+0.4*(random(0)*2-1))':d=1.5:s=48000", ""),
    "sfx_whoosh": ("anoisesrc=d=0.6:c=pink:a=0.5:r=48000",
                   "highpass=f=500,lowpass=f=5000,afade=t=in:d=0.3,afade=t=out:st=0.3:d=0.3"),
}
SFX_GAIN = {"sfx_boom": 0.8, "sfx_ding": 0.6, "sfx_pop": 0.6, "sfx_riser": 0.55, "sfx_whoosh": 0.5}


def sfx_file(kind: str, ffmpeg: str) -> Path:
    SFX_DIR.mkdir(exist_ok=True)
    p = SFX_DIR / f"{kind}.wav"
    if not p.exists():
        src, af = SFX_SOURCES[kind]
        args = [ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i", src] + (["-af", af] if af else [])
        subprocess.run(args + ["-ac", "1", str(p)], check=True, capture_output=True)
    return p


def audio_plan(clip, ffmpeg: str) -> tuple[list[str], str]:
    """Returns (extra ffmpeg input args, audio filter graph ending in [a]) or ([], '') if no sfx."""
    sfx = [f for f in clip.effects if f["type"].startswith("sfx_")]
    if not sfx:
        return [], ""
    inputs, parts, labels = [], ["[0:a]aresample=48000[a0]"], ["[a0]"]
    for i, f in enumerate(sfx, 1):
        inputs += ["-i", str(sfx_file(f["type"], ffmpeg))]
        ms = max(0, int((f["start"] - clip.start) * 1000))
        parts.append(f"[{i}:a]adelay={ms}:all=1,volume={SFX_GAIN[f['type']]}[s{i}]")
        labels.append(f"[s{i}]")
    parts.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:duration=first,alimiter=limit=0.95[a]")
    return inputs, ";".join(parts)


def summary(clip) -> str:
    from collections import Counter
    c = Counter(f["type"] for f in clip.effects)
    fx = ", ".join(f"{k}×{v}" if v > 1 else k for k, v in c.most_common()) or "no timed effects"
    extra = [x for x in (clip.grade if clip.grade != "none" else "",
                         clip.camera if clip.camera != "static" else "") if x]
    return f"{clip.pacing} · {fx}" + (f" · {', '.join(extra)}" if extra else "")
