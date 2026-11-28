"""Streamlit UI: paste a link, get the most relevant vertical shorts."""
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from clipper import pipeline as P

load_dotenv(Path(__file__).parent / ".env")
st.set_page_config(page_title="Shorts Clipper", page_icon="🎬", layout="wide")


def fmt(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


# ------------------------------------------------------------------ sidebar settings
with st.sidebar:
    st.header("Settings")
    num = st.slider("Number of shorts", 1, 15, 5)
    min_len, max_len = st.slider("Short length (seconds)", 10, 180, (20, 60), step=5)
    layout_label = st.selectbox(
        "9:16 layout",
        ["Speaker auto-reframe (full screen, follows the face)", "Blurred background (keeps full frame)",
         "Center crop (fills screen)", "Fit with black bars", "Gaming split-screen (webcam top + game bottom)"],
        index=1, help="Speaker auto-reframe detects faces locally (free) and moves a full-screen 9:16 crop to "
                      "follow the speaker. Clips without a visible speaker fall back to blurred background.")
    layout = {"Speaker": "speaker", "Blurred": "blur", "Center": "crop", "Fit": "fit",
              "Gaming": "split"}[layout_label.split()[0]]
    captions = st.toggle("Burned-in captions", True)
    hook = st.toggle("Hook title (first 3 s)", True)
    fx_label = st.selectbox("Effects", ["Auto — AI decides per clip", "Subtle", "Off"],
                            help="Zooms, shakes, flashes, color grades, pop-up text, sound accents… chosen in the "
                                 "same AI call that picks the clips (no extra tokens worth noting). Calm clips get "
                                 "few or none.")
    fx_mode = {"Auto": "auto", "Subtle": "subtle", "Off": "off"}[fx_label.split()[0]]
    density_label = st.selectbox(
        "Effect density", ["High — accent every ~3-9 s", "Max — accent every ~2-6 s", "Normal — only where needed"],
        disabled=fx_mode == "off",
        help="How often effects appear. Gaps the AI leaves are filled locally with jump-cut reframes, zooms and "
             "color accents on sentence starts / key words / loud peaks — no extra AI tokens. Calm clips always "
             "get gentler effects than hype clips.")
    density = density_label.split()[0].lower()
    sfx = st.toggle("Sound effects", True, disabled=fx_mode == "off")
    speed = st.slider("Playback speed", 1.0, 1.15, 1.0, 0.01, disabled=fx_mode == "off",
                      help="Slight speed-up (voice pitch preserved). 1.03-1.08 is barely noticeable.")
    mirror = st.toggle("Mirror (flip horizontally)", False, disabled=fx_mode == "off",
                       help="Flips the video (captions stay readable). Avoid if the video shows on-screen text.")
    pbar = st.toggle("Progress bar", True)
    use_chat = st.toggle("Use live-chat replay for hype (streams)", True,
                         help="Downloads the chat replay when a VOD has one. Slower for long streams.")
    instructions = st.text_area("Extra instructions for the AI (optional)",
                                placeholder="e.g. focus on funny moments / clutch plays / money advice")

    cam = dict(cam_x=40, cam_y=720, cam_w=420, cam_h=300, cam_out_h=672)
    if layout == "split":
        st.caption("Webcam position on a 1920×1080 frame")
        c1, c2 = st.columns(2)
        cam["cam_x"] = c1.number_input("x", 0, 1919, 40)
        cam["cam_y"] = c2.number_input("y", 0, 1079, 720)
        cam["cam_w"] = c1.number_input("width", 16, 1920, 420)
        cam["cam_h"] = c2.number_input("height", 16, 1080, 300)
        cam["cam_out_h"] = st.slider("Webcam height in short (px of 1920)", 300, 1100, 672, step=2)

    with st.expander("Advanced"):
        key = st.text_input("Gemini API key", os.getenv("GEMINI_API_KEY") or os.getenv("gemini_api_key") or "",
                            type="password")
        model = st.text_input("Gemini model", os.getenv("GEMINI_MODEL", "gemini-3.5-flash"))
        max_h = st.selectbox("Max download resolution", [1080, 720, 1440, 2160], index=0)
        whisper = st.selectbox("Whisper model (only if video has no captions)", ["small", "base", "medium"], 0)

    st.divider()
    prev = P.previous_results()
    if prev:
        labels = {f"{p.parent.parent.name} · {p.parent.name.removeprefix('shorts_')}": p for p in prev[:30]}
        pick = st.selectbox("Previous runs", ["—"] + list(labels))
        if pick != "—" and st.button("Load run"):
            st.session_state.result = P.Result.load(labels[pick])

# ------------------------------------------------------------------ main
st.title("🎬 Shorts Clipper")
st.caption("Paste a YouTube (or Twitch / any yt-dlp-supported) link → get the most relevant vertical shorts "
           "with captions.")

with st.form("go"):
    url = st.text_input("Video link", placeholder="https://www.youtube.com/watch?v=…")
    submitted = st.form_submit_button("✂️ Generate shorts", type="primary", use_container_width=True)

if submitted:
    if not url.strip():
        st.warning("Paste a link first.")
    else:
        settings = P.Settings(num_shorts=num, min_len=min_len, max_len=max_len, max_height=max_h, layout=layout,
                              captions=captions, hook_overlay=hook, use_chat=use_chat, gemini_api_key=key.strip(),
                              gemini_model=model.strip(), instructions=instructions, whisper_model=whisper,
                              effects=fx_mode, sfx=sfx, progress_bar=pbar,
                              density=density, speed=speed, mirror=mirror, **cam)
        stages = {"download": (0.0, 0.35), "analyze": (0.35, 0.45), "transcript": (0.45, 0.55),
                  "select": (0.55, 0.65), "render": (0.65, 1.0)}
        with st.status("Starting…", expanded=True) as status:
            bar = st.progress(0.0)
            seen = set()

            def progress(stage: str, frac: float, msg: str) -> None:
                a, b = stages.get(stage, (0, 1))
                bar.progress(min(1.0, a + (b - a) * frac))
                status.update(label=msg)
                if stage not in seen or stage in ("render", "select"):
                    if not msg.startswith("Downloading "):
                        st.write(msg)
                    seen.add(stage)

            try:
                st.session_state.result = P.run(url.strip(), settings, progress)
                status.update(label="Done!", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Failed", state="error", expanded=True)
                st.exception(e)

res: P.Result | None = st.session_state.get("result")
if res:
    st.subheader(res.title or res.video_id)
    meta = [f"{len(res.clips)} shorts", f"source {fmt(res.duration)}",
            "picked by Gemini" if res.used_ai else "picked by hype signal",
            f"transcript: {res.transcript_source}"]
    st.caption(" · ".join(meta) + f" · saved in `{res.out_dir}`")
    for n in res.notes:
        st.info(n)

    cols = st.columns(3)
    for i, c in enumerate(res.clips):
        with cols[i % 3]:
            with st.container(border=True):
                if c.file and Path(c.file).exists():
                    st.video(c.file)
                st.markdown(f"**#{i + 1} · {c.title}**")
                link = f"{res.url}{'&' if '?' in res.url else '?'}t={int(c.start)}" if res.url else ""
                when = f"[{fmt(c.start)} → {fmt(c.end)}]({link})" if link else f"{fmt(c.start)} → {fmt(c.end)}"
                st.caption(f"Score {c.score}/100 · {when} · {c.duration:.0f}s")
                if c.hook:
                    st.markdown(f"🪝 *{c.hook}*")
                if c.reason:
                    st.caption(c.reason)
                st.caption(f"🎛️ {P.FX.summary(c)} · captions: {c.caption_style}")
                if c.framing:
                    st.caption(f"🎥 {c.framing}")
                if c.file and Path(c.file).exists():
                    st.download_button("⬇️ Download", Path(c.file).read_bytes(), Path(c.file).name,
                                       "video/mp4", key=f"dl_{res.out_dir}_{i}", use_container_width=True)
