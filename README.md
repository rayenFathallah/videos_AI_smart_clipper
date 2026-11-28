# AI Shorts Clipper

AI Shorts Clipper turns a YouTube, Twitch, or other yt-dlp-supported video URL into vertical 9:16 short clips. It downloads the source, finds an on-screen transcript or transcribes it locally, identifies strong moments, and renders clips with optional captions, effects, sound accents, and speaker tracking.

## Features

- Creates multiple vertical shorts from a single video
- Uses Gemini to rank complete, standalone moments
- Falls back to local audio/loudness and live-chat hype detection
- Supports YouTube captions, local Whisper transcription, and local video files
- Offers crop, blur, fit, gaming split-screen, and face-following layouts
- Adds captions, hook text, effects, sound accents, and a progress bar
- Uses NVENC when available and falls back to H.264 CPU encoding
- Saves previous runs and lets you load them from the Streamlit sidebar

## Requirements

- Windows 10 or 11
- Python 3.10 or newer
- FFmpeg available on `PATH`
- Internet access for downloading remote videos
- A Gemini API key is optional:
  - With a key, the app uses Gemini to select and describe the best moments.
  - Without a key, it uses local hype peaks and audio/chat activity instead.

## Installation

Open PowerShell or Command Prompt in the project directory.

```powershell
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install FFmpeg if it is not already available:

```powershell
winget install Gyan.FFmpeg
```

Open a new terminal after installing FFmpeg, then verify it:

```powershell
ffmpeg -version
ffprobe -version
```

## Gemini API key

Gemini is optional. To set the key in a local `.env` file, copy the key format below into a file named `.env` in the project root:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash
```

You can also enter the key and model in the Streamlit sidebar under **Advanced**.

## Running the app

Activate the virtual environment if it is not already active:

```powershell
venv\Scripts\activate
python -m streamlit run app.py
```

Or use the included Windows launcher:

```bat
run.bat
```

Streamlit normally opens the app at `http://localhost:8501`.

## Using the app

1. Paste a supported video URL or enter the path to a local video.
2. Choose the number and length of shorts.
3. Select a 9:16 layout and optional captions, hook text, effects, and sound effects.
4. Add optional Gemini instructions, such as `focus on funny moments`.
5. Click **Generate shorts**.
6. Preview the clips and use the download button for each generated MP4.

For local files, pass the absolute or relative path in the video-link field.

## Settings

- **Number of shorts:** 1–15 clips per run
- **Short length:** 10–180 seconds
- **9:16 layout:** speaker tracking, blurred background, center crop, fit with bars, or webcam/game split
- **Burned-in captions:** renders word-highlighted ASS subtitles into the video
- **Hook title:** adds a short title overlay for the first few seconds
- **Effects:** automatic, subtle, or disabled
- **Effect density:** normal, high, or maximum
- **Sound effects:** enables generated boom, ding, pop, riser, and whoosh accents
- **Playback speed:** 1.0–1.15 with pitch-preserving audio tempo adjustment
- **Progress bar:** draws a progress bar over each short
- **Live-chat replay:** downloads chat replay when available for hype analysis
- **Whisper model:** used only when the source has no usable captions

## Output

Generated files are stored outside the repository's media ignore list under:

```text
workspace/<source-id>/shorts_<timestamp>/
```

Each run contains:

- `short_01.mp4`, `short_02.mp4`, etc.
- `short_01.ass`, `short_02.ass`, etc.
- `results.json`, including clip timestamps, titles, scores, and output paths

The `workspace/` directory and common media formats are ignored by Git.

## Troubleshooting

### FFmpeg not found

Install FFmpeg and reopen the terminal so `PATH` is refreshed:

```powershell
winget install Gyan.FFmpeg
```

You can confirm detection with `ffmpeg -version`.

### Speaker tracking is unavailable

Speaker tracking uses the included OpenCV model and falls back to blurred background if no face is detected or the model cannot be loaded.

The app tries to download `clipper/models/face_detection_yunet_2023mar.onnx` when missing. If download access is unavailable, ensure the existing model file is present or use another layout.

### Video has no captions

Install the dependencies in `requirements.txt`, select a Whisper model in the sidebar, and rerun the video. Larger Whisper models provide potentially better transcripts but use more memory and time.

### Download fails

The app retries downloads automatically. Check the source URL, network connection, and the latest yt-dlp support for that site. Reopen the app if a terminal reports a stale yt-dlp or FFmpeg installation.
