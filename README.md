# Board2Notes — Transcript to Exam Notes

Cookie-free **Transcript-to-Notes** PDF generator. Students can turn a lecture transcript into clean, handwritten-style exam notes with Gemini.

## Two input modes

- **Mode A — YouTube Link**: paste a YouTube URL. The app fetches the video title and transcript without cookies (`youtube-transcript-api`, with a clean cookie-free `yt-dlp` caption fallback). If YouTube blocks server-side fetching, the UI shows a clear message and a one-click switch to Mode B.
- **Mode B — Manual Transcript**: paste transcript text or upload a `.txt` / `.srt` / `.vtt` file. Timestamps and subtitle formatting are stripped automatically.

## What the notes contain

- Gemini fixes speech-to-text/caption errors, reconstructs missing formulas and board steps from context, and produces topic-organized exam-ready notes.
- Every major concept and derivation section ends with a **“Samjho Asaan Bhasha Mein”** box in simple conversational Hinglish.
- Styled PDF output: grid paper, blue handwriting fonts, boxed formula sets, stacked fractions, diagrams drawn in code, proper page breaks, and no raw transcript or video screenshots.

## Run locally

```bash
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Set `GEMINI_API_KEY` in the environment or in a local `.env` file (never commit `.env`).

## API

- `GET /` — webpage UI
- `GET /health` — service status
- `POST /api/notes/youtube` — form fields: `url`, optional `title`
- `POST /api/notes/manual` — form fields: `text`, optional `title`, optional `file`
- `GET /status/{job_id}` — job state, progress message, errors
- `GET /download/{job_id}/notes` — generated PDF

## Disabled legacy video pipeline

The previous YouTube video download, board-slide extraction and YouTube-cookies code is **kept intact** in `app.py` but disabled behind the `ENABLE_VIDEO_PIPELINE` flag (default `0`). With the flag off:

- No cookie files are loaded or checked at startup.
- `/process-url` and `/process-upload` return HTTP 410 and never run.
- The active workflow is 100% cookie-free Transcript-to-Notes.

Set `ENABLE_VIDEO_PIPELINE=1` only if you intentionally want to re-enable the old video/slide pipeline.
