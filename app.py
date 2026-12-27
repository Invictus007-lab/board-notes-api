import os
import re
import uuid
import glob
import shutil
import threading
import numpy as np
import cv2
import img2pdf
import imagehash
from PIL import Image
from fpdf import FPDF
import yt_dlp
import google.generativeai as genai
from youtube_transcript_api import YouTubeTranscriptApi
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
if GEMINI_KEY:
    genai.configure(api_key=GEMINI_KEY)

COOKIE_FILE = "/tmp/cookies.txt"


def setup_youtube_cookies():
    """Load YouTube cookies from env vars or a Render secret file; return (ok, source)."""
    import base64

    raw = os.environ.get("YOUTUBE_COOKIES", "").strip()
    encoded = os.environ.get("YOUTUBE_COOKIES_B64", "").strip()
    secret_path = os.environ.get("YOUTUBE_COOKIES_PATH", "/etc/secrets/cookies.txt")

    source = "none"
    try:
        if raw:
            with open(COOKIE_FILE, "w", encoding="utf-8") as f:
                f.write(raw if raw.endswith("\n") else raw + "\n")
            source = "YOUTUBE_COOKIES"
        elif encoded:
            decoded = base64.b64decode(encoded, validate=True)
            with open(COOKIE_FILE, "wb") as f:
                f.write(decoded)
            source = "YOUTUBE_COOKIES_B64"
        elif secret_path and os.path.exists(secret_path):
            shutil.copy(secret_path, COOKIE_FILE)
            source = "YOUTUBE_COOKIES_PATH"
    except Exception as e:
        print(f"[YouTube cookies] Failed to load cookies ({type(e).__name__}): {str(e)[:120]}", flush=True)
        return False, "invalid"

    size = os.path.getsize(COOKIE_FILE) if os.path.isfile(COOKIE_FILE) else 0
    return size > 0, source


def log_cookie_status():
    """Log cookie detection and file size without ever printing secret values."""
    has_cookies, source = setup_youtube_cookies()
    size = os.path.getsize(COOKIE_FILE) if os.path.isfile(COOKIE_FILE) else 0
    print(
        f"[YouTube cookies] YOUTUBE_COOKIES={'set' if os.environ.get('YOUTUBE_COOKIES', '').strip() else 'unset'}, "
        f"YOUTUBE_COOKIES_B64={'set' if os.environ.get('YOUTUBE_COOKIES_B64', '').strip() else 'unset'}, "
        f"active_source={source}, {COOKIE_FILE}={size} bytes, yt_dlp={getattr(yt_dlp.version, '__version__', 'unknown')}",
        flush=True,
    )
    return has_cookies, source


# With logged-in cookies, use cookie-compatible clients (default/web/mweb/tv_embedded).
# android_vr ignores bot-check cookies and fails with "Failed to extract any player response",
# so only use the android_vr/ios fallback chain when no cookies are configured.
YOUTUBE_COOKIE_PROFILES = [
    {},
    {"player_client": ["web"]},
    {"player_client": ["mweb"]},
    {"player_client": ["tv_embedded"]},
    {"player_client": ["web_safari"]},
    {"player_client": ["web", "mweb", "tv_embedded"], "remote_components": ["ejs:github"]},
]

YOUTUBE_NO_COOKIE_PROFILES = [
    {"player_client": ["android_vr"], "player_skip": ["webpage", "configs"]},
    {"player_client": ["android_vr", "ios"]},
    {"player_client": ["tv_embedded", "web_safari"]},
    {"player_client": ["android", "mweb", "web"], "remote_components": ["ejs:github"]},
]


log_cookie_status()


def log_runtime_status():
    """Report JS runtime availability (needed by yt-dlp for YouTube challenges)."""
    import subprocess
    try:
        out = subprocess.check_output(["node", "--version"], stderr=subprocess.STDOUT, timeout=5).decode().strip()
    except Exception as e:
        out = f"unavailable ({type(e).__name__})"
    ejs_version = "missing"
    ejs_location = "unknown"
    try:
        import yt_dlp_ejs
        ejs_version = getattr(yt_dlp_ejs, "__version__", "installed")
        ejs_location = getattr(yt_dlp_ejs, "__file__", "no-file") or "no-file"
    except Exception as e:
        ejs_version = f"import-error:{type(e).__name__}"
        ejs_location = f"import-error:{type(e).__name__}"
    print(f"[YouTube runtime] node={out}, yt_dlp_ejs={ejs_version}, ejs_file={ejs_location}", flush=True)


class _YoutubeLogger:
    """Surface yt-dlp warnings/errors in Render logs without printing secrets."""

    def debug(self, msg):
        if msg and not msg.startswith("_[") and len(msg) < 400:
            print(f"[yt-dlp debug] {msg}", flush=True)

    def warning(self, msg):
        print(f"[yt-dlp warning] {msg}", flush=True)

    def error(self, msg):
        print(f"[yt-dlp error] {msg}", flush=True)


log_runtime_status()


def download_youtube_video(url: str, job_dir: str) -> str:
    """Download a YouTube lecture, using cookies when available and client fallbacks otherwise."""
    has_cookies, _ = log_cookie_status()
    profiles = YOUTUBE_COOKIE_PROFILES if has_cookies else YOUTUBE_NO_COOKIE_PROFILES
    output_template = f"{job_dir}/lecture.%(ext)s"
    errors = []

    for profile in profiles:
        profile = dict(profile)
        remote_components = profile.pop("remote_components", None)
        ydl_opts = {
            "format": "bv*[height<=720]+ba/b[height<=720]/bv*+ba/b",
            "outtmpl": output_template,
            "noplaylist": True,
            "quiet": True,
            "no_warnings": False,
            "logger": _YoutubeLogger(),
            "overwrites": True,
            "socket_timeout": 20,
            "retries": 3,
            "fragment_retries": 3,
            "extractor_retries": 2,
            "js_runtimes": {"node": {}},
        }
        if profile:
            ydl_opts["extractor_args"] = {"youtube": profile}
        # yt-dlp-ejs is installed in the image and node is available via js_runtimes.
        # Only pass remote_components when a profile explicitly needs them.
        if remote_components:
            ydl_opts["remote_components"] = remote_components
        if has_cookies:
            ydl_opts["cookiefile"] = COOKIE_FILE

        client_label = profile.get("player_client", ["default"])[0]
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.extract_info(url, download=True)
            downloaded = [p for p in glob.glob(f"{job_dir}/lecture.*") if not p.endswith((".part", ".ytdl"))]
            if downloaded:
                return sorted(downloaded)[0]
            errors.append(f"{client_label}: no output file")
        except Exception as e:
            msg = str(e)[:200]
            errors.append(f"{client_label}: {msg}")
            print(f"[YouTube download] client={client_label} failed: {msg}", flush=True)

    joined = " | ".join(errors[:3])
    lower = joined.lower()
    if "sign in to confirm" in lower or "cookies are no longer valid" in lower or "account cookies" in lower:
        raise RuntimeError(
            "YouTube rejected the server request (bot check or expired/rotated cookies). "
            "Export fresh YouTube cookies as cookies.txt and update YOUTUBE_COOKIES_B64 in Render, then retry. "
            f"Attempts: {joined}"
        )
    if "this video is unavailable" in lower or "video unavailable" in lower or "private video" in lower or "this video is private" in lower:
        raise RuntimeError(f"YouTube reports this video is unavailable/private. Attempts: {joined}")
    raise RuntimeError(
        "YouTube blocked this server's IP. Set the YOUTUBE_COOKIES env var "
        "(Netscape cookies.txt content, or YOUTUBE_COOKIES_B64 / /etc/secrets/cookies.txt) "
        "and retry. Attempts: " + joined
    )


jobs = {}
os.makedirs("workspace", exist_ok=True)

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")
FONT_REGULAR = os.path.join(FONT_DIR, "Kalam-Regular.ttf")
FONT_BOLD = os.path.join(FONT_DIR, "Kalam-Bold.ttf")
HAND_FONT = "Kalam" if os.path.isfile(FONT_REGULAR) else "Helvetica"
HAND_BOLD = "B" if os.path.isfile(FONT_BOLD) or HAND_FONT == "Helvetica" else ""


def clean_note_text(text):
    """Keep glyphs supported by the handwritten font and strip markdown noise."""
    text = text.replace("**", "").replace("__", "").replace("`", "")
    allowed = set("–—’“”•→≤≥±×÷≈≠°²³")
    out = []
    for ch in text:
        code = ord(ch)
        if ch in "\n\t" or 32 <= code <= 0x024F or 0x0900 <= code <= 0x097F or ch in allowed:
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


class HandwrittenPDF(FPDF):
    """Neat cream-paper handwritten-style notes layout."""

    def __init__(self, title="Board2Notes - AI Enhanced Handwritten Notes"):
        super().__init__()
        self.doc_title = clean_note_text(title)
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(16, 22, 16)

    def register_fonts(self):
        if os.path.isfile(FONT_REGULAR):
            self.add_font(HAND_FONT, "", FONT_REGULAR)
        if os.path.isfile(FONT_BOLD):
            self.add_font(HAND_FONT, "B", FONT_BOLD)
        return self

    def header(self):
        self.set_fill_color(255, 252, 244)
        self.rect(0, 0, self.w, self.h, "F")
        self.set_fill_color(37, 99, 235)
        self.rect(0, 0, self.w, 3, "F")
        self.set_font(HAND_FONT, HAND_BOLD, 14)
        self.set_text_color(30, 58, 95)
        self.set_xy(self.l_margin, 9)
        self.cell(self.epw, 8, self.doc_title, align="L")
        self.set_draw_color(203, 213, 225)
        self.set_line_width(0.3)
        self.line(self.l_margin, 18, self.w - self.r_margin, 18)
        self.set_y(22)

    def footer(self):
        self.set_y(-12)
        self.set_font(HAND_FONT, "", 9)
        self.set_text_color(125, 135, 150)
        self.cell(0, 6, f"Board2Notes AI  -  Page {self.page_no()}", align="C")


def write_note_lines(pdf, text, body_size=11.5):
    pdf.set_font(HAND_FONT, "", body_size)
    pdf.set_text_color(38, 48, 62)
    for raw in clean_note_text(text).splitlines():
        line = raw.strip()
        if not line:
            pdf.ln(2)
            continue
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            if not heading:
                continue
            pdf.ln(2.5)
            pdf.set_font(HAND_FONT, HAND_BOLD, 13)
            pdf.set_text_color(30, 64, 120)
            pdf.multi_cell(pdf.epw, 7, heading)
            pdf.set_font(HAND_FONT, "", body_size)
            pdf.set_text_color(38, 48, 62)
        elif line.startswith(("-", "*", "•")):
            bullet = line.lstrip("-*• ").strip()
            if not bullet:
                continue
            pdf.set_x(pdf.l_margin + 3)
            pdf.multi_cell(pdf.epw - 3, 6.2, "- " + bullet)
        else:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(pdf.epw, 6.2, line)
    pdf.set_x(pdf.l_margin)


def _generate_with_gemini(parts):
    candidates = [
        os.environ.get("GEMINI_MODEL", ""),
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-2.0-flash",
    ]
    last_err = None
    for name in dict.fromkeys([c for c in candidates if c]):
        try:
            return genai.GenerativeModel(name).generate_content(parts).text or ""
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if "404" not in msg and "not found" not in msg and "unsupported" not in msg:
                break
    raise last_err or RuntimeError("No usable Gemini model found")


def fetch_transcript_segments(video_id):
    """Return timestamped transcript lines when YouTube captions are available."""
    if not video_id:
        return []
    try:
        data = YouTubeTranscriptApi.get_transcript(video_id, languages=["en", "en-IN", "hi"])
        return [
            {"start": float(item.get("start", 0)), "text": " ".join(str(item.get("text", "")).split())}
            for item in data
            if item.get("text")
        ]
    except Exception as e:
        print("Transcript unavailable:", e)
        return []


def transcript_for_range(transcript, start, end):
    if not transcript:
        return ""
    lines = [item["text"] for item in transcript if start <= item["start"] <= end]
    if not lines:
        lines = [
            item["text"]
            for item in transcript
            if start - 20 <= item["start"] <= end + 20
        ]
    return " ".join(lines).strip()


def bulletize_transcript(text, max_chars=1800):
    text = text[:max_chars].strip()
    if not text:
        return ""
    sentences = re.split(r"(?<=[.!?।])\s+", text)
    bullets = ["- " + s.strip() for s in sentences if len(s.strip()) > 12]
    return "\n".join(bullets[:18]) if bullets else "- " + text


def _parse_page_sections(text, expected_count):
    """Map Gemini's '## Page N: Title' sections back to their board pages."""
    sections = {}
    pattern = re.compile(r"^#{1,3}\s*Page\s*(\d+)\s*[:.\-–]?\s*(.*)$", re.IGNORECASE | re.MULTILINE)
    matches = list(pattern.finditer(text))
    if not matches:
        return sections
    for i, m in enumerate(matches):
        try:
            idx = int(m.group(1))
        except ValueError:
            continue
        if idx < 1 or idx > expected_count or idx in sections:
            continue
        title = m.group(2).strip()
        body = text[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(text)].strip()
        sections[idx] = (title, body)
    return sections


def _render_handwritten_notes_pdf(selected_pages, sections, output_pdf):
    pdf = HandwrittenPDF("Board2Notes - AI Enhanced Handwritten Notes")
    pdf.register_fonts()
    pdf.add_page()

    pdf.set_font(HAND_FONT, "", 10)
    pdf.set_text_color(110, 120, 135)
    pdf.cell(0, 6, "Clean board visuals + spoken explanation  |  Deduplicated & handwritten-style", ln=True)
    pdf.ln(2)

    included = 0
    for idx, page in enumerate(selected_pages, 1):
        if idx not in sections:
            continue
        title, body = sections[idx]
        combined = (title + "\n" + body).lower()
        # Never repeat a slide that only revisits an already covered page.
        if any(word in combined for word in ("revisited", "duplicate of", "same as page", "see earlier section")):
            continue
        if not body.strip():
            continue

        pdf.set_font(HAND_FONT, HAND_BOLD, 14)
        pdf.set_text_color(30, 64, 120)
        pdf.multi_cell(pdf.epw, 7, f"Page {idx}: {clean_note_text(title) or 'Board Notes'}")
        pdf.set_draw_color(147, 197, 253)
        pdf.set_line_width(0.5)
        pdf.line(pdf.l_margin, pdf.get_y() + 1, pdf.l_margin + 42, pdf.get_y() + 1)
        pdf.ln(3)

        with Image.open(page["path"]) as im:
            iw, ih = im.size
        img_w = min(pdf.epw - 8, 170)
        img_h = img_w * ih / iw
        if img_h > 95:
            img_h = 95
            img_w = img_h * iw / ih
        if pdf.get_y() + img_h + 10 > pdf.h - 20:
            pdf.add_page()
        y0 = pdf.get_y() + 1
        x0 = (pdf.w - img_w) / 2
        pdf.set_draw_color(203, 213, 225)
        pdf.set_line_width(0.3)
        pdf.rect(x0 - 0.8, y0 - 0.8, img_w + 1.6, img_h + 1.6)
        pdf.image(page["path"], x=x0, y=y0, w=img_w, h=img_h)
        pdf.set_y(y0 + img_h + 4)

        write_note_lines(pdf, body)
        included += 1
        pdf.ln(3)
        pdf.set_draw_color(226, 232, 240)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(3)

    if not included:
        return False
    pdf.output(output_pdf)
    return True


def generate_ai_notes_pdf(pages, output_pdf, job_id, video_id=None):
    """Build a clean handwritten-style PDF combining deduped board pages and speech."""
    try:
        jobs[job_id]["status"] = "Aligning spoken explanation with clean board pages..."
        transcript = fetch_transcript_segments(video_id)

        step = max(1, len(pages) // 40)
        selected = pages[::step][:40]
        boundaries = []
        for i, p in enumerate(selected):
            start = selected[i - 1]["end"] if i > 0 else max(0, p["start"] - 5)
            end = selected[i + 1]["start"] if i + 1 < len(selected) else p["end"] + 15
            boundaries.append((start, end))

        sections = {}
        if GEMINI_KEY:
            batch_size = 3
            for b in range(0, len(selected), batch_size):
                batch = selected[b:b + batch_size]
                parts = [
                    "You are an expert teacher writing neat handwritten study notes from a recorded lecture. "
                    "For EACH board page below, combine what is written/drawn on the board with the spoken "
                    "explanation given for that page into clear, exam-ready study notes.\n"
                    "Rules:\n"
                    "- Start each page with exactly '## Page <number>: <short topic title>' using the page number shown.\n"
                    "- Under it write 4-10 concise bullet points ('- ') with definitions, steps, formulas and key rules.\n"
                    "- Ignore the teacher's body, moving hand, shadow, glare, or partially covered scribbles; "
                    "use only the clearest written content visible on the page.\n"
                    "- NEVER repeat content already covered on an earlier page. If a page has no new material, "
                    "write '## Page <number>: Revisited - see earlier section' and nothing else.\n"
                    "- Use simple English, plain math notation (x^2, pi, theta), no markdown bold, no tables, no emojis."
                ]
                for j, p in enumerate(batch):
                    idx = b + j + 1
                    speech = transcript_for_range(transcript, *boundaries[b + j])
                    label = f"\n--- Board Page {idx} (timestamp {int(p['start'])}s-{int(p['end'])}s) ---\nSpoken explanation for this page:\n{speech or '(captions unavailable - describe the board content only)'}\n"
                    parts.append(label)
                    with Image.open(p["path"]) as im:
                        parts.append(im.convert("RGB"))
                try:
                    text = _generate_with_gemini(parts)
                    sections.update(_parse_page_sections(text, len(selected)))
                except Exception as e:
                    print(f"AI notes batch {b // batch_size + 1} failed:", e)
                jobs[job_id]["status"] = f"Writing AI Enhanced Notes ({min(b + batch_size, len(selected))}/{len(selected)} pages)..."

        # Fallback when Gemini is unavailable: pair each clean visual with its spoken transcript.
        if not sections and transcript:
            for idx, p in enumerate(selected, 1):
                speech = transcript_for_range(transcript, *boundaries[idx - 1])
                bullets = bulletize_transcript(speech)
                if bullets:
                    sections[idx] = ("Lecture Notes", bullets)

        if not sections:
            return False

        ok = _render_handwritten_notes_pdf(selected, sections, output_pdf)
        if ok:
            jobs[job_id]["status"] = "AI Enhanced Handwritten Notes PDF ready."
        return ok
    except Exception as e:
        print("AI Notes Error:", e)
        return False


def _frame_metrics(frame_bgr):
    """Lighting-normalized structural signature plus clarity/occlusion signals."""
    small = cv2.resize(frame_bgr, (192, 96), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    norm = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    norm = cv2.GaussianBlur(norm, (3, 3), 0)
    tiles = norm.reshape(8, 12, 12, 16).mean(axis=(1, 3))

    med_gray = cv2.cvtColor(cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(med_gray, cv2.CV_64F).var())
    darkness = float(np.mean(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) < 65))
    return {
        "tiles": tiles,
        "sharpness": sharpness,
        "darkness": darkness,
        "phash": imagehash.phash(Image.fromarray(norm)),
    }


def _frame_difference(a, b):
    """Discard the top 25% outlier tiles so a moving hand/shadow cannot fake a page turn."""
    diffs = np.abs(a["tiles"] - b["tiles"]).ravel()
    kept = np.sort(diffs)[: int(len(diffs) * 0.75)]
    return (
        float(np.mean(kept > 9.0)),
        float(np.mean(diffs > 11.0)),
        float(np.mean(diffs) / 255.0),
        int(a["phash"] - b["phash"]),
    )


def _is_page_change(a, b):
    """A real page/topic change shifts most of the page; a hand/shadow only affects a few tiles."""
    trimmed_changed, raw_changed, _, phash_dist = _frame_difference(a, b)
    return (
        (trimmed_changed >= 0.22 and phash_dist >= 12)
        or (raw_changed >= 0.35 and phash_dist >= 18)
        or (phash_dist >= 26 and trimmed_changed >= 0.15)
    )


def _is_page_drift(a, b):
    trimmed_changed, raw_changed, _, phash_dist = _frame_difference(a, b)
    return (trimmed_changed >= 0.18 and phash_dist >= 10) or (phash_dist >= 22 and raw_changed >= 0.18)


def _is_same_page(a, b):
    trimmed_changed, _, _, phash_dist = _frame_difference(a, b)
    return phash_dist <= 4 or (trimmed_changed < 0.08 and phash_dist < 7)


def _enhance_frame(frame_bgr):
    """Even out shadows/lighting and gently sharpen the chosen final frame."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB)
    blur = cv2.GaussianBlur(out, (0, 0), 0.8)
    out = cv2.addWeighted(out, 1.12, blur, -0.12, 0)
    return Image.fromarray(out)


def _pick_clearest_final_frame(tail, seg_max_sharp, seg_min_dark):
    """Prefer the last settled frame that is sharp and free of hand/shadow occlusion."""
    best = None
    best_score = -1e9
    count = max(1, len(tail))
    for i, (metrics, frame) in enumerate(tail):
        sharp_ratio = metrics["sharpness"] / max(1.0, seg_max_sharp)
        recency = (i + 1) / count
        shadow_penalty = max(0.0, metrics["darkness"] - seg_min_dark) * 6.0
        blur_penalty = 0.6 if sharp_ratio < 0.35 else 0.0
        score = 0.45 * sharp_ratio + 0.35 * recency - shadow_penalty - blur_penalty
        if score > best_score:
            best_score = score
            best = (metrics, frame)
    return best


def extract_clean_pages(video_path, slides_dir, job_id):
    """Group near-duplicate frames into page segments and keep one clearest final frame each."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0.0

    base_interval = 2.0 if duration <= 1200 else (3.0 if duration <= 3600 else 5.0)
    interval = max(base_interval, duration / 1200) if duration else 2.0
    frame_step = max(1, int(round(fps * interval)))

    accepted = []
    tail = []
    anchor = None
    seg_start = 0.0
    seg_end = 0.0
    seg_max_sharp = 1.0
    seg_min_dark = 1.0
    samples = 0

    def commit_segment(end_time):
        nonlocal tail
        if not tail:
            return
        best = _pick_clearest_final_frame(tail, seg_max_sharp, seg_min_dark)
        tail = []
        if best is None:
            return
        metrics, frame = best
        if any(_is_same_page(metrics, a["metrics"]) for a in accepted):
            return
        path = f"{slides_dir}/slide_{len(accepted) + 1:04d}.jpg"
        _enhance_frame(frame).save(path, "JPEG", quality=92)
        accepted.append({
            "path": path,
            "metrics": metrics,
            "start": seg_start,
            "end": end_time,
        })

    frame_idx = 0
    while frame_idx < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / fps
        h, w = frame.shape[:2]
        if w > 960:
            frame = cv2.resize(frame, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
        metrics = _frame_metrics(frame)
        metrics["timestamp"] = timestamp
        samples += 1

        if anchor is None:
            seg_start = timestamp
            anchor = metrics
            seg_max_sharp = max(1.0, metrics["sharpness"])
            seg_min_dark = metrics["darkness"]
        else:
            changed, _, _, phash_dist = _frame_difference(metrics, anchor)
            # Sudden broad change = page turn/erase; sustained drift = substantial new writing.
            drift = _is_page_drift(metrics, anchor)
            seg_duration = timestamp - seg_start
            if _is_page_change(metrics, anchor) or (drift and seg_duration >= 15) or (seg_duration > 600 and drift):
                commit_segment(timestamp)
                seg_start = timestamp
                anchor = metrics
                seg_max_sharp = max(1.0, metrics["sharpness"])
                seg_min_dark = metrics["darkness"]
            else:
                # Gradually shift the anchor as ink accumulates on the same page.
                if len(tail) >= 4 and (changed >= 0.06 or phash_dist >= 8):
                    anchor = tail[-3][0]
                seg_max_sharp = max(seg_max_sharp, metrics["sharpness"])
                seg_min_dark = min(seg_min_dark, metrics["darkness"])

        tail.append((metrics, frame))
        if len(tail) > 6:
            tail.pop(0)
        seg_end = timestamp

        if samples % 8 == 0:
            jobs[job_id]["status"] = (
                f"Deduplicating board frames: {int(timestamp / 60)}/{int(duration / 60)} min "
                f"({len(accepted)} distinct pages kept)..."
            )
        frame_idx += frame_step

    cap.release()
    commit_segment(seg_end)
    return accepted


def process_video_job(job_id: str, video_path: str, is_url: bool, make_ai_notes: bool):
    job_dir = f"workspace/{job_id}"
    slides_dir = f"{job_dir}/slides"
    os.makedirs(slides_dir, exist_ok=True)
    video_id = extract_video_id(video_path) if is_url else None

    try:
        if is_url:
            jobs[job_id]["status"] = "Fetching lecture video from YouTube..."
            video_path = download_youtube_video(video_path, job_dir)

        jobs[job_id]["status"] = "Scanning lecture board & strictly deduplicating frames..."
        pages = extract_clean_pages(video_path, slides_dir, job_id)
        if os.path.exists(video_path):
            os.remove(video_path)

        if not pages:
            jobs[job_id]["state"] = "error"
            jobs[job_id]["status"] = "No distinct board pages detected in this video."
            return

        slide_files = [p["path"] for p in pages]
        slides_pdf = f"{job_dir}/Clean_Board_Slides.pdf"
        with open(slides_pdf, "wb") as f:
            f.write(img2pdf.convert(slide_files))
        jobs[job_id]["slides_pdf"] = slides_pdf

        if make_ai_notes:
            notes_pdf = f"{job_dir}/AI_Enhanced_Notes.pdf"
            ok = generate_ai_notes_pdf(pages, notes_pdf, job_id, video_id=video_id)
            if ok:
                jobs[job_id]["notes_pdf"] = notes_pdf

        jobs[job_id]["state"] = "done"
        jobs[job_id]["status"] = f"Complete! {len(pages)} clean, deduplicated board pages extracted."

    except Exception as e:
        jobs[job_id]["state"] = "error"
        jobs[job_id]["status"] = f"Processing failed: {str(e)[:300]}"


def extract_video_id(url: str):
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]{11})", url)
    return match.group(1) if match else None


def process_caption_job(job_id: str, url: str, manual_text: str):
    job_dir = f"workspace/{job_id}"
    os.makedirs(job_dir, exist_ok=True)
    try:
        if not GEMINI_KEY:
            raise Exception("GEMINI_API_KEY missing hai Render Environment mein!")

        transcript_text = manual_text.strip()
        if not transcript_text and url.strip():
            jobs[job_id]["status"] = "Fetching YouTube captions..."
            vid = extract_video_id(url)
            if not vid:
                raise Exception("Invalid YouTube link!")
            try:
                data = YouTubeTranscriptApi.get_transcript(vid, languages=['en', 'hi', 'en-IN'])
                transcript_text = " ".join([x["text"] for x in data])
            except Exception:
                raise Exception("YouTube ne Render server par captions block kar diye. Niche box mein captions paste ya file upload karo!")

        if not transcript_text:
            raise Exception("YouTube link, caption text, ya file mein se koi ek zaroor daalo!")

        # 6 ghante ke lecture ko 25,000 characters ke parts mein divide karna
        chunk_size = 25000
        chunks = [transcript_text[i:i+chunk_size] for i in range(0, len(transcript_text), chunk_size)]
        all_notes = []

        for idx, chunk in enumerate(chunks, 1):
            jobs[job_id]["status"] = f"Writing Detailed AI Notes (Part {idx}/{len(chunks)})..."
            prompt = (
                f"You are an expert engineering/science teacher. This is Part {idx} of {len(chunks)} of a long lecture transcript "
                "(it may be in Hindi, Hinglish, or English). Cover EVERY single topic, subtopic, formula, truth table, example, "
                "and concept explained in this part in complete detail. Write exam-oriented study notes STRICTLY in clear English "
                "using # for headings and - for bullet points. Do not skip anything and do not use ** or emojis.\n\nTranscript:\n" + chunk
            )
            all_notes.append(_generate_with_gemini(prompt))

        full_notes = "\n\n".join(all_notes)

        pdf = HandwrittenPDF("Board2Notes - Complete Lecture Notes")
        pdf.register_fonts()
        pdf.add_page()
        pdf.set_font(HAND_FONT, "", 10)
        pdf.set_text_color(110, 120, 135)
        pdf.cell(0, 6, "Structured handwritten-style study notes", ln=True)
        pdf.ln(2)
        write_note_lines(pdf, full_notes, body_size=11.5)

        notes_pdf = f"{job_dir}/AI_Enhanced_Notes.pdf"
        pdf.output(notes_pdf)

        jobs[job_id]["notes_pdf"] = notes_pdf
        jobs[job_id]["state"] = "done"
        jobs[job_id]["status"] = f"Complete! Full {len(chunks)}-part AI Notes PDF Ready."
    except Exception as e:
        jobs[job_id]["state"] = "error"
        jobs[job_id]["status"] = f"Failed: {str(e)}"



@app.get("/")
def home():
    return {"message": "Board2Notes Engine is LIVE"}


@app.post("/process-url")
def process_url(url: str = Form(...), ai_notes: bool = Form(True)):
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"state": "processing", "status": "Initializing request...", "slides_pdf": None, "notes_pdf": None}
    threading.Thread(target=process_video_job, args=(job_id, url, True, ai_notes)).start()
    return {"job_id": job_id}


@app.post("/process-upload")
async def process_upload(file: UploadFile = File(...), ai_notes: bool = Form(True)):
    job_id = str(uuid.uuid4())[:8]
    job_dir = f"workspace/{job_id}"
    os.makedirs(job_dir, exist_ok=True)
    file_path = f"{job_dir}/uploaded.mp4"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    jobs[job_id] = {"state": "processing", "status": "Upload complete. Starting board scan...", "slides_pdf": None, "notes_pdf": None}
    threading.Thread(target=process_video_job, args=(job_id, file_path, False, ai_notes)).start()
    return {"job_id": job_id}


@app.post("/process-captions")
async def process_captions(
    background_tasks: BackgroundTasks,
    url: str = Form(""),
    text: str = Form(""),
    file: UploadFile = File(None),
):
    job_id = str(uuid.uuid4())[:8]
    if file and file.filename:
        raw_bytes = await file.read()
        text = raw_bytes.decode("utf-8", errors="ignore")
    jobs[job_id] = {"state": "processing", "status": "Starting...", "slides_pdf": None, "notes_pdf": None}
    background_tasks.add_task(process_caption_job, job_id, url, text)
    return {"job_id": job_id}



@app.get("/status/{job_id}")
def get_status(job_id: str):
    if job_id not in jobs:
        return {"state": "error", "status": "Invalid session ID."}
    j = jobs[job_id]
    return {
        "state": j["state"],
        "status": j["status"],
        "has_slides": j["slides_pdf"] is not None,
        "has_notes": j["notes_pdf"] is not None,
    }


@app.get("/download/{job_id}/{doc_type}")
def download_pdf(job_id: str, doc_type: str):
    if job_id not in jobs:
        return {"error": "Not found"}
    path = jobs[job_id]["slides_pdf"] if doc_type == "slides" else jobs[job_id]["notes_pdf"]
    if path and os.path.exists(path):
        filename = "Clean_Board_Slides.pdf" if doc_type == "slides" else "AI_Enhanced_Notes.pdf"
        return FileResponse(path, media_type="application/pdf", filename=filename)
    return {"error": "File not ready"}
