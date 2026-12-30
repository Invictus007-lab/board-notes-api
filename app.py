import os
import re
import json
import uuid
import glob
import shutil
import threading
import urllib.parse
import urllib.request
import numpy as np
import cv2

cv2.setNumThreads(1)  # keep CPU/memory predictable on small containers (Render free)
import img2pdf
import imagehash
from PIL import Image
from fpdf import FPDF
import yt_dlp
import google.generativeai as genai
from youtube_transcript_api import YouTubeTranscriptApi
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# TEMPORARY FEATURE FLAG: slide extraction / video download / YouTube cookies pipeline is
# kept intact in this file but disabled by default. Set ENABLE_VIDEO_PIPELINE=1 to re-enable.
ENABLE_VIDEO_PIPELINE = os.environ.get("ENABLE_VIDEO_PIPELINE", "0").strip().lower() in ("1", "true", "yes", "on")


def _load_dotenv(path=".env"):
    """Load KEY=VALUE pairs from a local .env file without overriding real env vars."""
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip().lstrip("\ufeff")
                value = value.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, value)
    except FileNotFoundError:
        pass


_load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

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


def _ensure_gemini():
    global GEMINI_KEY
    if not GEMINI_KEY:
        _load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
        GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
        if GEMINI_KEY:
            genai.configure(api_key=GEMINI_KEY)
    return bool(GEMINI_KEY)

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
    return size > 0 and source != "none", source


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
    {"player_client": ["web", "mweb", "tv_embedded"]},
]

YOUTUBE_NO_COOKIE_PROFILES = [
    {"player_client": ["android_vr"], "player_skip": ["webpage", "configs"]},
    {"player_client": ["android_vr", "ios"]},
    {"player_client": ["tv_embedded", "web_safari"]},
    {"player_client": ["android", "mweb", "web"]},
]


if ENABLE_VIDEO_PIPELINE:
    log_cookie_status()
else:
    print("[Mode] Video/slide pipeline disabled (ENABLE_VIDEO_PIPELINE=0). Cookie-free Transcript-to-Notes mode active.", flush=True)


def log_runtime_status():
    """Report JS runtime availability (needed by yt-dlp for YouTube challenges)."""
    import subprocess
    try:
        out = subprocess.check_output(["deno", "--version"], stderr=subprocess.STDOUT, timeout=5).decode().strip().splitlines()[0]
    except Exception as e:
        out = f"unavailable ({type(e).__name__})"
    ejs_version = "missing"
    try:
        import yt_dlp_ejs
        ejs_version = getattr(yt_dlp_ejs, "__version__", "installed")
    except Exception as e:
        ejs_version = f"import-error:{type(e).__name__}"
    print(f"[YouTube runtime] deno={out}, yt_dlp_ejs={ejs_version}", flush=True)


class _YoutubeLogger:
    """Surface yt-dlp warnings/errors in Render logs without printing secrets."""

    def debug(self, msg):
        if msg and not msg.startswith("_[") and len(msg) < 400:
            print(f"[yt-dlp debug] {msg}", flush=True)

    def warning(self, msg):
        print(f"[yt-dlp warning] {msg}", flush=True)

    def error(self, msg):
        print(f"[yt-dlp error] {msg}", flush=True)


if ENABLE_VIDEO_PIPELINE:
    log_runtime_status()


def _has_video_stream(path: str) -> bool:
    """Check that a downloaded file actually contains decodable video frames."""
    try:
        cap = cv2.VideoCapture(path)
        ok = cap.isOpened()
        if ok:
            ok, _ = cap.read()
        cap.release()
        return bool(ok)
    except Exception:
        return False


def download_youtube_video(url: str, job_dir: str):
    """Download a YouTube lecture; return (video_path, youtube_title)."""
    has_cookies, _ = log_cookie_status()
    profiles = YOUTUBE_COOKIE_PROFILES if has_cookies else YOUTUBE_NO_COOKIE_PROFILES
    output_template = f"{job_dir}/lecture.%(ext)s"
    errors = []

    for profile in profiles:
        profile = dict(profile)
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
        }
        if profile:
            ydl_opts["extractor_args"] = {"youtube": profile}
        if has_cookies:
            ydl_opts["cookiefile"] = COOKIE_FILE

        client_label = profile.get("player_client", ["default"])[0]
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
            downloaded = [p for p in glob.glob(f"{job_dir}/lecture.*") if not p.endswith((".part", ".ytdl"))]
            videos = [p for p in downloaded if _has_video_stream(p)]
            if videos:
                title = _safe_name((info or {}).get("title") or "")
                return max(videos, key=os.path.getsize), title
            errors.append(f"{client_label}: no playable video file")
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

FONT_DIR = os.path.join(APP_DIR, "fonts")
FONT_REGULAR = os.path.join(FONT_DIR, "Kalam-Regular.ttf")
FONT_BOLD = os.path.join(FONT_DIR, "Kalam-Bold.ttf")
FONT_MATH = os.path.join(FONT_DIR, "DejaVuSans.ttf")
HAND_FONT = "Kalam" if os.path.isfile(FONT_REGULAR) else "Helvetica"
HAND_BOLD = "B" if os.path.isfile(FONT_BOLD) or HAND_FONT == "Helvetica" else ""
MATH_FONT = "MathSans" if os.path.isfile(FONT_MATH) else HAND_FONT


SUB_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

INK_TITLE = (20, 52, 118)
INK_HEAD = (28, 68, 142)
INK_BLUE = (24, 62, 148)
INK_BODY = (28, 56, 126)
INK_SOFT = (95, 115, 145)
INK_GREEN = (18, 104, 62)
GRID_MINOR = (230, 240, 252)
GRID_MAJOR = (208, 225, 245)
BOX_FILL = (236, 245, 255)
BOX_BORDER = (59, 130, 246)
SAMJHO_FILL = (238, 250, 242)
SAMJHO_BORDER = (110, 190, 140)
SAMJHO_LABEL = "Samjho Asaan Bhasha Mein"
SAMJHO_LINE_RE = re.compile(r"^samjho(?:\s+asaan\s+bhasha\s+mein)?\s*[:\-–—]?\s*(.*)$", re.I)


def clean_note_text(text):
    """Keep math/Greek/Hinglish glyphs and strip markdown noise."""
    text = text.replace("**", "").replace("__", "").replace("`", "")
    allowed = set("–—’“”•→≤≥±×÷≈≠°²³′∞√μπθΔλΩαβ₁₂₃₀₄₅₆₇₈₉")
    out = []
    for ch in text:
        code = ord(ch)
        if (
            ch in "\n\t"
            or 32 <= code <= 0x024F
            or 0x0370 <= code <= 0x03FF
            or 0x0900 <= code <= 0x097F
            or 0x2070 <= code <= 0x209F
            or 0x2200 <= code <= 0x22FF
            or ch in allowed
        ):
            out.append(ch)
        else:
            out.append(" ")
    return "".join(out)


def _humanize_math(text):
    """Render plain-text math from the model with Greek letters and true sub/superscripts."""
    text = re.sub(r"\bmu[\s_,]*2[\s_,]*2?1\b", "μ₂₁", text)
    text = re.sub(r"\bmu[\s_,]*1[\s_,]*1?2\b", "μ₁₂", text)
    text = re.sub(r"\bmu[\s_]*([12][12]?)\b", lambda m: "μ" + m.group(1).translate(SUB_DIGITS), text)
    text = re.sub(r"\bmu\b", "μ", text)
    text = re.sub(r"\bμ[\s_]*([12][12]?)\b", lambda m: "μ" + m.group(1).translate(SUB_DIGITS), text)
    text = re.sub(r"\b([A-Za-zμπθΔ])_\{?([A-Za-z0-9]+)\}?", lambda m: m.group(1) + m.group(2).translate(SUB_DIGITS), text)
    text = re.sub(r"\b([A-Za-zμπθΔ])([12])\b", lambda m: m.group(1) + m.group(2).translate(SUB_DIGITS), text)
    text = re.sub(r"\b([RrfvuμFC])\s+([12])\b", lambda m: m.group(1) + m.group(2).translate(SUB_DIGITS), text)
    text = re.sub(r"\^(\d+)", lambda m: m.group(1).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")), text)
    text = re.sub(r"\bv_prime\b|\bv dash\b|\bv prime\b", "v′", text, flags=re.I)
    text = re.sub(r"\b([A-Za-z])'(?=[\s),=:]|$)", r"\1′", text)
    text = re.sub(r"\b(infinity)\b", "∞", text, flags=re.I)
    text = re.sub(r"\btheta\b", "θ", text)
    text = re.sub(r"\bpi\b", "π", text)
    text = re.sub(r"\bDelta\b", "Δ", text)
    text = re.sub(r"\bsqrt\b", "√", text)
    text = text.replace(">=", "≥").replace("<=", "≤").replace("!=", "≠").replace("->", "→")
    return text


class HandwrittenPDF(FPDF):
    """Blue-ink handwritten exam notes on light grid paper."""

    def __init__(self, title="Board2Notes - AI Enhanced Handwritten Notes"):
        super().__init__()
        self.doc_title = clean_note_text(title)
        self.set_auto_page_break(auto=True, margin=18)
        self.set_margins(16, 23, 16)

    def register_fonts(self):
        if os.path.isfile(FONT_REGULAR):
            self.add_font(HAND_FONT, "", FONT_REGULAR)
        if os.path.isfile(FONT_BOLD):
            self.add_font(HAND_FONT, "B", FONT_BOLD)
        if os.path.isfile(FONT_MATH):
            self.add_font(MATH_FONT, "", FONT_MATH)
        self.set_font(HAND_FONT, "", 11)
        self.hand_glyphs = set(self.current_font.glyph_ids)
        self.set_font(MATH_FONT if os.path.isfile(FONT_MATH) else HAND_FONT, "", 11)
        self.math_glyphs = set(self.current_font.glyph_ids)
        self.set_font(HAND_FONT, "", 11)
        return self

    def _draw_grid(self):
        self.set_fill_color(251, 253, 255)
        self.rect(0, 0, self.w, self.h, "F")
        for x in range(0, int(self.w) + 1, 5):
            major = x % 25 == 0
            self.set_draw_color(*(GRID_MAJOR if major else GRID_MINOR))
            self.set_line_width(0.22 if major else 0.08)
            self.line(x, 0, x, self.h)
        for y in range(0, int(self.h) + 1, 5):
            major = y % 25 == 0
            self.set_draw_color(*(GRID_MAJOR if major else GRID_MINOR))
            self.set_line_width(0.22 if major else 0.08)
            self.line(0, y, self.w, y)
        # Classic exam-notes left margin rule
        self.set_draw_color(238, 186, 186)
        self.set_line_width(0.3)
        self.line(12, 20, 12, self.h - 10)

    def header(self):
        self._draw_grid()
        self.set_fill_color(247, 251, 255)
        self.rect(0, 0, self.w, 20, "F")
        self.set_fill_color(37, 99, 235)
        self.rect(0, 0, self.w, 2.5, "F")
        self.set_font(HAND_FONT, HAND_BOLD, 12)
        self.set_text_color(*INK_TITLE)
        self.set_xy(self.l_margin, 7)
        self.cell(self.epw, 7, self.doc_title, align="L", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(147, 197, 253)
        self.set_line_width(0.4)
        self.line(self.l_margin, 18.5, self.w - self.r_margin, 18.5)
        self.set_y(23)

    def footer(self):
        self.set_y(-10)
        self.set_font(HAND_FONT, "", 8.5)
        self.set_text_color(125, 145, 175)
        self.cell(self.epw, 5, f"Board2Notes AI  -  Page {self.page_no()}", align="C", new_x="LMARGIN", new_y="NEXT")


def _font_style(bold=False):
    return "B" if bold and HAND_BOLD else ""


def _wrap_mixed(pdf, text, max_w, size, bold=False):
    """Word-wrap using real per-glyph font widths so no line can overflow the margin."""
    lines, cur = [], ""
    for word in text.split(" "):
        trial = (cur + " " + word) if cur else word
        if cur and _expr_width(pdf, trial, size, pdf.hand_glyphs, pdf.math_glyphs, bold=bold) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
        if cur and _expr_width(pdf, cur, size, pdf.hand_glyphs, pdf.math_glyphs, bold=bold) > max_w:
            chunk = ""
            for ch in cur:
                if chunk and _expr_width(pdf, chunk + ch, size, pdf.hand_glyphs, pdf.math_glyphs, bold=bold) > max_w:
                    lines.append(chunk)
                    chunk = ch
                else:
                    chunk += ch
            cur = chunk
    if cur or not lines:
        lines.append(cur)
    return lines


def _block(pdf, text, size=11.2, color=INK_BLUE, bold=False, h=6.2, indent=0):
    """Every text block starts at the left margin and wraps inside the page."""
    x0 = pdf.l_margin + indent
    lines = _wrap_mixed(pdf, text, pdf.epw - indent - 2.0, size, bold=bold)
    _ensure_space(pdf, len(lines) * h + 2)
    y = pdf.get_y()
    for line in lines:
        _draw_expr(pdf, line, x0, y + h - 1.0, size, color, pdf.hand_glyphs, pdf.math_glyphs, bold=bold)
        y += h
    pdf.set_y(y)
    pdf.set_x(pdf.l_margin)


def _ensure_space(pdf, needed):
    if pdf.get_y() + needed > pdf.h - pdf.b_margin:
        pdf.add_page()


def _font_for_char(ch, hand_glyphs, math_glyphs, bold=False):
    code = ord(ch)
    if code in hand_glyphs:
        return HAND_FONT, _font_style(bold)
    if code in math_glyphs:
        return MATH_FONT, ""
    return None, ""


def _font_runs(text, hand_glyphs, math_glyphs, bold=False):
    """Split a math expression into same-font runs (Kalam handwriting + math font for Greek)."""
    runs = []
    cur_font, cur_style, buf = None, None, ""
    for ch in text:
        font, style = _font_for_char(ch, hand_glyphs, math_glyphs, bold=bold)
        if font is None:
            continue
        if font == cur_font and style == cur_style:
            buf += ch
        else:
            if buf:
                runs.append((cur_font, cur_style, buf))
            cur_font, cur_style, buf = font, style, ch
    if buf:
        runs.append((cur_font, cur_style, buf))
    return runs


def _expr_width(pdf, expr, size, hand_glyphs, math_glyphs, bold=False):
    width = 0.0
    for font, style, run in _font_runs(expr, hand_glyphs, math_glyphs, bold=bold):
        pdf.set_font(font, style, size)
        width += pdf.get_string_width(run)
    return width


def _draw_expr(pdf, expr, x, baseline, size, color, hand_glyphs, math_glyphs, bold=False):
    for font, style, run in _font_runs(expr, hand_glyphs, math_glyphs, bold=bold):
        pdf.set_font(font, style, size)
        pdf.set_text_color(*color)
        pdf.text(x, baseline, run)
        x += pdf.get_string_width(run)
    return x


def _split_top_fraction(expr):
    """Find the first '/' outside parentheses; return (prefix, numerator, denominator, consumed)."""
    term = r"(\([^()]*\)|[A-Za-zμπθΔ0-9′∞√²³₀₁₂₃₄₅₆₇₈₉^_]+)"
    depth = 0
    for i, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "/" and depth == 0:
            left = expr[:i].rstrip()
            right = expr[i + 1:]
            stripped_right = right.lstrip()
            if not left or not stripped_right:
                continue
            m_num = re.search(term + r"$", left)
            m_den = re.match(term, stripped_right)
            if m_num and m_den:
                prefix = expr[:m_num.start()]
                consumed = i + 1 + (len(right) - len(stripped_right)) + len(m_den.group(1))
                return prefix, m_num.group(1), m_den.group(1), consumed
    return None


def _math_atoms(expr):
    """Parse a formula into text, bracketed groups and proper stacked fractions."""
    atoms = []
    i = 0
    n = len(expr)
    while i < n:
        split = _split_top_fraction(expr[i:])
        if split:
            prefix, num, den, consumed = split
            if prefix:
                atoms.extend(_math_atoms(prefix))
            atoms.append(("frac", num, den))
            i += consumed
            continue
        if expr[i] == "(":
            close = expr.find(")", i + 1)
            if close > i + 1 and "(" not in expr[i + 1:close]:
                atoms.append(("txt", "("))
                atoms.extend(_math_atoms(expr[i + 1:close]))
                atoms.append(("txt", ")"))
                i = close + 1
                continue
        j = i + 1
        while j < n and expr[j] not in ("/", "("):
            j += 1
        atoms.append(("txt", expr[i:j]))
        i = j
    return atoms


def _clean_math_atom(text):
    """Convert spelled-out math words inside equation atoms into real symbols."""
    text = _humanize_math(text)
    text = re.sub(r"\bμ\s*([12])\s*[,.]?\s*([12])\b", lambda m: "μ" + m.group(1).translate(SUB_DIGITS) + m.group(2).translate(SUB_DIGITS), text)
    text = re.sub(r"\bequals\b", "=", text, flags=re.I)
    text = re.sub(r"\bminus\b", "-", text, flags=re.I)
    text = re.sub(r"\bdivided by\b", "/", text, flags=re.I)
    return text


def _atom_metrics(pdf, atom, size, hand_glyphs, math_glyphs):
    lh = size * 0.55
    if atom[0] == "frac":
        sub_size = size * 0.82
        num_w = _expr_width(pdf, _clean_math_atom(atom[1]), sub_size, hand_glyphs, math_glyphs)
        den_w = _expr_width(pdf, _clean_math_atom(atom[2]), sub_size, hand_glyphs, math_glyphs)
        return max(num_w, den_w) + 2.0, 2 * (sub_size * 0.55) + 1.8
    return _expr_width(pdf, _clean_math_atom(atom[1]), size, hand_glyphs, math_glyphs), lh


def _expand_wide_atoms(pdf, atoms, max_width, size, hand_glyphs, math_glyphs):
    """Split overlong prose atoms so no atom can ever exceed the usable width."""
    out = []
    for pos, atom in enumerate(atoms):
        if atom[0] == "txt":
            text = _clean_math_atom(atom[1])
            if _expr_width(pdf, text, size, hand_glyphs, math_glyphs) > max_width - 2.0:
                chunks = _wrap_mixed(pdf, text, max_width - 3.0, size)
                for idx, chunk in enumerate(chunks):
                    trailing = " " if (idx == len(chunks) - 1 and pos + 1 < len(atoms)) else ""
                    out.append(("txt", chunk + trailing))
                continue
        out.append(atom)
    return out


def _plan_formula_lines(pdf, expr, x0, max_width, size, hand_glyphs, math_glyphs):
    """Lay out formula atoms into wrapped lines; returns (lines, total_height)."""
    atoms = _expand_wide_atoms(pdf, _math_atoms(expr), max_width, size, hand_glyphs, math_glyphs)
    lines, line_items, line_h, x = [], [], size * 0.55, x0
    base_lh = size * 0.55
    for atom in atoms:
        w, h = _atom_metrics(pdf, atom, size, hand_glyphs, math_glyphs)
        if line_items and x + w > x0 + max_width:
            lines.append((line_items, line_h))
            line_items, line_h, x = [], base_lh, x0
        line_items.append((atom, x, h))
        x += w
        line_h = max(line_h, h)
    if line_items or not lines:
        lines.append((line_items, line_h))
    return lines, sum(lh + 1.2 for _, lh in lines)


def _draw_planned_formula(pdf, lines, x0, y0, size, color, hand_glyphs, math_glyphs):
    y = y0
    for items, lh in lines:
        baseline = y + lh - 1.0
        for atom, ax, _ in items:
            if atom[0] == "frac":
                sub_size = size * 0.82
                sub_lh = sub_size * 0.55
                num = _clean_math_atom(atom[1])
                den = _clean_math_atom(atom[2])
                num_w = _expr_width(pdf, num, sub_size, hand_glyphs, math_glyphs)
                den_w = _expr_width(pdf, den, sub_size, hand_glyphs, math_glyphs)
                bar_w = max(num_w, den_w) + 2.0
                _draw_expr(pdf, num, ax + (bar_w - num_w) / 2, y + sub_lh * 0.85, sub_size, color, hand_glyphs, math_glyphs)
                pdf.set_draw_color(*color)
                pdf.set_line_width(0.35)
                pdf.line(ax, y + sub_lh + 0.6, ax + bar_w, y + sub_lh + 0.6)
                _draw_expr(pdf, den, ax + (bar_w - den_w) / 2, y + sub_lh + 1.3 + sub_lh * 0.85, sub_size, color, hand_glyphs, math_glyphs)
            else:
                _draw_expr(pdf, _clean_math_atom(atom[1]), ax, baseline, size, color, hand_glyphs, math_glyphs)
        y += lh + 1.2
    pdf.set_y(y)
    pdf.set_x(pdf.l_margin)
    return y


def _draw_formula(pdf, expr, y_top, boxed=False, size=11.0, color=INK_BODY):
    x0 = pdf.l_margin + (4 if boxed else 0)
    width = pdf.epw - (8 if boxed else 0) - 2.0
    lines, total_h = _plan_formula_lines(pdf, expr, x0, width, size, pdf.hand_glyphs, pdf.math_glyphs)
    pad = 2.2 if boxed else 0.0
    _ensure_space(pdf, total_h + 2 * pad + 2)
    y = pdf.get_y() + pad
    if boxed:
        pdf.set_fill_color(*BOX_FILL)
        pdf.set_draw_color(*BOX_BORDER)
        pdf.set_line_width(0.45)
        pdf.rect(pdf.l_margin, y - 1.0, pdf.epw, total_h + 2.5, style="FD")
        pdf.set_fill_color(37, 99, 235)
        pdf.rect(pdf.l_margin, y - 1.0, 1.3, total_h + 2.5, "F")
    _draw_planned_formula(pdf, lines, x0, y, size, color, pdf.hand_glyphs, pdf.math_glyphs)
    if boxed:
        pdf.set_y(y + total_h + 2.8)
        pdf.set_x(pdf.l_margin)


def _split_step_body(body):
    """Separate a derivation step into (lead prose, equation, trailing prose)."""
    eq_at = body.find("=")
    if eq_at < 0:
        return body, "", ""
    prefix = body[:eq_at].rstrip()
    lead = ""
    if prefix and (":" in prefix or len(prefix.split()) > 7 or len(prefix) > 75):
        lead = prefix
        equation = body[eq_at:].lstrip()
    else:
        equation = body
    m = re.search(
        r"(,\s*(?:labeled|labelled|where|which|called)\b|\.\s*(?:This|Hence|Thus)\b)",
        equation,
        re.I,
    )
    tail = ""
    if m:
        tail = equation[m.start():].strip(" ,")
        equation = equation[:m.start()].rstrip(" ,;")
    return lead, equation, tail


def _draw_step_badge(pdf, number, y):
    pdf.set_fill_color(37, 99, 235)
    pdf.circle(8.0, y + 3.3, 3.0, "F")
    pdf.set_font(MATH_FONT, "", 8)
    pdf.set_text_color(255, 255, 255)
    pdf.text(8.0 - pdf.get_string_width(str(number)) / 2, y + 4.7, str(number))
    pdf.set_draw_color(191, 219, 254)
    pdf.set_line_width(0.3)
    pdf.line(13.5, y + 6.5, 13.5, y + 14)
    pdf.set_x(pdf.l_margin)


def _draw_lens_diagram(pdf, y_top):
    """Code-drawn schematic of a thin convex lens (no photos)."""
    _ensure_space(pdf, 62)
    y = y_top + 2
    x0, x1 = pdf.l_margin + 4, pdf.w - pdf.r_margin - 4
    cx = (x0 + x1) / 2
    axis_y = y + 27
    lens_h, lens_w = 34.0, 7.0

    pdf.set_fill_color(228, 241, 255)
    pdf.set_draw_color(37, 99, 235)
    pdf.set_line_width(0.6)
    pts = []
    for k in range(25):
        dy = -lens_h / 2 + k * lens_h / 24
        bulge = 5.5 * (1 - (2 * dy / lens_h) ** 2)
        pts.append((cx - lens_w / 2 - bulge, axis_y + dy))
    for k in range(24, -1, -1):
        dy = -lens_h / 2 + k * lens_h / 24
        bulge = 5.5 * (1 - (2 * dy / lens_h) ** 2)
        pts.append((cx + lens_w / 2 + bulge, axis_y + dy))
    pdf.polygon(pts, style="FD")

    # Principal axis (dashed)
    pdf.set_draw_color(100, 130, 175)
    pdf.set_line_width(0.3)
    for x in range(int(x0), int(x1) - 3, 6):
        pdf.line(x, axis_y, min(x + 3.5, x1 - 3), axis_y)
    pdf.line(x1 - 3, axis_y, x1, axis_y - 1)
    pdf.line(x1 - 3, axis_y, x1, axis_y + 1)

    # Optical center and focal points
    for fx, label in [(cx - 36, "F1"), (cx, "O"), (cx + 36, "F")]:
        pdf.set_fill_color(30, 64, 120)
        pdf.circle(fx, axis_y, 0.9, "F")
        pdf.set_font(HAND_FONT, "", 8.5)
        pdf.set_text_color(*INK_HEAD)
        pdf.text(fx - pdf.get_string_width(label) / 2, axis_y + 5.5, label)

    # Incident parallel rays and refracted rays through focus
    pdf.set_draw_color(220, 90, 50)
    pdf.set_line_width(0.5)
    for off in (-12, 12):
        pdf.line(x0 + 8, axis_y + off, cx - lens_w / 2 - 4, axis_y + off)
        pdf.line(cx + lens_w / 2 + 4, axis_y + off, cx + 36, axis_y)
        ax = cx - lens_w / 2 - 9
        pdf.line(ax, axis_y + off, ax + 3, axis_y + off - 1.1)
        pdf.line(ax, axis_y + off, ax + 3, axis_y + off + 1.1)

    # Medium and curvature labels drawn via font-aware helper
    for label, lx, ly in [
        ("μ₁", x0 + 14, axis_y - 17),
        ("μ₂", cx - 4, axis_y - lens_h / 2 - 3),
        ("μ₁", x1 - 20, axis_y - 17),
        ("R₁", cx - 22, axis_y + 16),
        ("R₂", cx + 16, axis_y + 16),
        ("u = ∞", x0 + 6, axis_y + 18),
        ("v = f", x1 - 20, axis_y + 18),
    ]:
        _draw_expr(pdf, label, lx, ly, 9.5, INK_HEAD, pdf.hand_glyphs, pdf.math_glyphs)

    pdf.set_font(HAND_FONT, "", 8.5)
    pdf.set_text_color(*INK_SOFT)
    caption = "Fig. Thin convex lens: refraction at two spherical surfaces (schematic)"
    pdf.text(x0, y + 55.5, caption)
    pdf.set_draw_color(191, 219, 254)
    pdf.set_line_width(0.4)
    pdf.line(x0, y + 57, x1, y + 57)
    pdf.set_y(y + 61)
    pdf.set_x(pdf.l_margin)


def _draw_flow_diagram(pdf, headings):
    """Generic code-drawn topic flow for lectures without an optics diagram."""
    items = [h for h in headings if h][:4]
    if len(items) < 2:
        return
    _ensure_space(pdf, 32)
    y = pdf.get_y() + 2
    width = (pdf.epw - 12) / len(items)
    for i, label in enumerate(items):
        x = pdf.l_margin + i * (width + 4)
        short = label if len(label) <= 22 else label[:20] + "…"
        pdf.set_fill_color(*BOX_FILL)
        pdf.set_draw_color(*BOX_BORDER)
        pdf.set_line_width(0.4)
        pdf.rect(x, y, width, 15, style="FD")
        for k, fline in enumerate(_wrap_mixed(pdf, short, width - 3, 9, bold=True)):
            _draw_expr(pdf, fline, x + (width - _expr_width(pdf, fline, 9, pdf.hand_glyphs, pdf.math_glyphs, bold=True)) / 2,
                       y + 5.5 + k * 5, 9, INK_HEAD, pdf.hand_glyphs, pdf.math_glyphs, bold=True)
        pdf.set_x(pdf.l_margin)
        if i + 1 < len(items):
            arrow_x = x + width + 0.8
            pdf.set_draw_color(37, 99, 235)
            pdf.line(arrow_x, y + 7.5, arrow_x + 2.4, y + 7.5)
            pdf.line(arrow_x + 1.6, y + 6.7, arrow_x + 2.4, y + 7.5)
            pdf.line(arrow_x + 1.6, y + 8.3, arrow_x + 2.4, y + 7.5)
    pdf.set_y(y + 19)
    pdf.set_x(pdf.l_margin)


def write_note_lines(pdf, text, body_size=11.5):
    pdf.set_x(pdf.l_margin)
    for raw in clean_note_text(text).splitlines():
        line = _humanize_math(raw.strip())
        if not line:
            pdf.ln(2)
            continue
        if line.startswith("#"):
            heading = line.lstrip("#").strip()
            if heading:
                _block(pdf, heading, size=12.5, color=INK_HEAD, bold=True, h=7)
        else:
            _block(pdf, line, size=body_size, color=INK_BODY, h=6.2)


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
            cfg = genai.types.GenerationConfig(temperature=0.2)
            return genai.GenerativeModel(name).generate_content(parts, generation_config=cfg).text or ""
        except Exception as e:
            last_err = e
            msg = str(e).lower()
            if "404" not in msg and "not found" not in msg and "unsupported" not in msg:
                break
    raise last_err or RuntimeError("No usable Gemini model found")


def _normalize_captions(data):
    return [
        {
            "start": float(item.get("start", 0) or 0),
            "text": " ".join(str(item.get("text", "")).split()),
        }
        for item in (data or [])
        if item.get("text") and str(item.get("text", "")).strip()
    ]


_TS_RE = re.compile(r"(?:(\d+):)?(\d+):(\d+)[.,](\d+)\s*-->\s*")


def _parse_subtitle_text(content):
    """Parse WebVTT/SRT text into timestamped lines, removing rolling-caption duplicates."""
    tag_re = re.compile(r"<[^>]+>")
    segs = []
    content = (content or "").replace("\ufeff", "")
    for block in re.split(r"\r?\n\s*\r?\n", content):
        lines = block.splitlines()
        start = None
        text_lines = []
        for line in lines:
            m = _TS_RE.search(line)
            if m:
                if start is None:
                    h = int(m.group(1) or 0)
                    start = h * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4).ljust(3, "0")[:3]) / 1000.0
                continue
            s = line.strip()
            if start is not None and s and not s.isdigit() and not s.startswith(("WEBVTT", "NOTE", "STYLE", "Kind:", "Language:")):
                clean = tag_re.sub("", s).replace("&nbsp;", " ").replace("&amp;", "&").strip()
                if clean:
                    text_lines.append(clean)
        text = " ".join(text_lines).strip()
        if start is not None and text:
            if not segs or segs[-1]["text"] != text:
                segs.append({"start": start, "text": text})
    return segs


def _parse_subtitle_file(path):
    """Parse a WebVTT/SRT file into timestamped lines."""
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            content = f.read()
    except Exception:
        return []
    return _parse_subtitle_text(content)


def _manual_transcript_to_text(raw_text, filename=""):
    """Convert pasted text or an uploaded .txt/.srt/.vtt transcript into clean notes input."""
    raw = (raw_text or "").replace("\ufeff", "").strip()
    if not raw:
        return ""
    ext = os.path.splitext(filename or "")[1].lower()
    if ext in (".srt", ".vtt", ".txt") and ("-->" in raw or raw.startswith("WEBVTT")):
        segs = _parse_subtitle_text(raw)
        if segs:
            return _transcript_text(segs)
    if ext in (".srt", ".vtt"):
        segs = _parse_subtitle_text(raw)
        if segs:
            return _transcript_text(segs)
    lines = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        if re.fullmatch(r"\d{1,6}", s) or "-->" in s or s.upper().startswith(("WEBVTT", "NOTE ", "STYLE")):
            continue
        s = re.sub(r"<[^>]+>", "", s).strip()
        if s:
            lines.append(s)
    return "\n".join(lines).strip() or raw


def _ytdlp_captions(video_id, out_dir):
    """Fallback: fetch captions via yt-dlp (works with cookies when transcript API is blocked)."""
    os.makedirs(out_dir, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={video_id}"
    has_cookies, _ = log_cookie_status()
    profiles = (
        [{}] + YOUTUBE_COOKIE_PROFILES[:2]
        if has_cookies
        else [{}, {"player_client": ["web"]}, {"player_client": ["tv_embedded"]}]
    )
    for profile in profiles:
        opts = {
            "quiet": True,
            "no_warnings": True,
            "ignoreerrors": True,
            "skip_download": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en", "en-orig"],
            "subtitlesformat": "vtt",
            "outtmpl": f"{out_dir}/captions.%(ext)s",
            "socket_timeout": 15,
            "retries": 1,
            "extractor_retries": 1,
        }
        if profile:
            opts["extractor_args"] = {"youtube": dict(profile)}
        if has_cookies:
            opts["cookiefile"] = COOKIE_FILE
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.extract_info(url, download=True)
        except Exception as e:
            print("yt-dlp caption fallback:", type(e).__name__, str(e)[:140], flush=True)
        for path in sorted(glob.glob(f"{out_dir}/captions.*.vtt")):
            segs = _parse_subtitle_file(path)
            if segs:
                return segs
    return []


def fetch_transcript_segments(video_id, out_dir=None):
    """Return timestamped captions in any available language (prefer English/Hinglish/Hindi)."""
    if not video_id:
        return []
    try:
        segs = _normalize_captions(YouTubeTranscriptApi.get_transcript(video_id))
        if segs:
            return segs
    except Exception:
        pass
    try:
        preferred = ["en", "en-IN", "en-GB", "hi"]
        for lang in preferred:
            try:
                segs = _normalize_captions(YouTubeTranscriptApi.get_transcript(video_id, languages=[lang]))
                if segs:
                    return segs
            except Exception:
                continue
        tracks = list(YouTubeTranscriptApi.list_transcripts(video_id))
        # Sort: human-made first, then preferred language codes, then any other language.
        tracks.sort(key=lambda t: (bool(getattr(t, "is_generated", True)),
                                   getattr(t, "language_code", "") not in preferred,
                                   getattr(t, "language_code", "")))
        for track in tracks[:4]:
            try:
                segs = _normalize_captions(track.fetch())
                if segs:
                    return segs
            except Exception:
                continue
    except Exception as e:
        print("Transcript API unavailable:", type(e).__name__, str(e)[:140], flush=True)
    if out_dir:
        segs = _ytdlp_captions(video_id, out_dir)
        if segs:
            print(f"Captions recovered via yt-dlp: {len(segs)} lines", flush=True)
            return segs
    return []


def _transcript_api_segments(video_id):
    """Cookie-free caption fetch via youtube-transcript-api only."""
    if not video_id:
        return []
    try:
        segs = _normalize_captions(YouTubeTranscriptApi.get_transcript(video_id))
        if segs:
            return segs
    except Exception as e:
        print("[Transcript API] default failed:", type(e).__name__, str(e)[:180], flush=True)
    preferred = ["en", "en-IN", "en-GB", "en-US", "hi", "hi-IN"]
    for lang in preferred:
        try:
            segs = _normalize_captions(YouTubeTranscriptApi.get_transcript(video_id, languages=[lang]))
            if segs:
                return segs
        except Exception:
            continue
    try:
        tracks = list(YouTubeTranscriptApi.list_transcripts(video_id))
        tracks.sort(key=lambda t: (bool(getattr(t, "is_generated", True)),
                                   getattr(t, "language_code", "") not in preferred,
                                   getattr(t, "language_code", "")))
        for track in tracks[:5]:
            try:
                segs = _normalize_captions(track.fetch())
                if segs:
                    return segs
            except Exception:
                continue
    except Exception as e:
        print("[Transcript API] list_transcripts failed:", type(e).__name__, str(e)[:180], flush=True)
    return []


def _ytdlp_captions_nocookie(video_id, out_dir):
    """Clean caption fallback via yt-dlp with NO cookies and no cookie state."""
    os.makedirs(out_dir, exist_ok=True)
    url = f"https://www.youtube.com/watch?v={video_id}"
    profiles = [
        {},
        {"player_client": ["web"]},
        {"player_client": ["tv_embedded"]},
        {"player_client": ["android_vr"]},
    ]
    for profile in profiles:
        opts = {
            "quiet": True,
            "no_warnings": True,
            "ignoreerrors": True,
            "skip_download": True,
            "noplaylist": True,
            "writesubtitles": True,
            "writeautomaticsub": True,
            "subtitleslangs": ["en", "en-orig", "en-US", "hi"],
            "subtitlesformat": "vtt",
            "outtmpl": f"{out_dir}/tcap.%(ext)s",
            "socket_timeout": 15,
            "retries": 1,
            "extractor_retries": 1,
        }
        if profile:
            opts["extractor_args"] = {"youtube": dict(profile)}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.extract_info(url, download=True)
        except Exception as e:
            print("[Clean caption fallback] failed:", type(e).__name__, str(e)[:160], flush=True)
        for path in sorted(glob.glob(f"{out_dir}/tcap.*.vtt")):
            segs = _parse_subtitle_file(path)
            if segs:
                print(f"[Clean caption fallback] recovered {len(segs)} lines", flush=True)
                return segs
    return []


def fetch_youtube_transcript_clean(video_id, out_dir=None):
    """Fetch transcript without cookies: youtube-transcript-api first, clean yt-dlp fallback second."""
    segs = _transcript_api_segments(video_id)
    if segs:
        return segs
    if out_dir:
        return _ytdlp_captions_nocookie(video_id, out_dir)
    return []


def fetch_youtube_title_clean(video_id):
    """Fetch a YouTube video title without cookies (oEmbed first, watch page fallback)."""
    if not video_id:
        return ""
    try:
        oembed_url = "https://www.youtube.com/oembed?format=json&url=" + urllib.parse.quote(
            f"https://www.youtube.com/watch?v={video_id}", safe=""
        )
        req = urllib.request.Request(oembed_url, headers={"User-Agent": "Mozilla/5.0 (compatible; Board2Notes/1.0)"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        title = (data.get("title") or "").strip()
        if title:
            return title
    except Exception as e:
        print("[YouTube title] oEmbed failed:", type(e).__name__, str(e)[:140], flush=True)
    try:
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        req = urllib.request.Request(
            watch_url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Accept-Language": "en-US,en;q=0.8"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            html = resp.read(1500000).decode("utf-8", "ignore")
        m = (re.search(r'<meta[^>]+name="title"[^>]+content="([^"]+)"', html)
             or re.search(r'<title>([^<]+)</title>', html)
             or re.search(r'"title":\{"simpleText":"(.*?)"\}', html))
        if m:
            title = m.group(1)
            for a, b in (("&amp;", "&"), ("&#39;", "'"), ("&quot;", '"'), ("&lt;", "<"), ("&gt;", ">")):
                title = title.replace(a, b)
            title = re.sub(r"\s*-\s*YouTube\s*$", "", title).strip()
            if title:
                return title
    except Exception as e:
        print("[YouTube title] watch page failed:", type(e).__name__, str(e)[:140], flush=True)
    return ""


def _transcript_text(transcript, max_chars=180000):
    """Full timestamped transcript as text (memory-capped only for extremely long videos)."""
    parts = []
    total = 0
    for item in transcript or []:
        line = f"[{int(item['start']) // 60:02d}:{int(item['start']) % 60:02d}] {item['text']}"
        if total + len(line) > max_chars:
            remaining = max_chars - total
            if remaining > 80:
                parts.append(line[:remaining])
            parts.append("\n[Transcript truncated for excessive length]")
            break
        parts.append(line)
        total += len(line) + 1
    return "\n".join(parts).strip()


def _downscale_image_for_model(path, max_side=1280):
    """Load a board page image resized for Gemini vision (keeps memory low)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)
        return im.copy()


def _gemini_notes_from_content(parts):
    text = _generate_with_gemini(parts)
    if not text or not text.strip():
        raise RuntimeError("Gemini returned empty notes.")
    return text.strip()


def _render_ai_notes_pdf(title, notes_text, output_pdf):
    pdf = HandwrittenPDF("Board2Notes - AI Enhanced Notes")
    pdf.register_fonts()
    pdf.add_page()

    _block(pdf, _humanize_math(clean_note_text(title)) or "Lecture Notes", size=15, color=INK_TITLE, bold=True, h=8)
    y = pdf.get_y()
    pdf.set_draw_color(59, 130, 246)
    pdf.set_line_width(0.8)
    pdf.line(pdf.l_margin, y + 0.8, pdf.l_margin + 60, y + 0.8)
    pdf.ln(2)
    _block(pdf, "Exam-ready reconstructed notes  |  transcript-based  |  no screenshots", size=9, color=INK_SOFT, h=5)
    pdf.ln(2.5)

    raw_lines = [line.rstrip() for line in (notes_text or "").splitlines()]
    headings = [line.strip().lstrip("#").strip() for line in raw_lines if line.strip().startswith("#")]
    all_text = " ".join(raw_lines).lower()
    wants_lens = any(k in all_text for k in ("lens", "refraction", "focal length")) and any(k in all_text for k in ("μ", "mu", "r_1", "r₁", "radii of curvature"))
    section = ""
    step_no = 0
    diagram_done = False

    def _peek_lines(start_idx, count=2):
        out = []
        j = start_idx + 1
        while j < len(raw_lines) and len(out) < count:
            s = raw_lines[j].strip()
            if s:
                out.append(s)
            j += 1
        return out

    def _estimate_line_h(line):
        """Rough height needed to keep `line` together with the next item on a page."""
        s = (line or "").strip()
        if not s:
            return 0.0
        if s.startswith("#"):
            return 9.0
        if SAMJHO_LINE_RE.match(s):
            body = SAMJHO_LINE_RE.match(s).group(1).strip()
            n_body = max(1, len(_wrap_mixed(pdf, body, pdf.epw - 8.0, 10.6)))
            return 12.0 + n_body * 6.0 + 4.0
        b = _humanize_math(clean_note_text(s.lstrip("-*• ").strip()))
        if "=" in b or ("/" in b and len(b) < 90):
            _, fh = _plan_formula_lines(pdf, b, pdf.l_margin, pdf.epw - 2.0, 10.8, pdf.hand_glyphs, pdf.math_glyphs)
            return fh + 7.0
        return min(len(_wrap_mixed(pdf, b, pdf.epw - 2.0, 10.8)), 3) * 6.0 + 2.0

    for idx, raw in enumerate(raw_lines):
        stripped = raw.strip()
        if not stripped:
            pdf.ln(1.6)
            continue
        peek = _peek_lines(idx, 2)
        next_line = peek[0] if peek else ""
        keep_next_h = _estimate_line_h(next_line)
        if next_line.endswith(":") and len(peek) > 1:
            keep_next_h += _estimate_line_h(peek[1])

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = _humanize_math(clean_note_text(stripped.lstrip("#").strip()))
            if not text:
                continue
            section = text.lower()
            if "derivation" in section or "step" in section:
                step_no = 0
            keep_with = 24.0 if level <= 1 else (11.0 + keep_next_h)
            _ensure_space(pdf, keep_with)
            y0 = pdf.get_y()
            if level <= 1:
                pdf.ln(1.8)
                y0 = pdf.get_y()
                pdf.set_fill_color(37, 99, 235)
                pdf.rect(pdf.l_margin - 3.5, y0, 1.6, 7.8, "F")
                _block(pdf, text, size=13.5, color=INK_TITLE, bold=True, h=7.8)
                pdf.set_draw_color(147, 197, 253)
                pdf.set_line_width(0.5)
                pdf.line(pdf.l_margin, pdf.get_y() + 0.6, pdf.w - pdf.r_margin, pdf.get_y() + 0.6)
                pdf.ln(2)
                if not diagram_done:
                    diagram_done = True
                    if wants_lens:
                        _draw_lens_diagram(pdf, pdf.get_y())
                    else:
                        _draw_flow_diagram(pdf, headings)
            elif level == 2:
                pdf.ln(1.2)
                y0 = pdf.get_y()
                pdf.set_fill_color(219, 234, 254)
                pdf.rect(pdf.l_margin - 3.5, y0, 1.6, 6.6, "F")
                _block(pdf, text, size=12, color=INK_HEAD, bold=True, h=6.6)
                pdf.ln(0.8)
            else:
                _block(pdf, text, size=11.2, color=INK_HEAD, bold=True, h=6.2)
            continue

        plain_sec = re.sub(r"^[-*•\s]+", "", stripped).strip().lower().rstrip(":")
        if plain_sec in (
            "theory", "definitions", "definition", "formulas", "formula", "derivation",
            "derivation / steps", "derivation steps", "steps", "step-by-step derivation", "explanation",
        ):
            section = plain_sec
            if "derivation" in section or "step" in section:
                step_no = 0
            _ensure_space(pdf, 12.0 + keep_next_h)
            pdf.set_fill_color(219, 234, 254)
            pdf.rect(pdf.l_margin - 3.5, pdf.get_y(), 1.6, 6.6, "F")
            _block(pdf, _humanize_math(clean_note_text(re.sub(r"^[-*•\s]+", "", stripped).strip())),
                   size=12, color=INK_HEAD, bold=True, h=6.6)
            pdf.ln(0.8)
            continue

        low = stripped.lower()
        mj = SAMJHO_LINE_RE.match(stripped)
        if mj and low.startswith("samjho"):
            body = _humanize_math(clean_note_text(mj.group(1).strip()))
            if not body:
                continue
            body_lines = _wrap_mixed(pdf, body, pdf.epw - 6.0, 10.6)
            box_h = 9.5 + len(body_lines) * 6.0
            _ensure_space(pdf, box_h + 4)
            y = pdf.get_y() + 1.0
            pdf.set_fill_color(*SAMJHO_FILL)
            pdf.set_draw_color(*SAMJHO_BORDER)
            pdf.set_line_width(0.4)
            pdf.rect(pdf.l_margin, y, pdf.epw, box_h, style="FD")
            pdf.set_fill_color(34, 139, 84)
            pdf.rect(pdf.l_margin, y, 1.4, box_h, "F")
            _draw_expr(pdf, SAMJHO_LABEL, pdf.l_margin + 4.0, y + 5.6, 10.2, INK_GREEN,
                       pdf.hand_glyphs, pdf.math_glyphs, bold=True)
            for i, bline in enumerate(body_lines):
                _draw_expr(pdf, bline, pdf.l_margin + 4.0, y + 11.8 + i * 6.0, 10.6, INK_GREEN,
                           pdf.hand_glyphs, pdf.math_glyphs)
            pdf.set_y(y + box_h + 2.5)
            pdf.set_x(pdf.l_margin)
            continue

        body = stripped.lstrip("-*• ").strip()
        body = _humanize_math(clean_note_text(body))
        if not body:
            continue

        if body.rstrip().endswith(":") and next_line and ("=" in next_line or "/" in next_line):
            prefix = "- " if stripped.startswith(("-", "*", "•")) else ""
            cur_h = len(_wrap_mixed(pdf, prefix + body, pdf.epw - 2.0, 10.8)) * 6.0
            _ensure_space(pdf, cur_h + keep_next_h + 4)

        step_starter = bool(re.match(
            r"^(step\b|add\b|adding\b|divide\b|dividing\b|apply\b|applying\b|take\b|taking\b|"
            r"substitute\b|substituting\b|equate\b|equating\b|combine\b|equation\b)",
            body.lower(),
        ))
        is_step = step_starter or (("derivation" in section or "step" in section) and "=" in body and len(body) < 220)
        has_math = any(ch in body for ch in ("=", "/", "μ", "∞", "²"))
        boxed = (
            "=" in body
            and ("formula" in section or "lens maker" in low or "1 / f" in low or "1/f" in low)
            and len(body) <= 200
            and not is_step
        )

        if is_step:
            if step_starter:
                step_no += 1
            lead, equation, tail = _split_step_body(body)
            heights = []
            if lead:
                heights.append(len(_wrap_mixed(pdf, lead, pdf.epw - 2.0, 10.8)) * 6.0)
            if equation:
                _, fh = _plan_formula_lines(pdf, equation, pdf.l_margin, pdf.epw, 10.8, pdf.hand_glyphs, pdf.math_glyphs)
                heights.append(fh + 1.5)
            if tail:
                heights.append(len(_wrap_mixed(pdf, tail, pdf.epw - 2.0, 10.8)) * 6.0)
            need_h = sum(heights) if heights else 6.0
            _ensure_space(pdf, need_h + 8)
            if step_starter:
                _draw_step_badge(pdf, step_no, pdf.get_y())
                pdf.set_draw_color(191, 219, 254)
                pdf.set_line_width(0.3)
                pdf.line(13.5, pdf.get_y(), 13.5, pdf.get_y() + min(need_h + 2, 16))
                pdf.set_x(pdf.l_margin)
            if lead:
                _block(pdf, lead, size=10.8, color=INK_BODY, h=6.0)
            if equation:
                _draw_formula(pdf, equation, pdf.get_y(), boxed=False, size=10.8, color=INK_BODY)
                pdf.ln(0.8)
            if tail:
                _block(pdf, tail, size=10.8, color=INK_BODY, h=6.0)
            pdf.ln(1)
            continue

        if boxed:
            _draw_formula(pdf, body, pdf.get_y(), boxed=True, size=11.0, color=INK_HEAD)
            pdf.ln(1.6)
        elif has_math and ("=" in body or "/" in body):
            _draw_formula(pdf, body, pdf.get_y(), boxed=False, size=10.8, color=INK_BODY)
            pdf.ln(1.0)
        else:
            prefix = "- " if stripped.startswith(("-", "*", "•")) else ""
            _block(pdf, prefix + body, size=10.8, color=INK_BODY, h=6.0)

    pdf.output(output_pdf)
    return True


def generate_ai_notes_pdf(pages, output_pdf, job_id, video_id=None, title_hint="Lecture Notes"):
    """Build topic-organized AI notes from FULL transcript + board pages (no screenshots in PDF)."""
    if not _ensure_gemini():
        raise RuntimeError("GEMINI_API_KEY is missing. Add it in .env (local) or Render env vars.")

    jobs[job_id]["status"] = "Collecting full transcript and board pages for AI notes..."
    transcript = fetch_transcript_segments(video_id, out_dir=f"workspace/{job_id}")
    transcript_text = _transcript_text(transcript)
    if not transcript_text:
        raise RuntimeError(
            "Transcript/captions unavailable for this video, so AI notes cannot be grounded in the teacher's words. "
            "Use a video with captions/transcript available."
        )

    step = max(1, len(pages) // 60)
    selected = pages[::step][:60]
    if not selected:
        raise RuntimeError("No board pages available for AI notes.")

    # Align each board page with its time window; split the FULL transcript across
    # consecutive board-page batches so every spoken line and every board page is used once.
    windows = []
    for i, p in enumerate(selected):
        start = selected[i - 1]["end"] if i > 0 else 0.0
        end = selected[i + 1]["start"] if i + 1 < len(selected) else float(p["end"]) + 3600
        windows.append((start, end))

    batch_size = 4
    batches = []
    for b in range(0, len(selected), batch_size):
        batch_pages = selected[b:b + batch_size]
        t0 = windows[b][0]
        t1 = windows[min(b + batch_size, len(selected)) - 1][1]
        lines = [item for item in transcript if t0 <= item["start"] <= t1]
        batches.append({
            "pages": batch_pages,
            "transcript": _transcript_text(lines, max_chars=45000),
            "range": (t0, t1),
        })

    # Any transcript lines outside the board-page windows (e.g. intro/outro) are
    # attached to the first/last batch so nothing is dropped.
    if batches:
        covered_start, covered_end = batches[0]["range"][0], batches[-1]["range"][1]
        extra = [item for item in transcript if item["start"] < covered_start or item["start"] > covered_end]
        if extra:
            early = [x for x in extra if x["start"] < covered_start]
            late = [x for x in extra if x["start"] > covered_end]
            if early:
                batches[0]["transcript"] = (_transcript_text(early, max_chars=20000) + "\n" + batches[0]["transcript"]).strip()
            if late:
                batches[-1]["transcript"] = (batches[-1]["transcript"] + "\n" + _transcript_text(late, max_chars=20000)).strip()

    batch_notes = []
    total = len(batches)
    for idx, batch in enumerate(batches, 1):
        jobs[job_id]["status"] = f"AI notes: reading board pages & transcript ({idx}/{total})..."
        speech = batch["transcript"] or "(no speech in this segment; describe board content only)"
        parts = [
            "You are an expert teacher making exam-ready study notes from a recorded lecture.",
            "Use the transcript segment and the board page images provided. Do not invent facts not supported by them.",
            "Cover all board content and all important spoken points from this segment. No repetition.",
            "Ignore the teacher's body, moving hand, shadow, glare, or covered scribbles; use only visible written content.",
            "Organize by TOPIC. Include theory, definitions, formulas, and derivations/steps (when present) in clear English.",
            "After each topic add a 'Samjho:' line in simple Hinglish explaining the same topic simply.",
            "Write every formula in symbolic plain text math using =, '-', '+', '/', '*', '^', mu_1, mu_2, mu_21, R_1, R_2, v', u, v, f, infinity (e.g. v = u + at, a^2 + b^2 = c^2). Never spell out 'equals', 'minus', 'times' or 'over' inside an equation.",
            "In '## Derivation / Steps', write numbered steps where each step has a short prose line '- Step N: <explanation>.' followed immediately by a separate line containing ONLY the symbolic equation, with no prose on that line. Example:\nStep 1: Apply refraction at the first spherical surface.\n(mu_2 / v') - (mu_1 / u) = (mu_2 - mu_1) / R_1",
            "No screenshots, no page numbers, no raw transcript, no markdown bold (**), no tables, no emojis.",
            "Output format:\n# <Topic name>\n## Theory\n- ...\n## Definitions\n- ...\n## Formulas\n- ...\n## Derivation / Steps\n- ...\nSamjho: ...",
            f"\nTRANSCRIPT SEGMENT:\n{speech}\n",
            f"\nBOARD PAGES ({len(batch['pages'])} images):",
        ]
        for pth in batch["pages"]:
            parts.append(_downscale_image_for_model(pth["path"], max_side=1280))
        try:
            batch_notes.append(_gemini_notes_from_content(parts))
        except Exception as e:
            raise RuntimeError(f"Gemini failed while generating notes: {str(e)[:400]}")

    combined = "\n\n".join([n for n in batch_notes if n.strip()]).strip()
    if not combined:
        raise RuntimeError("Gemini did not produce usable notes.")

    jobs[job_id]["status"] = "AI notes: organizing topics and finalizing..."
    final_parts = [
        "You are an expert teacher. Combine the draft notes into ONE final, topic-organized lecture note document.",
        "Use the FULL transcript as the source of truth for the teacher's words and cover all important points.",
        "Rules: no repetition, no invented facts, no screenshots, no raw transcript, no markdown bold (**), no tables, no emojis.",
        "For every topic include: theory, definitions, formulas, derivations/steps (when present) in clear English.",
        "After each topic add 'Samjho:' in simple Hinglish (simple explanation).",
        "Keep formulas clear in symbolic plain text math (=, '-', '/', '*', mu_1, mu_2, mu_21, R_1, R_2, v'); never spell out equals, minus or infinity inside equations.",
        "In '## Derivation / Steps', each numbered step must have a short prose explanation line followed by a separate line containing ONLY the symbolic equation (no prose on the equation line).",
        f"\nFULL TRANSCRIPT:\n{transcript_text}\n",
        f"\nDRAFT NOTES:\n{combined[:120000]}",
    ]
    try:
        final_text = _gemini_notes_from_content(final_parts)
    except Exception as e:
        print("AI notes consolidation failed, using merged batch notes:", type(e).__name__, str(e)[:200], flush=True)
        final_text = combined

    jobs[job_id]["status"] = "Rendering AI Enhanced Notes PDF..."
    _render_ai_notes_pdf(title_hint, final_text, output_pdf)
    jobs[job_id]["status"] = "AI Enhanced Notes PDF ready."
    return True


def _canonicalize_notes(text):
    """Clean markdown noise and normalize every Samjho explanation to one canonical label."""
    content = (text or "").strip()
    content = re.sub(r"^```[a-zA-Z]*\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    raw_lines = [ln.replace("**", "").rstrip() for ln in content.splitlines()]
    out = []
    i = 0
    while i < len(raw_lines):
        s = raw_lines[i].strip()
        if not s:
            if out and out[-1] != "":
                out.append("")
            i += 1
            continue
        m_head = re.match(r"^#{1,6}\s*(samjho(?:\s+asaan\s+bhasha\s+mein)?)\s*[:\-–—]?\s*(.*)$", s, re.I)
        if m_head:
            rest = m_head.group(2).strip()
            if not rest:
                j = i + 1
                while j < len(raw_lines) and not raw_lines[j].strip():
                    j += 1
                if j < len(raw_lines):
                    rest = raw_lines[j].strip()
                    i = j
            body = re.sub(r"^[-*•]\s*", "", rest).strip()
            if body:
                out.append(f"{SAMJHO_LABEL}: {body}")
            i += 1
            continue
        if s.lower().startswith("samjho"):
            m_sam = SAMJHO_LINE_RE.match(s)
            if m_sam:
                body = re.sub(r"^[-*•]\s*", "", m_sam.group(1).strip()).strip()
                if body:
                    out.append(f"{SAMJHO_LABEL}: {body}")
                i += 1
                continue
        out.append(raw_lines[i].rstrip())
        i += 1
    return "\n".join(out).strip()


def _samjho_count(text):
    return sum(1 for ln in (text or "").splitlines()
               if re.match(r"^\s*samjho\s+asaan\s+bhasha\s+mein\s*:", ln, re.I))


def _topic_count(text):
    return sum(1 for ln in (text or "").splitlines() if re.match(r"^#\s+\S", ln.strip()))


def _split_transcript_chunks(text, max_chars=22000):
    """Split a long transcript into overlapping, sentence-aware chunks for Gemini."""
    clean = re.sub(r"\n{3,}", "\n\n", (text or "").strip())
    if len(clean) <= max_chars:
        return [clean] if clean else []
    base = []
    cur, cur_len = [], 0
    sentences = re.split(r"(?<=[.!?।])\s+|\n+", clean)
    for piece in sentences:
        s = piece.strip()
        if not s:
            continue
        if cur and cur_len + len(s) + 1 > max_chars:
            base.append("\n".join(cur))
            cur, cur_len = [], 0
        if len(s) > max_chars:
            buf = ""
            for word in s.split(" "):
                if buf and len(buf) + len(word) + 1 > max_chars:
                    base.append(buf)
                    buf = word
                else:
                    buf = (buf + " " + word).strip()
            if buf:
                cur.append(buf)
                cur_len += len(buf) + 1
        else:
            cur.append(s)
            cur_len += len(s) + 1
    if cur:
        base.append("\n".join(cur))
    if len(base) <= 1:
        return base or [clean[:max_chars]]
    overlap = 1200
    expanded = [base[0]]
    for prev, chunk in zip(base, base[1:]):
        tail = prev[-overlap:] if len(prev) > overlap else prev
        # start overlap from a word boundary
        cut = tail.find(" ")
        if cut > 0:
            tail = tail[cut + 1:]
        expanded.append((tail + "\n" + chunk).strip())
    return expanded


def _notes_system_rules():
    return [
        "You are an expert exam-preparation teacher creating accurate, exam-ready study notes from a lecture transcript.",
        "The transcript may be auto-generated captions or a student-typed transcript in English, Hindi or Hinglish. It contains speech-recognition errors, wrong technical terms, missing punctuation, and often omits formulas, equations or steps that the teacher wrote silently on the board.",
        "FIX ALL TRANSCRIPTION ERRORS: correct technical terms, names, symbols, units and spelling using subject context.",
        "RECONSTRUCT MISSING BOARD WORK: from context, infer and write complete, standard formulas, equations and derivation/calculation steps that the lecture clearly implies, even if the teacher spoke only part of them or wrote them silently on the board. Do not invent unrelated topics or unsupported facts.",
        "Organize by major concept/topic using '# <Topic name>' headings and '## Theory', '## Definitions', '## Formulas', '## Derivation / Steps' subsections where relevant.",
        "MANDATORY: after EVERY major concept/topic block and after EVERY derivation section, add a separate line starting exactly with 'Samjho Asaan Bhasha Mein:' followed by 1-3 sentences of very simple conversational Hinglish (Roman Hindi) explaining the idea to a student like a helpful friend.",
        "Write every formula in symbolic plain text math using =, '-', '+', '/', '*', '^', mu_1, mu_2, mu_21, R_1, R_2, v', u, v, f, infinity (for example v = u + a * t). Never spell out equals, minus, times or over inside an equation.",
        "In '## Derivation / Steps', every step must be a prose line '- Step N: short explanation.' followed on the next line by ONLY the symbolic equation with no prose. Example:\n- Step 1: Apply refraction at the first spherical surface.\n(mu_2 / v') - (mu_1 / u) = (mu_2 - mu_1) / R_1",
        "No screenshots, no raw transcript, no timestamps, no page numbers, no markdown bold (**), no tables, no emojis, no repetition.",
        "Required format example:\n# <Topic name>\n## Theory\n- ...\nSamjho Asaan Bhasha Mein: ...\n## Definitions\n- ...\nSamjho Asaan Bhasha Mein: ...\n## Formulas\n- <Formula name>: <formula>\nSamjho Asaan Bhasha Mein: ...\n## Derivation / Steps\n- Step 1: ...\n<equation>\n- Step 2: ...\n<equation>\nSamjho Asaan Bhasha Mein: ...",
    ]


def _transcript_notes_chunk_prompt(chunk, idx, total, title_hint):
    parts = _notes_system_rules()
    parts.append(
        f"Lecture title/context: {title_hint or 'Lecture'}. This is part {idx} of {total} of a long transcript. "
        "Write detailed, accurate notes for this part only in the required format. Cover every concept in this part "
        "and include 'Samjho Asaan Bhasha Mein:' after every major concept and derivation section."
    )
    parts.append(f"\nTRANSCRIPT PART {idx}/{total}:\n{chunk}")
    return parts


def _transcript_notes_final_prompt(transcript_text, title_hint, combined_drafts=""):
    parts = _notes_system_rules()
    parts.append(f"Lecture title/context: {title_hint or 'Lecture'}")
    if combined_drafts:
        parts.append(
            "You are given the FULL transcript and draft notes created from chunks. Merge them into ONE cohesive, "
            "deduplicated, exam-ready final note document. Cover every important concept, fix all caption errors, "
            "reconstruct missing board steps/equations, and ensure every major concept and derivation section has a "
            "'Samjho Asaan Bhasha Mein:' line in simple conversational Hinglish. Return ONLY the final notes."
        )
        parts.append("\nDRAFT NOTES TO CONSOLIDATE:\n" + combined_drafts[:90000])
    else:
        parts.append(
            "Write the final exam-ready notes directly from the transcript below. Follow every rule above: fix caption errors, "
            "reconstruct missing formulas/steps from context, and include 'Samjho Asaan Bhasha Mein:' after every major "
            "concept and derivation section. Return ONLY the final notes."
        )
    parts.append("\nFULL TRANSCRIPT:\n" + transcript_text)
    return parts


def _ensure_samjho_boxes(notes_text, transcript_text):
    """If any topic/derivation lacks the mandatory Hinglish box, ask Gemini once to repair it."""
    notes_text = _canonicalize_notes(notes_text)
    needed = max(1, _topic_count(notes_text))
    if _samjho_count(notes_text) >= needed:
        return notes_text
    try:
        prompt = [
            "You are an expert teacher editing exam-ready study notes created from a lecture transcript.",
            "Add a separate line 'Samjho Asaan Bhasha Mein: <1-3 sentences of very simple conversational Hinglish>' after EVERY major concept/topic block and after EVERY derivation section that is missing it.",
            "Keep all existing technical content, headings, formulas and derivation steps; fix any garbled math; make sure the text is self-contained with zero raw transcript.",
            "Return ONLY the complete corrected notes.",
            "\nNOTES:\n" + notes_text,
        ]
        fixed = _canonicalize_notes(_generate_with_gemini(prompt))
        if _samjho_count(fixed) > _samjho_count(notes_text):
            return fixed
    except Exception as e:
        print("[Notes] Samjho repair pass failed:", type(e).__name__, str(e)[:160], flush=True)
    return notes_text


def _generate_transcript_notes(transcript_text, title_hint, job_id):
    """Generate final AI notes from transcript text only (no board images, no cookies)."""
    transcript_text = (transcript_text or "").strip()
    if not transcript_text:
        raise RuntimeError("Transcript is empty, so notes cannot be generated.")
    transcript_text = transcript_text[:200000]
    chunks = _split_transcript_chunks(transcript_text, 22000)
    drafts = []
    if len(chunks) > 1:
        for idx, chunk in enumerate(chunks, 1):
            jobs[job_id]["status"] = f"Writing accurate AI notes from transcript (part {idx}/{len(chunks)})..."
            drafts.append(_gemini_notes_from_content(_transcript_notes_chunk_prompt(chunk, idx, len(chunks), title_hint)))
        jobs[job_id]["status"] = "Merging parts, reconstructing missing board steps and polishing final notes..."
        prompt = _transcript_notes_final_prompt(transcript_text, title_hint, "\n\n".join(drafts))
    else:
        jobs[job_id]["status"] = "Fixing captions, reconstructing missing board steps and writing exam-ready notes with Gemini..."
        prompt = _transcript_notes_final_prompt(transcript_text, title_hint)
    final_text = _gemini_notes_from_content(prompt)
    final_text = _canonicalize_notes(final_text)
    final_text = _ensure_samjho_boxes(final_text, transcript_text)
    if not final_text.strip():
        raise RuntimeError("Gemini returned empty notes.")
    return final_text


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
    return phash_dist <= 5 or (trimmed_changed < 0.08 and phash_dist < 9)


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
    drift_times = []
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
        # One page per board state: skip near-duplicate board states.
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
    next_sample = 0
    while frame_idx < total_frames:
        if not cap.grab():
            break
        if frame_idx < next_sample:
            frame_idx += 1
            continue
        ret, frame = cap.retrieve()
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
            if drift:
                drift_times.append(timestamp)
            drift_times = [t for t in drift_times if timestamp - t <= 24.0]
            seg_duration = timestamp - seg_start
            # One page per board state: broad board changes or sustained writing progress,
            # tolerant of short hand/teacher-motion gaps between writing strokes.
            if _is_page_change(metrics, anchor) or (len(drift_times) >= 3 and seg_duration >= 20) or (seg_duration > 600 and len(drift_times) >= 2):
                commit_segment(timestamp)
                seg_start = timestamp
                anchor = metrics
                drift_times = []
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
        next_sample = frame_idx + frame_step
        frame_idx += 1

    cap.release()
    commit_segment(seg_end)
    return accepted


def _safe_name(name: str, max_len: int = 80) -> str:
    name = (name or "").strip()
    name = re.sub(r"[\\/:*?\"<>|]+", " ", name)
    name = re.sub(r"\s+", " ", name).strip().strip(".")
    if not name:
        return "Lecture"
    return name[:max_len].strip()


def process_video_job(job_id: str, video_path: str, is_url: bool, make_ai_notes: bool, title_hint: str = "Lecture"):
    job_dir = f"workspace/{job_id}"
    slides_dir = f"{job_dir}/slides"
    os.makedirs(slides_dir, exist_ok=True)
    video_id = extract_video_id(video_path) if is_url else None
    lecture_title = _safe_name(title_hint)

    try:
        if is_url:
            jobs[job_id]["status"] = "Fetching lecture video from YouTube..."
            video_path, yt_title = download_youtube_video(video_path, job_dir)
            lecture_title = yt_title or lecture_title
            jobs[job_id]["title"] = lecture_title
        else:
            jobs[job_id]["title"] = lecture_title

        jobs[job_id]["status"] = "Scanning lecture board & strictly deduplicating frames..."
        pages = extract_clean_pages(video_path, slides_dir, job_id)
        if os.path.exists(video_path):
            os.remove(video_path)

        if not pages:
            jobs[job_id]["state"] = "error"
            jobs[job_id]["status"] = "No distinct board pages detected in this video."
            return

        slide_files = [p["path"] for p in pages]
        slides_pdf = f"{job_dir}/slides.pdf"
        with open(slides_pdf, "wb") as f:
            f.write(img2pdf.convert(slide_files))
        jobs[job_id]["slides_pdf"] = slides_pdf
        jobs[job_id]["slides_name"] = f"{lecture_title} - Clean Board Slides.pdf"

        if make_ai_notes:
            notes_pdf = f"{job_dir}/notes.pdf"
            try:
                ok = generate_ai_notes_pdf(pages, notes_pdf, job_id, video_id=video_id, title_hint=lecture_title)
                if ok:
                    jobs[job_id]["notes_pdf"] = notes_pdf
                    jobs[job_id]["notes_name"] = f"{lecture_title} - AI Enhanced Notes.pdf"
            except Exception as e:
                # Slides are still usable; surface AI notes error clearly (never raw transcript).
                jobs[job_id]["notes_error"] = str(e)[:500]
                jobs[job_id]["status"] = f"Slides ready. AI notes failed: {str(e)[:220]}"

        jobs[job_id]["state"] = "done"
        base = f"Complete! {len(pages)} clean board pages extracted."
        if jobs[job_id].get("notes_error") and make_ai_notes:
            jobs[job_id]["status"] = base + f" AI notes error: {jobs[job_id]['notes_error'][:180]}"
        else:
            jobs[job_id]["status"] = base

    except Exception as e:
        jobs[job_id]["state"] = "error"
        jobs[job_id]["status"] = f"Processing failed: {str(e)[:300]}"
    finally:
        # Keep only the two PDFs; delete raw video, slide images and caption files to stay within Render free disk.
        for path in [video_path] + glob.glob(f"{job_dir}/captions.*.vtt"):
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        if os.path.isdir(slides_dir):
            shutil.rmtree(slides_dir, ignore_errors=True)


def extract_video_id(url: str):
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([a-zA-Z0-9_-]{11})", url)
    return match.group(1) if match else None


def process_transcript_notes_job(job_id: str, mode: str, url: str = "", manual_text: str = "", filename: str = "", title_hint: str = ""):
    """Cookie-free Transcript-to-Notes job for both Mode A (YouTube link) and Mode B (paste/upload)."""
    job_dir = f"workspace/{job_id}"
    os.makedirs(job_dir, exist_ok=True)
    try:
        jobs[job_id]["state"] = "processing"
        if not _ensure_gemini():
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Add it in Render environment variables (or local .env) and retry."
            )

        title = _safe_name(title_hint, 90) if (title_hint or "").strip() else ""
        transcript_text = ""
        if mode == "youtube":
            vid = extract_video_id((url or "").strip())
            if not vid:
                raise RuntimeError(
                    "That doesn't look like a valid YouTube link. Paste a full youtube.com/watch?v=... or youtu.be/... link, "
                    "or use Mode B (paste/upload transcript)."
                )
            jobs[job_id]["status"] = "Fetching video title and transcript (cookie-free)..."
            yt_title = fetch_youtube_title_clean(vid)
            if yt_title:
                title = _safe_name(yt_title, 90) or title
            segs = fetch_youtube_transcript_clean(vid, out_dir=job_dir)
            if not segs:
                raise RuntimeError(
                    "Could not auto-fetch the YouTube transcript (YouTube may be blocking server requests). "
                    "Please switch to Mode B: paste the transcript text or upload a .txt / .srt file."
                )
            transcript_text = _transcript_text(segs)
            if not title:
                title = "YouTube Lecture"
        else:
            transcript_text = _manual_transcript_to_text(manual_text, filename)
            if not transcript_text.strip():
                raise RuntimeError(
                    "Transcript is empty. Paste transcript text or upload a .txt / .srt / .vtt file in Mode B."
                )
            if not title:
                stem = re.sub(r"[_]+", " ", os.path.splitext(filename or "")[0]).strip()
                title = _safe_name(stem, 90) if stem else "Transcript Notes"

        jobs[job_id]["title"] = title
        final_text = _generate_transcript_notes(transcript_text, title, job_id)
        jobs[job_id]["status"] = "Rendering handwritten-style exam notes PDF..."
        notes_pdf = f"{job_dir}/AI_Enhanced_Notes.pdf"
        _render_ai_notes_pdf(title, final_text, notes_pdf)
        jobs[job_id]["notes_pdf"] = notes_pdf
        jobs[job_id]["notes_name"] = f"{title} - AI Enhanced Notes.pdf"
        jobs[job_id]["state"] = "done"
        jobs[job_id]["status"] = "Complete! Your exam-ready AI Notes PDF is ready."
    except Exception as e:
        msg = str(e)[:700]
        jobs[job_id]["state"] = "error"
        jobs[job_id]["status"] = msg
        jobs[job_id]["error"] = msg
    finally:
        # Keep only the generated PDF in the job folder (delete temp caption files).
        if os.path.isdir(job_dir):
            for path in glob.glob(f"{job_dir}/*"):
                if os.path.basename(path) != "AI_Enhanced_Notes.pdf":
                    try:
                        if os.path.isdir(path):
                            shutil.rmtree(path, ignore_errors=True)
                        else:
                            os.remove(path)
                    except OSError:
                        pass


def process_caption_job(job_id: str, url: str, manual_text: str):
    """Backward-compatible wrapper around the unified transcript-to-notes job."""
    if (manual_text or "").strip():
        return process_transcript_notes_job(job_id, "manual", manual_text=manual_text)
    return process_transcript_notes_job(job_id, "youtube", url=url)


def _new_notes_job(title="Lecture", mode=""):
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {
        "state": "processing",
        "status": "Starting...",
        "slides_pdf": None,
        "notes_pdf": None,
        "title": title or "Lecture",
        "error": "",
        "mode": mode,
    }
    return job_id


def _video_disabled_response():
    return JSONResponse(
        status_code=410,
        content={
            "error": "Video download / slide extraction is temporarily disabled in this build. "
                     "Use the cookie-free Transcript-to-Notes generator at / (Mode A YouTube link or Mode B paste/upload transcript)."
        },
    )


@app.get("/")
def home():
    index_path = os.path.join(APP_DIR, "templates", "index.html")
    if os.path.isfile(index_path):
        return FileResponse(index_path, media_type="text/html")
    return JSONResponse({
        "message": "Board2Notes Transcript-to-Notes Engine is LIVE",
        "modes": ["Mode A: POST /api/notes/youtube", "Mode B: POST /api/notes/manual"],
    })


@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": "transcript-to-notes",
        "video_pipeline_enabled": ENABLE_VIDEO_PIPELINE,
        "gemini_configured": bool(GEMINI_KEY),
    }


@app.post("/api/notes/youtube")
def notes_from_youtube(url: str = Form(""), title: str = Form("")):
    job_id = _new_notes_job(title or "YouTube Lecture", "youtube")
    title_hint = (title or "").strip()
    threading.Thread(
        target=process_transcript_notes_job,
        args=(job_id, "youtube", url, "", "", title_hint),
        daemon=True,
    ).start()
    return {"job_id": job_id}


@app.post("/api/notes/manual")
async def notes_from_manual(
    text: str = Form(""),
    title: str = Form(""),
    file: UploadFile = File(None),
):
    raw_text = text or ""
    filename = ""
    if file and file.filename:
        filename = os.path.basename(file.filename)
        if not raw_text.strip():
            data = await file.read()
            raw_text = data.decode("utf-8", errors="ignore")
    if not raw_text.strip():
        return JSONResponse(status_code=400, content={"error": "Paste transcript text or upload a .txt / .srt / .vtt file."})
    fallback_title = title.strip() or re.sub(r"[_]+", " ", os.path.splitext(filename)[0]).strip() or "Transcript Notes"
    job_id = _new_notes_job(fallback_title, "manual")
    threading.Thread(
        target=process_transcript_notes_job,
        args=(job_id, "manual", "", raw_text, filename, (title or "").strip()),
        daemon=True,
    ).start()
    return {"job_id": job_id}


@app.post("/process-url")
def process_url(url: str = Form(...), ai_notes: bool = Form(True)):
    if not ENABLE_VIDEO_PIPELINE:
        return _video_disabled_response()
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"state": "processing", "status": "Initializing request...", "slides_pdf": None, "notes_pdf": None, "title": "Lecture"}
    threading.Thread(target=process_video_job, args=(job_id, url, True, ai_notes, "Lecture"), daemon=True).start()
    return {"job_id": job_id}


@app.post("/process-upload")
async def process_upload(file: UploadFile = File(...), ai_notes: bool = Form(True)):
    if not ENABLE_VIDEO_PIPELINE:
        return _video_disabled_response()
    job_id = str(uuid.uuid4())[:8]
    job_dir = f"workspace/{job_id}"
    os.makedirs(job_dir, exist_ok=True)
    original_name = os.path.basename(file.filename or "uploaded.mp4")
    file_path = f"{job_dir}/{original_name}"
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    title_hint = os.path.splitext(original_name)[0] or "Lecture"
    jobs[job_id] = {"state": "processing", "status": "Upload complete. Starting board scan...", "slides_pdf": None, "notes_pdf": None, "title": title_hint}
    threading.Thread(target=process_video_job, args=(job_id, file_path, False, ai_notes, title_hint), daemon=True).start()
    return {"job_id": job_id}


@app.post("/process-captions")
async def process_captions(
    background_tasks: BackgroundTasks,
    url: str = Form(""),
    text: str = Form(""),
    file: UploadFile = File(None),
):
    filename = ""
    raw_text = text or ""
    if file and file.filename:
        filename = os.path.basename(file.filename)
        if not raw_text.strip():
            raw_bytes = await file.read()
            raw_text = raw_bytes.decode("utf-8", errors="ignore")
    mode = "manual" if raw_text.strip() else "youtube"
    job_id = _new_notes_job("Lecture", mode)
    background_tasks.add_task(process_transcript_notes_job, job_id, mode, url, raw_text, filename, "")
    return {"job_id": job_id}


@app.get("/status/{job_id}")
def get_status(job_id: str):
    if job_id not in jobs:
        return {"state": "error", "status": "Invalid session ID.", "error": "Invalid session ID."}
    j = jobs[job_id]
    return {
        "state": j["state"],
        "status": j["status"],
        "has_slides": j["slides_pdf"] is not None,
        "has_notes": j["notes_pdf"] is not None,
        "title": j.get("title", "Lecture"),
        "notes_error": j.get("notes_error", ""),
        "error": j.get("error", ""),
        "mode": j.get("mode", ""),
    }


@app.get("/download/{job_id}/{doc_type}")
def download_pdf(job_id: str, doc_type: str):
    if job_id not in jobs:
        return {"error": "Not found"}
    path = jobs[job_id]["slides_pdf"] if doc_type == "slides" else jobs[job_id]["notes_pdf"]
    if path and os.path.exists(path):
        if doc_type == "slides":
            filename = jobs[job_id].get("slides_name") or "Clean_Board_Slides.pdf"
        else:
            filename = jobs[job_id].get("notes_name") or "AI_Enhanced_Notes.pdf"
        return FileResponse(path, media_type="application/pdf", filename=filename)
    return {"error": "File not ready"}
