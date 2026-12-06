import os, uuid, glob, shutil, threading
import cv2
import img2pdf
import imagehash
from PIL import Image
from fpdf import FPDF
import yt_dlp
import google.generativeai as genai
from fastapi import FastAPI, UploadFile, File, Form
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

# Render Environment Variable se YouTube cookies load karna
YT_COOKIES = os.environ.get("YOUTUBE_COOKIES", "")
COOKIE_FILE = "cookies.txt"
if YT_COOKIES.strip():
    with open(COOKIE_FILE, "w", encoding="utf-8") as f:
        f.write(YT_COOKIES.strip())

jobs = {}
os.makedirs("workspace", exist_ok=True)


def generate_ai_notes_pdf(slide_paths, output_pdf, job_id):
    if not GEMINI_KEY:
        return False
    try:
        jobs[job_id]["status"] = "Generating AI Enhanced Study Notes..."
        model = genai.GenerativeModel("gemini-2.5-flash")

        step = max(1, len(slide_paths) // 40)
        selected = slide_paths[::step][:40]

        all_notes = []
        batch_size = 8
        for i in range(0, len(selected), batch_size):
            batch = [Image.open(p) for p in selected[i:i+batch_size]]
            prompt = (
                "You are an expert tutor. Read these lecture board slides carefully "
                "(ignore the teacher standing in front). Write clean, well-structured, easy-to-understand "
                "study notes in simple English with clear Headings, Bullet Points, Formulas, and Key Rules. "
                "Do not repeat duplicate content. Keep it exam-ready."
            )
            res = model.generate_content([prompt] + batch)
            all_notes.append(res.text)
            jobs[job_id]["status"] = f"Writing AI Notes ({min(i+batch_size, len(selected))}/{len(selected)} slides)..."

        full_text = "\n\n".join(all_notes)

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, "AI Enhanced Lecture Notes", ln=True, align="C")
        pdf.ln(5)
        pdf.set_font("Helvetica", "", 11)

        clean_text = full_text.encode("latin-1", "replace").decode("latin-1")
        for line in clean_text.split("\n"):
            line = line.strip()
            if line.startswith("#"):
                pdf.ln(3)
                pdf.set_font("Helvetica", "B", 13)
                pdf.multi_cell(0, 7, line.replace("#", "").strip())
                pdf.set_font("Helvetica", "", 11)
            else:
                pdf.multi_cell(0, 6, line.replace("**", ""))

        pdf.output(output_pdf)
        return True
    except Exception as e:
        print("AI Notes Error:", e)
        return False


def process_video_job(job_id: str, video_path: str, is_url: bool, make_ai_notes: bool):
    job_dir = f"workspace/{job_id}"
    slides_dir = f"{job_dir}/slides"
    os.makedirs(slides_dir, exist_ok=True)

    try:
        if is_url:
            jobs[job_id]["status"] = "Fetching lecture video from YouTube..."
            local_video = f"{job_dir}/lecture.mp4"
            ydl_opts = {
                "format": "bestvideo[height<=480][ext=mp4]/best[height<=480][ext=mp4]/worst",
                "outtmpl": local_video,
                "noplaylist": True,
                "quiet": True,
            }
            if os.path.exists(COOKIE_FILE):
                ydl_opts["cookiefile"] = COOKIE_FILE

            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([video_path])
            video_path = local_video

        jobs[job_id]["status"] = "Scanning lecture board & filtering duplicates..."
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_mins = int((total_frames / fps) / 60)

        interval = 30 if duration_mins > 60 else 15
        frame_step = int(fps * interval)

        last_hash = None
        frame_idx = 0
        slide_count = 0

        while frame_idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            curr_hash = imagehash.phash(pil_img)

            if last_hash is None or (curr_hash - last_hash) > 12:
                slide_count += 1
                cv2.imwrite(f"{slides_dir}/slide_{slide_count:04d}.jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
                last_hash = curr_hash

            curr_min = int((frame_idx / fps) / 60)
            jobs[job_id]["status"] = f"Scanning: {curr_min}/{duration_mins} min ({slide_count} unique slides found)..."
            frame_idx += frame_step

        cap.release()
        if os.path.exists(video_path):
            os.remove(video_path)

        slide_files = sorted(glob.glob(f"{slides_dir}/*.jpg"))
        if not slide_files:
            jobs[job_id]["state"] = "error"
            jobs[job_id]["status"] = "No board slides detected in this video."
            return

        slides_pdf = f"{job_dir}/Clean_Board_Slides.pdf"
        with open(slides_pdf, "wb") as f:
            f.write(img2pdf.convert(slide_files))
        jobs[job_id]["slides_pdf"] = slides_pdf

        if make_ai_notes:
            notes_pdf = f"{job_dir}/AI_Enhanced_Notes.pdf"
            ok = generate_ai_notes_pdf(slide_files, notes_pdf, job_id)
            if ok:
                jobs[job_id]["notes_pdf"] = notes_pdf

        jobs[job_id]["state"] = "done"
        jobs[job_id]["status"] = f"Complete! {len(slide_files)} clean board slides extracted."

    except Exception as e:
        jobs[job_id]["state"] = "error"
        jobs[job_id]["status"] = f"Processing failed: {str(e)[:120]}"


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
