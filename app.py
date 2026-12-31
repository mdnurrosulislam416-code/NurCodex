import os
import uuid
import uvicorn
import json
import time
import shutil
import threading
import subprocess
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Header, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# NUR AUTO SUBTITLE API — single-file FastAPI server
# Configure NUR_API_KEY in Railway Variables before exposing this server publicly.
# Optional: WHISPER_MODEL=tiny|base|small|medium|large-v3 (default: base)
# Optional: NUR_DATA_DIR=/data (recommended Railway Volume mount path)

APP_NAME = "NUR AUTO SUBTITLE API"
API_KEY = os.getenv("NUR_API_KEY", "").strip()
MODEL_NAME = os.getenv("WHISPER_MODEL", "base").strip()
DATA_DIR = Path(os.getenv("NUR_DATA_DIR", "./nur_data"))
UPLOAD_DIR = DATA_DIR / "uploads"
OUTPUT_DIR = DATA_DIR / "outputs"
JOBS_FILE = DATA_DIR / "jobs.json"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))

for folder in (UPLOAD_DIR, OUTPUT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title=APP_NAME,
    description="Upload a video, generate subtitles automatically, and download SRT or subtitled MP4.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs = {}
jobs_lock = threading.Lock()
model = None
model_lock = threading.Lock()


def save_jobs():
    with jobs_lock:
        JOBS_FILE.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")


def load_jobs():
    global jobs
    try:
        jobs = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    except Exception:
        jobs = {}


load_jobs()


def auth(x_api_key: Optional[str]):
    if not API_KEY:
        raise HTTPException(503, "Server is not configured. Set NUR_API_KEY in Railway Variables.")
    if not x_api_key or x_api_key != API_KEY:
        raise HTTPException(401, "Invalid or missing API key. Send it in the X-API-Key header.")


def get_model():
    global model
    with model_lock:
        if model is None:
            from faster_whisper import WhisperModel
            # CPU/int8 is the most compatible default for Railway CPU deployments.
            model = WhisperModel(MODEL_NAME, device="cpu", compute_type="int8")
        return model


def ffmpeg_bin():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def run_ffmpeg(args):
    cmd = [ffmpeg_bin(), "-y"] + args
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "FFmpeg failed")[-2500:])


def srt_time(seconds):
    ms = max(0, int(round(float(seconds) * 1000)))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{ms:03}"


def process_job(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return
        job["status"] = "processing"
        job["progress"] = 5
        job["message"] = "Loading speech recognition model"
    save_jobs()

    source = Path(job["input_path"])
    srt_path = OUTPUT_DIR / f"{job_id}.srt"
    mp4_path = OUTPUT_DIR / f"{job_id}_subtitled.mp4"
    try:
        whisper = get_model()
        with jobs_lock:
            jobs[job_id]["progress"] = 15
            jobs[job_id]["message"] = "Transcribing audio"
        save_jobs()

        segments, info = whisper.transcribe(
            str(source),
            task="transcribe",
            vad_filter=True,
            beam_size=5,
        )
        entries = []
        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                entries.append((seg.start, seg.end, text))
        if not entries:
            raise RuntimeError("No speech was detected in this video.")

        with srt_path.open("w", encoding="utf-8") as f:
            for i, (start, end, text) in enumerate(entries, 1):
                clean = text.replace("-->", "→").replace("\n", " ")
                f.write(f"{i}\n{srt_time(start)} --> {srt_time(end)}\n{clean}\n\n")

        with jobs_lock:
            jobs[job_id]["language"] = getattr(info, "language", None)
            jobs[job_id]["progress"] = 75
            jobs[job_id]["message"] = "Rendering subtitled MP4"
        save_jobs()

        # Burn subtitles into video. Use subtitles filter with escaped path.
        sub = str(srt_path.resolve()).replace("\\", "\\\\").replace(":", "\\:").replace("'", "\\'")
        run_ffmpeg([
            "-i", str(source),
            "-vf", f"subtitles='{sub}'",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(mp4_path),
        ])

        with jobs_lock:
            jobs[job_id]["status"] = "completed"
            jobs[job_id]["progress"] = 100
            jobs[job_id]["message"] = "Subtitles ready"
            jobs[job_id]["srt_path"] = str(srt_path)
            jobs[job_id]["mp4_path"] = str(mp4_path)
            jobs[job_id]["completed_at"] = int(time.time())
        save_jobs()
    except Exception as exc:
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["status"] = "failed"
                jobs[job_id]["message"] = str(exc)[:2000]
                jobs[job_id]["progress"] = 0
        save_jobs()


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NUR AUTO SUBTITLE API</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6fb;color:#182033;font-family:Arial,sans-serif}
main{max-width:760px;margin:35px auto;padding:20px}.card{background:white;border:1px solid #e4e8f0;border-radius:18px;padding:24px;box-shadow:0 8px 30px #1725540d}
h1{margin:0 0 8px;font-size:27px}.muted{color:#64748b}.field{width:100%;padding:13px;border:1px solid #cbd5e1;border-radius:10px;margin:8px 0 15px}
button{background:#172554;color:white;border:0;padding:13px 18px;border-radius:10px;font-weight:bold;cursor:pointer}
a{color:#1d4ed8}.bar{height:9px;background:#e2e8f0;border-radius:9px;overflow:hidden;margin:12px 0}.bar span{display:block;height:100%;width:0;background:#2563eb}
.result{padding:14px;background:#f8fafc;border-radius:12px;margin-top:15px;overflow-wrap:anywhere}.links a{display:inline-block;margin:8px 14px 0 0}
</style></head><body><main><section class="card">
<h1>🎬 NUR AUTO SUBTITLE API</h1><p class="muted">Upload a video and automatically generate SRT subtitles and a subtitled MP4.</p>
<label>API Key</label><input id="key" class="field" type="password" placeholder="Your NUR_API_KEY">
<label>Video file</label><input id="video" class="field" type="file" accept="video/*">
<button onclick="upload()">Upload & Generate Subtitles</button>
<div class="result" id="result">Waiting for a video…</div>
<p class="muted">API documentation: <a href="/docs">Swagger UI</a> · <a href="/redoc">ReDoc</a> · Health: <a href="/health">/health</a></p>
</section></main>
<script>
let timer=null;
async function upload(){
 const f=document.getElementById('video').files[0],k=document.getElementById('key').value;
 const out=document.getElementById('result');
 if(!f||!k){out.textContent='Select a video and enter your API key.';return}
 out.textContent='Uploading video…';
 const fd=new FormData();fd.append('file',f);
 try{
  const r=await fetch('/api/v1/jobs',{method:'POST',headers:{'X-API-Key':k},body:fd});
  const d=await r.json();if(!r.ok)throw new Error(d.detail||'Upload failed');
  out.innerHTML='Job created: <b>'+d.job_id+'</b><div class="bar"><span id="progress"></span></div><div id="msg">Queued</div>';
  if(timer)clearInterval(timer);
  timer=setInterval(()=>poll(d.job_id,k),4000);poll(d.job_id,k);
 }catch(e){out.textContent='Error: '+e.message}
}
async function poll(id,k){
 const out=document.getElementById('result');
 try{
  const r=await fetch('/api/v1/jobs/'+id,{headers:{'X-API-Key':k}}),d=await r.json();
  if(!r.ok)throw new Error(d.detail||'Status error');
  const p=document.getElementById('progress');if(p)p.style.width=(d.progress||0)+'%';
  const m=document.getElementById('msg');if(m)m.textContent=d.status+' — '+(d.message||'')+' ('+(d.progress||0)+'%)';
  if(d.status==='completed'){
   clearInterval(timer);
   out.innerHTML='Completed!<div class="links"><a href="'+d.download_srt+'">Download SRT</a><a href="'+d.download_mp4+'">Download subtitled MP4</a></div>';
  }else if(d.status==='failed'){clearInterval(timer);out.textContent='Failed: '+d.message}
 }catch(e){clearInterval(timer);out.textContent='Error: '+e.message}
}
</script></body></html>""")


@app.get("/health")
def health():
    return {"ok": True, "service": APP_NAME, "version": "1.0.0"}


@app.post("/api/v1/jobs")
async def create_job(background_tasks: BackgroundTasks, file: UploadFile = File(...), x_api_key: Optional[str] = Header(None)):
    auth(x_api_key)
    filename = Path(file.filename or "video.mp4").name
    suffix = Path(filename).suffix.lower()
    allowed = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
    if suffix not in allowed:
        raise HTTPException(415, "Unsupported video format. Use MP4, MOV, MKV, WEBM, AVI or M4V.")
    job_id = str(uuid.uuid4())
    input_path = UPLOAD_DIR / f"{job_id}{suffix}"
    size = 0
    try:
        with input_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_UPLOAD_MB * 1024 * 1024:
                    raise HTTPException(413, f"Video exceeds {MAX_UPLOAD_MB} MB limit.")
                out.write(chunk)
    except Exception:
        input_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    item = {
        "job_id": job_id, "status": "queued", "progress": 0,
        "message": "Video uploaded; waiting for processing",
        "filename": filename, "input_path": str(input_path),
        "created_at": int(time.time()), "size_bytes": size,
    }
    with jobs_lock:
        jobs[job_id] = item
    save_jobs()
    background_tasks.add_task(process_job, job_id)
    return {"job_id": job_id, "status": "queued", "status_url": f"/api/v1/jobs/{job_id}"}


@app.get("/api/v1/jobs/{job_id}")
def job_status(job_id: str, x_api_key: Optional[str] = Header(None)):
    auth(x_api_key)
    with jobs_lock:
        item = jobs.get(job_id)
        if not item:
            raise HTTPException(404, "Job not found.")
        result = {k: v for k, v in item.items() if k not in ("input_path", "srt_path", "mp4_path")}
    if result["status"] == "completed":
        result["download_srt"] = f"/api/v1/jobs/{job_id}/srt"
        result["download_mp4"] = f"/api/v1/jobs/{job_id}/mp4"
    return result


@app.get("/api/v1/jobs/{job_id}/srt")
def download_srt(job_id: str, x_api_key: Optional[str] = Header(None)):
    auth(x_api_key)
    with jobs_lock:
        item = jobs.get(job_id)
        path = item.get("srt_path") if item else None
    if not path or not Path(path).is_file():
        raise HTTPException(404, "SRT is not ready.")
    return FileResponse(path, media_type="application/x-subrip", filename=f"{job_id}.srt")


@app.get("/api/v1/jobs/{job_id}/mp4")
def download_mp4(job_id: str, x_api_key: Optional[str] = Header(None)):
    auth(x_api_key)
    with jobs_lock:
        item = jobs.get(job_id)
        path = item.get("mp4_path") if item else None
    if not path or not Path(path).is_file():
        raise HTTPException(404, "Subtitled MP4 is not ready.")
    return FileResponse(path, media_type="video/mp4", filename=f"{job_id}_subtitled.mp4")


@app.get("/api/v1")
def api_info():
    return {
        "name": APP_NAME,
        "version": "1.0.0",
        "docs": "/docs",
        "web_app": "/",
        "endpoints": {
            "POST /api/v1/jobs": "Upload video and create subtitle job (multipart field: file)",
            "GET /api/v1/jobs/{job_id}": "Check processing status",
            "GET /api/v1/jobs/{job_id}/srt": "Download SRT",
            "GET /api/v1/jobs/{job_id}/mp4": "Download subtitled MP4",
        },
        "authentication": "X-API-Key header",
    }

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8080"))
    )