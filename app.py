
import os
import re
import json
import uuid
import asyncio
import logging
import threading
import subprocess
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional

import imageio_ffmpeg
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from faster_whisper import WhisperModel

# ================= CONFIG =================

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("NUR-SUBTITLE")

PORT = int(os.getenv("PORT", "8080"))
BOT_TOKEN = os.getenv("BOT_TOKEN", "")
API_KEY = os.getenv("API_KEY", "")
ADMIN_ID = int(os.getenv("ADMIN_ID", "8669025759"))
MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "500"))

DATA = Path(os.getenv("NUR_DATA_DIR", "/data"))
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"

for folder in (DATA, UPLOADS, OUTPUTS):
    folder.mkdir(parents=True, exist_ok=True)

JOBS_FILE = DATA / "jobs.json"
LOCK = threading.RLock()

try:
    JOBS = json.loads(JOBS_FILE.read_text("utf-8"))
except Exception:
    JOBS = {}

# ================= SUBTITLE STYLES =================

DEFAULT_STYLE = {
    "font": "Arial",
    "size": 24,
    "color": "#FFFFFF",
    "outline_color": "#000000",
    "outline": 2,
    "shadow": 1,
    "background": "#000000",
    "background_opacity": 65,
    "bold": True,
    "italic": False,
    "position": "bottom",
    "margin_v": 35,
    "margin_h": 30,
    "box": True
}

PRESETS = {
    "default": {},
    "youtube": {
        "size": 26, "margin_v": 42,
        "box": False
    },
    "neon": {
        "size": 28, "color": "#00FFFF",
        "outline": 3, "shadow": 2,
        "box": False
    },
    "classic": {
        "font": "DejaVu Serif", "size": 25,
        "color": "#FFF2D5", "box": True
    },
    "minimal": {
        "size": 21, "outline": 1,
        "shadow": 0, "bold": False,
        "box": False
    }
}

POSITIONS = {
    "bottom": 2,
    "center": 5,
    "top": 8,
    "bottom_left": 1,
    "bottom_right": 3,
    "top_left": 7,
    "top_right": 9
}


def save_jobs():
    with LOCK:
        temp = JOBS_FILE.with_suffix(".tmp")
        temp.write_text(
            json.dumps(JOBS, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )
        temp.replace(JOBS_FILE)


def authenticate(key):
    if not API_KEY:
        raise HTTPException(503, "API_KEY is not configured.")
    if key != API_KEY:
        raise HTTPException(401, "Invalid API key.")


def normalize_style(preset="default", custom=None):
    preset = preset.lower()

    style = DEFAULT_STYLE.copy()
    style.update(PRESETS.get(preset, {}))

    if isinstance(custom, dict):
        for key in DEFAULT_STYLE:
            if key in custom:
                style[key] = custom[key]

    style["font"] = re.sub(
        r"[^A-Za-z0-9 _-]", "",
        str(style["font"])
    )[:40] or "Arial"

    style["size"] = max(10, min(100, int(style["size"])))
    style["outline"] = max(0, min(10, int(style["outline"])))
    style["shadow"] = max(0, min(10, int(style["shadow"])))
    style["margin_v"] = max(0, min(500, int(style["margin_v"])))
    style["margin_h"] = max(0, min(500, int(style["margin_h"])))
    style["background_opacity"] = max(
        0, min(100, int(style["background_opacity"]))
    )

    for key, fallback in (
        ("color", "#FFFFFF"),
        ("outline_color", "#000000"),
        ("background", "#000000")
    ):
        value = style[key]
        if not isinstance(value, str) or not re.fullmatch(
            r"#[0-9a-fA-F]{6}", value
        ):
            style[key] = fallback

    if style["position"] not in POSITIONS:
        style["position"] = "bottom"

    for key in ("bold", "italic", "box"):
        style[key] = bool(style[key])

    return style


def ass_color(color, alpha=0):
    rgb = color.lstrip("#")
    r, g, b = rgb[:2], rgb[2:4], rgb[4:6]
    return f"&H{alpha:02X}{b}{g}{r}&"


def make_force_style(style):
    s = normalize_style(custom=style)

    # ASS alpha: 00 is opaque, FF is transparent.
    alpha = round(
        255 * (100 - s["background_opacity"]) / 100
    )

    fields = {
        "FontName": s["font"],
        "FontSize": s["size"],
        "PrimaryColour": ass_color(s["color"]),
        "OutlineColour": ass_color(s["outline_color"]),
        "BackColour": ass_color(s["background"], alpha),
        "Bold": -1 if s["bold"] else 0,
        "Italic": -1 if s["italic"] else 0,
        "BorderStyle": 3 if s["box"] else 1,
        "Outline": s["outline"],
        "Shadow": s["shadow"],
        "Alignment": POSITIONS[s["position"]],
        "MarginV": s["margin_v"],
        "MarginL": s["margin_h"],
        "MarginR": s["margin_h"]
    }

    return ",".join(f"{k}={v}" for k, v in fields.items())


# ================= VIDEO PROCESSING =================

def format_time(seconds):
    milliseconds = max(0, int(seconds * 1000))

    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)

    return (
        f"{hours:02}:{minutes:02}:"
        f"{seconds:02},{milliseconds:03}"
    )


def run_command(command):
    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:
        raise RuntimeError(result.stderr[-3000:])

    return result


def process_video(job_id, source, style):
    try:
        with LOCK:
            JOBS[job_id]["status"] = "transcribing"
        save_jobs()

        model = WhisperModel(
            MODEL_NAME,
            device="cpu",
            compute_type="int8"
        )

        segments, info = model.transcribe(
            str(source),
            vad_filter=True,
            beam_size=5
        )

        subtitles = []

        for number, segment in enumerate(segments, 1):
            text = (segment.text or "").strip()

            if not text:
                continue

            subtitles.extend([
                str(number),
                f"{format_time(segment.start)} --> "
                f"{format_time(segment.end)}",
                text,
                ""
            ])

        if not subtitles:
            raise RuntimeError("No speech detected.")

        srt_path = OUTPUTS / f"{job_id}.srt"
        srt_path.write_text(
            "\n".join(subtitles),
            encoding="utf-8"
        )

        with LOCK:
            JOBS[job_id]["status"] = "rendering"
        save_jobs()

        mp4_path = OUTPUTS / f"{job_id}.mp4"

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        escaped = str(srt_path).replace("\\", "\\\\")
        escaped = escaped.replace(":", "\\:")
        escaped = escaped.replace("'", "\\'")

        force = make_force_style(style).replace("'", "\\'")

        video_filter = (
            f"subtitles='{escaped}':"
            f"force_style='{force}'"
        )

        run_command([
            ffmpeg,
            "-y",
            "-i", str(source),
            "-vf", video_filter,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-c:a", "aac",
            "-b:a", "128k",
            "-movflags", "+faststart",
            str(mp4_path)
        ])

        with LOCK:
            JOBS[job_id].update({
                "status": "completed",
                "srt": str(srt_path),
                "mp4": str(mp4_path),
                "language": getattr(info, "language", None),
                "updated_at": datetime.now(timezone.utc).isoformat()
            })

        save_jobs()

    except Exception as error:
        log.exception("Processing failed")

        with LOCK:
            JOBS[job_id].update({
                "status": "failed",
                "error": str(error)[-1500:]
            })

        save_jobs()

    finally:
        try:
            Path(source).unlink(missing_ok=True)
        except Exception:
            pass


def create_job(filename, content, style):
    job_id = uuid.uuid4().hex[:12]

    extension = Path(filename).suffix.lower()

    if extension not in (
        ".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"
    ):
        extension = ".mp4"

    source = UPLOADS / f"{job_id}{extension}"
    source.write_bytes(content)

    with LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "filename": Path(filename).name[:120],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "subtitle_style": style
        }

    save_jobs()

    threading.Thread(
        target=process_video,
        args=(job_id, source, style),
        daemon=True
    ).start()

    return job_id


# ================= FASTAPI =================

app = FastAPI(
    title="NUR AUTO SUBTITLE API",
    version="1.0.0",
    description="AI Subtitle Generation API"
)


@app.get("/health")
def health():
    return {
        "status": "online",
        "service": "NUR AUTO SUBTITLE"
    }


@app.get("/api/v1")
def api_info():
    return {
        "name": "NUR AUTO SUBTITLE API",
        "authentication": "X-API-Key",
        "documentation": "/docs",
        "create_job": "POST /api/v1/jobs",
        "status": "GET /api/v1/jobs/{job_id}"
    }


@app.get("/", response_class=HTMLResponse)
def website():
    return HTMLResponse(HTML)


@app.post("/api/v1/jobs")
async def create_api_job(
    file: UploadFile = File(...),
    preset: str = Form("default"),
    style_json: Optional[str] = Form(None),
    x_api_key: Optional[str] = Header(None)
):
    authenticate(x_api_key)

    content = await file.read()

    if not content:
        raise HTTPException(400, "Empty video.")

    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, "File too large.")

    try:
        custom = json.loads(style_json) if style_json else None

        if custom is not None and not isinstance(custom, dict):
            raise ValueError()

    except Exception:
        raise HTTPException(400, "Invalid style_json.")

    style = normalize_style(preset, custom)

    job_id = create_job(
        file.filename or "video.mp4",
        content,
        style
    )

    return {
        "job_id": job_id,
        "status": "queued",
        "status_url": f"/api/v1/jobs/{job_id}",
        "subtitle_style": style
    }


@app.get("/api/v1/jobs/{job_id}")
def job_status(
    job_id: str,
    x_api_key: Optional[str] = Header(None)
):
    authenticate(x_api_key)

    with LOCK:
        job = JOBS.get(job_id)

        if not job:
            raise HTTPException(404, "Job not found.")

        result = {
            k: v for k, v in job.items()
            if k not in ("srt", "mp4")
        }

    if job["status"] == "completed":
        result["srt_url"] = f"/api/v1/jobs/{job_id}/srt"
        result["mp4_url"] = f"/api/v1/jobs/{job_id}/mp4"

    return result


@app.get("/api/v1/jobs/{job_id}/srt")
def download_srt(
    job_id: str,
    x_api_key: Optional[str] = Header(None)
):
    authenticate(x_api_key)

    job = JOBS.get(job_id)

    if not job or job["status"] != "completed":
        raise HTTPException(404, "SRT not ready.")

    return FileResponse(
        job["srt"],
        filename=f"{job_id}.srt"
    )


@app.get("/api/v1/jobs/{job_id}/mp4")
def download_mp4(
    job_id: str,
    x_api_key: Optional[str] = Header(None)
):
    authenticate(x_api_key)

    job = JOBS.get(job_id)

    if not job or job["status"] != "completed":
        raise HTTPException(404, "MP4 not ready.")

    return FileResponse(
        job["mp4"],
        filename=f"{job_id}_subtitled.mp4"
    )


# ================= WEBSITE =================

HTML = r"""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>NUR AUTO SUBTITLE</title>

<style>
body {
    margin:0;
    background:#f2f4f8;
    color:#172033;
    font-family:Arial;
}
main {
    max-width:900px;
    margin:25px auto;
    padding:15px;
}
.card {
    background:white;
    padding:20px;
    border-radius:15px;
    margin-bottom:15px;
    border:1px solid #ddd;
}
.grid {
    display:grid;
    grid-template-columns:repeat(auto-fit,minmax(180px,1fr));
    gap:12px;
}
input,select,button {
    width:100%;
    box-sizing:border-box;
    padding:11px;
    margin:5px 0 12px;
    border:1px solid #ccd;
    border-radius:8px;
}
button {
    background:#172033;
    color:white;
    cursor:pointer;
}
.preview {
    background:#252525;
    min-height:150px;
    display:flex;
    justify-content:center;
    align-items:end;
    padding:25px;
    color:white;
    text-align:center;
    border-radius:10px;
}
#sample {
    font-size:24px;
    font-weight:bold;
    text-shadow:2px 2px 3px black;
}
</style>
</head>

<body>
<main>

<div class="card">
<h1>🎬 NUR AUTO SUBTITLE</h1>
<p>AI video subtitle generator</p>
</div>

<div class="card">

<label>API Key</label>
<input id="key" type="password">

<label>Video</label>
<input id="file" type="file" accept="video/*">

<div class="grid">

<div>
<label>Preset</label>
<select id="preset">
<option value="default">Default</option>
<option value="youtube">YouTube</option>
<option value="neon">Neon</option>
<option value="classic">Classic</option>
<option value="minimal">Minimal</option>
</select>
</div>

<div>
<label>Font</label>
<select id="font">
<option>Arial</option>
<option>DejaVu Sans</option>
<option>DejaVu Serif</option>
<option>Verdana</option>
</select>
</div>

<div>
<label>Font Size</label>
<input id="size" type="number" value="24" min="10" max="100">
</div>

<div>
<label>Text Color</label>
<input id="color" type="color" value="#ffffff">
</div>

<div>
<label>Outline Color</label>
<input id="outline_color" type="color" value="#000000">
</div>

<div>
<label>Outline Thickness</label>
<input id="outline" type="range" min="0" max="10" value="2">
</div>

<div>
<label>Shadow</label>
<input id="shadow" type="range" min="0" max="10" value="1">
</div>

<div>
<label>Background Color</label>
<input id="background" type="color" value="#000000">
</div>

<div>
<label>Background Opacity</label>
<input id="background_opacity" type="range" min="0" max="100" value="65">
</div>

<div>
<label>Position</label>
<select id="position">
<option value="bottom">Bottom</option>
<option value="center">Center</option>
<option value="top">Top</option>
<option value="bottom_left">Bottom Left</option>
<option value="bottom_right">Bottom Right</option>
<option value="top_left">Top Left</option>
<option value="top_right">Top Right</option>
</select>
</div>

<div>
<label>Vertical Margin</label>
<input id="margin_v" type="number" value="35">
</div>

<div>
<label>Horizontal Margin</label>
<input id="margin_h" type="number" value="30">
</div>

</div>

<label><input id="bold" type="checkbox" checked> Bold</label>
<label><input id="italic" type="checkbox"> Italic</label>
<label><input id="box" type="checkbox" checked> Background Box</label>

<h3>Live Preview</h3>
<div class="preview">
<span id="sample">Your subtitle preview</span>
</div>

<button onclick="generate()">🚀 Generate Subtitles</button>

<div id="status"></div>

</div>

<div class="card">
<h3>API Documentation</h3>
<a href="/docs">Swagger Documentation</a><br>
<a href="/redoc">ReDoc Documentation</a>
</div>

</main>

<script>
const keys = [
"font","size","color","outline_color",
"outline","shadow","background",
"background_opacity","position",
"margin_v","margin_h","bold","italic","box"
];

function getStyle() {
    let result = {};

    keys.forEach(k => {
        let e = document.getElementById(k);

        result[k] = e.type === "checkbox"
            ? e.checked
            : (e.type === "number" || e.type === "range")
                ? Number(e.value)
                : e.value;
    });

    return result;
}

function preview() {
    let s = getStyle();
    let e = document.getElementById("sample");

    e.style.fontFamily = s.font;
    e.style.fontSize = s.size + "px";
    e.style.color = s.color;
    e.style.fontWeight = s.bold ? "bold" : "normal";
    e.style.fontStyle = s.italic ? "italic" : "normal";
    e.style.textShadow =
        `2px 2px ${s.shadow}px ${s.outline_color}`;

    e.style.background = s.box ? s.background : "transparent";
}

keys.forEach(k => {
    document.getElementById(k).addEventListener("input", preview);
});

async function generate() {
    const file = document.getElementById("file").files[0];
    const key = document.getElementById("key").value;
    const status = document.getElementById("status");

    if (!file || !key) {
        status.textContent = "Enter API key and select a video.";
        return;
    }

    const data = new FormData();
    data.append("file", file);
    data.append("preset", document.getElementById("preset").value);
    data.append("style_json", JSON.stringify(getStyle()));

    status.textContent = "Uploading video...";

    try {
        const response = await fetch("/api/v1/jobs", {
            method:"POST",
            headers:{"X-API-Key":key},
            body:data
        });

        const job = await response.json();

        if (!response.ok) {
            throw Error(job.detail || "Upload failed");
        }

        status.textContent = "Job: " + job.job_id + "\nProcessing...";

        const timer = setInterval(async () => {
            try {
                const r = await fetch(job.status_url, {
                    headers:{"X-API-Key":key}
                });

                const result = await r.json();

                status.textContent =
                    "Status: " + result.status +
                    (result.error ? "\n" + result.error : "");

                if (result.status === "completed") {
                    clearInterval(timer);

                    status.innerHTML =
                        "✅ Completed!<br>" +
                        `<button onclick="download('${result.srt_url}','srt')">Download SRT</button>` +
                        `<button onclick="download('${result.mp4_url}','mp4')">Download MP4</button>`;
                }

                if (result.status === "failed") {
                    clearInterval(timer);
                }

            } catch (e) {
                clearInterval(timer);
                status.textContent = e.message;
            }
        }, 3000);

    } catch (e) {
        status.textContent = "Error: " + e.message;
    }
}

async function download(url, extension) {
    const key = document.getElementById("key").value;

    const response = await fetch(url, {
        headers:{"X-API-Key":key}
    });

    if (!response.ok) {
        alert("Download failed");
        return;
    }

    const blob = await response.blob();
    const link = document.createElement("a");

    link.href = URL.createObjectURL(blob);
    link.download = "NUR_SUBTITLE." + extension;
    link.click();

    URL.revokeObjectURL(link.href);
}

preview();
</script>

</body>
</html>
"""


# ================= TELEGRAM BOT =================

async def start_telegram():
    if not BOT_TOKEN:
        log.info("Telegram bot disabled: BOT_TOKEN missing.")
        return

    from telegram import (
        Update,
        InlineKeyboardButton,
        InlineKeyboardMarkup
    )

    from telegram.ext import (
        Application,
        CommandHandler,
        MessageHandler,
        CallbackQueryHandler,
        ContextTypes,
        filters
    )

    user_styles = {}

    async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
        keyboard = [
            [
                InlineKeyboardButton(
                    "⚡ Default",
                    callback_data="style:default"
                ),
                InlineKeyboardButton(
                    "📺 YouTube",
                    callback_data="style:youtube"
                )
            ],
            [
                InlineKeyboardButton(
                    "💎 Neon",
                    callback_data="style:neon"
                ),
                InlineKeyboardButton(
                    "⚪ Minimal",
                    callback_data="style:minimal"
                )
            ],
            [
                InlineKeyboardButton(
                    "🎨 Classic",
                    callback_data="style:classic"
                )
            ]
        ]

        await update.message.reply_text(
            "🎬 NUR AUTO SUBTITLE BOT\n\n"
            "Choose subtitle style, then send a video.",
            reply_markup=InlineKeyboardMarkup(keyboard)
        )

    async def style_callback(update, context):
        query = update.callback_query
        await query.answer()

        preset = query.data.split(":")[1]

        user_styles[query.from_user.id] = normalize_style(preset)

        await query.edit_message_text(
            f"✅ {preset.title()} style selected.\n"
            "Now send your video."
        )

    async def handle_video(update, context):
        message = update.message
        media = message.video or message.document

        if not media:
            return

        if message.document and not (
            message.document.mime_type or ""
        ).startswith("video/"):
            await message.reply_text("Please send a video.")
            return

        if (media.file_size or 0) > 20 * 1024 * 1024:
            await message.reply_text(
                "Video exceeds the current 20 MB Telegram download limit."
            )
            return

        status = await message.reply_text("⏳ Downloading video...")

        try:
            telegram_file = await context.bot.get_file(media.file_id)

            job_id = uuid.uuid4().hex[:12]

            filename = getattr(media, "file_name", None) or "video.mp4"
            extension = Path(filename).suffix or ".mp4"

            source = UPLOADS / f"{job_id}{extension}"

            await telegram_file.download_to_drive(
                custom_path=str(source)
            )

            style = user_styles.get(
                update.effective_user.id,
                DEFAULT_STYLE.copy()
            )

            with LOCK:
                JOBS[job_id] = {
                    "job_id": job_id,
                    "status": "queued",
                    "filename": filename,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "subtitle_style": style
                }

            save_jobs()

            await status.edit_text(
                "⚙️ Transcribing and rendering subtitles..."
            )

            await asyncio.to_thread(
                process_video,
                job_id,
                source,
                style
            )

            job = JOBS[job_id]

            if job["status"] != "completed":
                await status.edit_text(
                    "❌ Failed:\n" + job.get("error", "Unknown error")[:900]
                )
                return

            await message.reply_document(
                document=Path(job["srt"]),
                filename=f"{job_id}.srt",
                caption="📝 Subtitle file"
            )

            with open(job["mp4"], "rb") as video:
                await message.reply_video(
                    video=video,
                    caption="🎬 Subtitled video"
                )

            await status.edit_text("✅ Completed!")

        except Exception as error:
            log.exception("Telegram error")
            await status.edit_text(
                "❌ Error: " + str(error)[:900]
            )

    application = Application.builder().token(BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("style", start))

    application.add_handler(
        CallbackQueryHandler(
            style_callback,
            pattern=r"^style:"
        )
    )

    application.add_handler(
        MessageHandler(
            filters.VIDEO | filters.Document.ALL,
            handle_video
        )
    )

    await application.initialize()
    await application.start()
    await application.updater.start_polling(
        drop_pending_updates=True
    )

    log.info("Telegram bot started.")


@app.on_event("startup")
async def startup():
    if BOT_TOKEN:
        asyncio.create_task(start_telegram())


# ================= RUN =================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=PORT
    )
