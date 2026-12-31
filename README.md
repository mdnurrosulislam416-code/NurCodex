# NUR AUTO SUBTITLE BOT

Features:
- Telegram Subtitle Bot
- Website Video Upload
- Local Whisper AI Transcription
- SRT Subtitle Generation
- MP4 Subtitle Rendering
- Subtitle Color Customization
- Font and Size Customization
- Subtitle Position Settings
- Multiple Subtitle Presets
- REST API
- Swagger API Documentation

## Railway Environment Variables

BOT_TOKEN=YOUR_TELEGRAM_BOT_TOKEN
API_KEY=YOUR_SECRET_API_KEY
ADMIN_ID=8669025759
WHISPER_MODEL=small
NUR_DATA_DIR=/data
PORT=8080
MAX_UPLOAD_MB=500

## Railway Volume

Mount path:

/data

## Website

/

## API Documentation

/docs

## ReDoc

/redoc

## Health

/health

## API Authentication

Header:

X-API-Key: YOUR_SECRET_API_KEY

## Supported Presets

- default
- youtube
- neon
- classic
- minimal

## API Endpoint

POST /api/v1/jobs

GET /api/v1/jobs/{job_id}

GET /api/v1/jobs/{job_id}/srt

GET /api/v1/jobs/{job_id}/mp4