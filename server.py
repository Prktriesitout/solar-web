"""FastAPI server that runs the HeliosGrid Google ADK agent and serves the static site."""

import os
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
APP_NAME = "heliosgrid_web"
USER_ID = "web_visitor"

adk_import_error: Optional[str] = None
runner = None
session_service = None
genai_types = None

try:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types as genai_types
    from helios_agent import root_agent

    session_service = InMemorySessionService()
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,
        session_service=session_service,
    )
except Exception as exc:  # pragma: no cover - surfaced cleanly via /api/health & /api/chat
    adk_import_error = str(exc)

app = FastAPI(title="HeliosGrid Solar + Google ADK")


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


@app.get("/api/health")
def health_check() -> dict:
    has_api_key = bool(os.getenv("GOOGLE_API_KEY"))
    return {
        "status": "ok",
        "adk_ready": runner is not None and adk_import_error is None,
        "has_google_api_key": has_api_key,
        "error": adk_import_error,
    }


ALLOWED_BILL_MIME_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}
EXTENSION_TO_MIME = {
    ".pdf": "application/pdf",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}
MAX_BILL_BYTES = 10 * 1024 * 1024  # 10 MB


async def _run_adk_turn(session_id: str, parts: list) -> JSONResponse:
    if runner is None or session_service is None or genai_types is None:
        return JSONResponse(
            status_code=503,
            content={
                "session_id": session_id,
                "error": (
                    "Google ADK is not installed in this Python environment yet. "
                    "Install dependencies with `pip install -r requirements.txt` (requires Python 3.10+ for google-adk)."
                ),
                "details": adk_import_error,
            },
        )

    if not os.getenv("GOOGLE_API_KEY"):
        return JSONResponse(
            status_code=503,
            content={
                "session_id": session_id,
                "error": (
                    "Missing GOOGLE_API_KEY. Copy .env.example to .env and add your Gemini API key."
                ),
            },
        )

    existing = await session_service.get_session(
        app_name=APP_NAME,
        user_id=USER_ID,
        session_id=session_id,
    )
    if existing is None:
        await session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=session_id,
        )

    content = genai_types.Content(role="user", parts=parts)

    reply_parts = []
    try:
        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=session_id,
            new_message=content,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                for part in event.content.parts:
                    if getattr(part, "text", None):
                        reply_parts.append(part.text)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "session_id": session_id,
                "error": f"Agent error: {exc}",
            },
        )

    reply_text = "\n".join(reply_parts).strip() or "I couldn't generate a response. Please try again."
    return JSONResponse(
        content={
            "session_id": session_id,
            "reply": reply_text,
        }
    )


@app.post("/api/chat")
async def chat_endpoint(payload: ChatRequest) -> JSONResponse:
    user_message = payload.message.strip()
    if not user_message:
        return JSONResponse(
            status_code=400,
            content={"error": "Please enter a message."},
        )

    session_id = payload.session_id or str(uuid.uuid4())
    if genai_types is None:
        return await _run_adk_turn(session_id, [])

    return await _run_adk_turn(
        session_id,
        [genai_types.Part.from_text(text=user_message)],
    )


@app.post("/api/analyze-bill")
async def analyze_bill_endpoint(
    file: UploadFile = File(...),
    message: str = Form(""),
    session_id: Optional[str] = Form(None),
) -> JSONResponse:
    active_session_id = session_id or str(uuid.uuid4())
    filename = file.filename or "electricity_bill"
    suffix = Path(filename).suffix.lower()
    mime_type = (file.content_type or "").lower()
    if mime_type not in ALLOWED_BILL_MIME_TYPES:
        mime_type = EXTENSION_TO_MIME.get(suffix, "")

    if mime_type not in ALLOWED_BILL_MIME_TYPES:
        return JSONResponse(
            status_code=400,
            content={
                "session_id": active_session_id,
                "error": "Unsupported file type. Please upload a PDF, JPG, PNG, or WEBP electricity bill.",
            },
        )

    file_bytes = await file.read()
    if not file_bytes:
        return JSONResponse(
            status_code=400,
            content={
                "session_id": active_session_id,
                "error": "The uploaded file is empty.",
            },
        )

    if len(file_bytes) > MAX_BILL_BYTES:
        return JSONResponse(
            status_code=400,
            content={
                "session_id": active_session_id,
                "error": "File is too large. Maximum supported bill size is 10 MB.",
            },
        )

    if genai_types is None:
        return await _run_adk_turn(active_session_id, [])

    user_note = message.strip()
    prompt_text = (
        "Analyze this uploaded electricity bill and recommend the right rooftop solar system size (kW) "
        "and estimated roof area (sq. ft.) using the 8-step Indian solar sizing method. "
        + (f"Additional note from homeowner: {user_note}" if user_note else "")
    )
    parts = [
        genai_types.Part.from_text(text=prompt_text),
        genai_types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
    ]
    return await _run_adk_turn(active_session_id, parts)


app.mount("/", StaticFiles(directory=str(BASE_DIR), html=True), name="static")
