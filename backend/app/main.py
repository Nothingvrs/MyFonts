"""MyFonts Backend API — CNN-based font identification."""

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
import logging
import time

from .services.font_analyzer import FontAnalyzer
from .models.font_models import FontAnalysisResult, FontInfo

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="MyFonts API",
    description="API для определения кириллических шрифтов по изображениям",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

font_analyzer = FontAnalyzer()


@app.on_event("startup")
async def startup_event():
    logger.info("Starting MyFonts API (CNN mode)...")
    font_analyzer.initialize()


@app.get("/")
async def root():
    return {
        "message": "MyFonts API — CNN font identification",
        "version": "2.0.0",
        "docs": "/docs",
    }


@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy" if font_analyzer.is_ready else "degraded",
        "message": "CNN model loaded" if font_analyzer.is_ready else "CNN model not loaded",
        "model_available": font_analyzer.is_ready,
    }


@app.post("/api/analyze-font", response_model=FontAnalysisResult)
async def analyze_font(
    file: UploadFile = File(...),
    sensitivity: Optional[str] = Form(None),
):
    """Analyze font from uploaded image using CNN classifier."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    if not font_analyzer.is_ready:
        return FontAnalysisResult(
            success=False,
            message="Font identification model is not loaded. Please try again later.",
            matches=[],
            error="MODEL_NOT_LOADED",
        )

    try:
        contents = await file.read()
        logger.info(f"Received: {file.filename} ({len(contents)} bytes)")

        start = time.time()
        matches, message, _ = await font_analyzer.analyze_image_visual(
            contents, max_results=5
        )
        elapsed = time.time() - start

        logger.info(f"Analysis done in {elapsed:.2f}s, {len(matches)} matches")

        return FontAnalysisResult(
            success=True,
            message=message,
            matches=matches,
            processing_time=round(elapsed, 2),
        )

    except ValueError as e:
        return FontAnalysisResult(
            success=False,
            message=str(e),
            matches=[],
            error="INVALID_INPUT",
        )
    except Exception as e:
        logger.error(f"Analysis error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Analysis error: {e}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True, log_level="info")
