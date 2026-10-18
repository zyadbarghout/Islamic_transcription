import os
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.background import BackgroundTask

from .asr import cohere_arabic, huggingface_whisper, speechmatics
from .exports import build_lecture_export, safe_filename
from .performance import performance, server_timing_header
from .schemas import Lecture, LectureCreate, LectureUpdate, ReferenceApply, ReferenceCreate, RetranslateRequest, Segment, SegmentCreate, SegmentUpdate, Status, TranslationUpdate
from .services import asr_router, gemma_audio, hub, normalize_arabic, references, segment_best_text, store, translator, whisper
from .live_service import live_runtime
from .media_sources import media_sources
from .v2 import router as live_v2_router

LEGACY_API_ENABLED = os.getenv("ENABLE_LEGACY_API", "false").strip().lower() in {
    "1",
    "true",
    "yes",
}

@asynccontextmanager
async def lifespan(_app: FastAPI):
    await live_runtime.reconcile_pipeline_state()
    yield
    await live_runtime.shutdown()
    await media_sources.aclose()


app = FastAPI(
    title="Islamic Live Translation Platform",
    version="1.0.0",
    description="Real-time lecture transcription, translation, review, and broadcast.",
    lifespan=lifespan,
)
ROOT = Path(__file__).resolve().parents[2]
AUDIO_ROOT = Path(os.getenv("AUDIO_STORAGE_DIR", ROOT / "data" / "audio")).resolve()
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_UPLOAD_BYTES", str(500 * 1024 * 1024)))
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type", "X-CSRF-Token"],
    expose_headers=["Server-Timing", "X-ASR-Provider"],
)
app.include_router(live_v2_router)


def get_lecture(lecture_id: UUID) -> Lecture:
    try:
        return store.lecture(lecture_id)
    except KeyError as exc:
        raise HTTPException(404, "Lecture not found") from exc


def has_trusted_reference_translations(match, languages: list[str]) -> bool:
    if match.kind == "quran":
        trusted_source = match.source_name == "Tanzil" and all(
            match.translation_sources.get(language, "").startswith("QuranEnc.com")
            for language in languages
        )
    else:
        trusted_source = (
            match.kind == "hadith"
            and match.source_name == "LK Hadith Corpus (Bukhari gold)"
        )
    return (
        trusted_source
        and match.status == "verified"
        and all(match.translations.get(language) for language in languages)
    )


async def translate_with_selected_references(
    lecture: Lecture,
    text: str,
    selected_references: list,
):
    def translate(provider: str, privacy_mode: bool):
        if selected_references:
            return translator.translate_with_references(
                text,
                lecture.languages,
                selected_references,
                lecture.source_language,
                provider,
                privacy_mode,
            )
        return translator.translate(
            text,
            lecture.languages,
            lecture.source_language,
            provider,
            privacy_mode,
        )

    try:
        return await run_in_threadpool(
            translate, lecture.translation_provider, lecture.privacy_mode
        )
    except RuntimeError:
        return await run_in_threadpool(translate, "local", True)


def build_correction_context(source_language: str, previous: list[str]) -> str:
    lines = [
        "Context: Islamic lecture, khutbah, mosque talk, or live lesson.",
        f"Source language: {source_language}.",
    ]
    if previous:
        lines.append("Previous transcript segments:")
        lines.extend(f"{index}. {text}" for index, text in enumerate(previous[-2:], start=1))
    return "\n".join(lines)


def correction_context(lecture: Lecture) -> str:
    previous = [segment_best_text(segment) for segment in store.segments[lecture.id][-2:]]
    return build_correction_context(lecture.source_language, previous)


def whisper_context(lecture: Lecture) -> str | None:
    previous = [segment_best_text(segment) for segment in store.segments[lecture.id][-2:]]
    return "\n".join(previous) if previous else None


def transcription_provider_candidates(lecture: Lecture) -> list[str]:
    provider = lecture.transcription_provider
    if provider != "auto":
        return [provider]
    configured_order = [
        item.strip()
        for item in os.getenv(
            "ASR_AUTO_PROVIDER_ORDER",
            "speechmatics,huggingface,cohere,whisper",
        ).split(",")
        if item.strip()
    ]
    availability = {
        "speechmatics": speechmatics.status()["available"] and not lecture.privacy_mode,
        "huggingface": huggingface_whisper.status()["available"] and not lecture.privacy_mode,
        "cohere": cohere_arabic.status()["configured"],
        "whisper": whisper.status()["available"],
    }
    candidates = [candidate for candidate in configured_order if availability.get(candidate)]
    if availability["whisper"] and "whisper" not in candidates:
        candidates.append("whisper")
    return candidates or ["whisper"]


def resolve_transcription_provider(lecture: Lecture) -> str:
    return transcription_provider_candidates(lecture)[0]


def warmup_provider(provider: str, model: str | None = None) -> dict:
    if provider == "auto":
        raise RuntimeError("Auto warmup requires a lecture so its privacy settings can be applied")
    if provider == "whisper":
        whisper.load_model(model)
        return {"provider": provider, "model": model or whisper.model_name, "loaded": True}
    if provider == "gemma":
        if not gemma_audio.status()["available"]:
            raise RuntimeError("No local Gemma model is installed or Ollama is not running")
        whisper.load_model(model)
        return {"provider": provider, "model": model or whisper.model_name, "loaded": True}
    if provider == "huggingface":
        return huggingface_whisper.warmup(model)
    if provider == "cohere":
        return cohere_arabic.warmup()
    if provider == "speechmatics":
        return speechmatics.warmup()
    raise RuntimeError(f"Unknown transcription provider '{provider}'")


@app.get("/health")
def health() -> dict:
    if not LEGACY_API_ENABLED:
        return {
            "status": "ok",
            "service": "iltp-edge-v2",
            "legacy_api_enabled": False,
        }
    return {
        "status": "ok",
        "service": "iltp-api",
        "whisper": whisper.status(),
        "huggingface_whisper": huggingface_whisper.status(),
        "cohere_arabic": cohere_arabic.status(),
        "speechmatics": speechmatics.status(),
        "translation": translator.status(),
        "references": references.status(),
        "gemma_audio": gemma_audio.status(),
        "asr_router": "configured",
    }


@app.get("/api/performance")
def performance_report() -> dict:
    return performance.snapshot()


@app.post("/api/references/import")
def import_reference_sources() -> dict:
    return references.import_local_sources()

@app.post("/api/whisper/warmup", status_code=204)
async def warmup_whisper(model: str = Form(default="large-v3")) -> None:
    try:
        await run_in_threadpool(whisper.load_model, model)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/api/asr/warmup")
async def warmup_asr(
    provider: str = Form(...),
    model: str | None = Form(default=None),
    lecture_id: UUID | None = Form(default=None),
) -> dict:
    if provider == "auto":
        if lecture_id is None:
            raise HTTPException(400, "lecture_id is required to warm up Auto transcription")
        provider = resolve_transcription_provider(get_lecture(lecture_id))
    started = perf_counter()
    try:
        result = await run_in_threadpool(warmup_provider, provider, model)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    duration = (perf_counter() - started) * 1000
    performance.record("warmup", provider, {"total": duration})
    return {**result, "duration_ms": round(duration, 2)}


@app.get("/api/lectures", response_model=list[Lecture])
def list_lectures() -> list[Lecture]:
    return list(store.lectures.values())


@app.post("/api/lectures", response_model=Lecture, status_code=201)
async def create_lecture(body: LectureCreate) -> Lecture:
    if body.privacy_mode and body.transcription_provider in {"huggingface", "speechmatics"}:
        raise HTTPException(400, "Hosted transcription cannot be used while privacy mode is enabled")
    if body.transcription_provider == "huggingface" and not huggingface_whisper.status()["available"]:
        raise HTTPException(400, "Hugging Face Whisper requires HF_TOKEN with Inference Providers permission")
    if body.transcription_provider == "huggingface" and not huggingface_whisper.supports_model(body.whisper_model):
        raise HTTPException(400, "Hosted Whisper supports large-v3, large-v3-turbo, or an explicit Hugging Face model ID")
    if body.transcription_provider == "cohere" and not cohere_arabic.status()["configured"]:
        raise HTTPException(400, "Cohere Arabic ASR requires HF_TOKEN, torch, and transformers>=5.4.0")
    if body.transcription_provider == "speechmatics" and not speechmatics.status()["available"]:
        raise HTTPException(400, "Speechmatics requires SPEECHMATICS_API_KEY")
    if body.privacy_mode and body.translation_provider == "smartcat":
        raise HTTPException(400, "Smartcat cannot be used while privacy mode is enabled")
    if body.translation_provider == "google" and not translator.status()["google"]:
        raise HTTPException(400, "Google Translate API key is not configured")
    if body.translation_provider == "deepl" and not translator.status()["deepl"]:
        raise HTTPException(400, "DeepL API Free key is not configured")
    if body.translation_provider == "microsoft" and not translator.status()["microsoft"]:
        raise HTTPException(400, "Microsoft Translator credentials are not configured")
    if body.translation_provider == "libretranslate" and not translator.status()["libretranslate"]:
        raise HTTPException(400, "LibreTranslate is not reachable or its Arabic model is not loaded")
    if body.translation_provider == "smartcat" and not translator.status()["smartcat"]:
        raise HTTPException(400, "Smartcat account, API key, and translation profile are not configured")
    if body.translation_provider == "gemma" and not translator.status()["gemma"]:
        raise HTTPException(400, "No local Gemma model is installed or Ollama is not running")
    if body.translation_provider == "hunyuan" and not translator.status()["hunyuan"]:
        raise HTTPException(400, "The local Hunyuan translation server is not running")
    if body.transcription_provider == "gemma" and not gemma_audio.status()["available"]:
        raise HTTPException(400, "No local Gemma model is installed or Ollama is not running")
    if body.transcript_correction_provider == "gemma" and not translator.status()["gemma"]:
        raise HTTPException(400, "No local Gemma model is installed or Ollama is not running")
    lecture = Lecture(**body.model_dump())
    store.lectures[lecture.id] = lecture
    await hub.publish(lecture.id, {"type": "lecture_created", "payload": lecture.model_dump(mode="json")})
    return lecture


@app.get("/api/lectures/{lecture_id}", response_model=Lecture)
def read_lecture(lecture_id: UUID) -> Lecture:
    return get_lecture(lecture_id)


@app.patch("/api/lectures/{lecture_id}", response_model=Lecture)
async def update_lecture(lecture_id: UUID, body: LectureUpdate) -> Lecture:
    lecture = get_lecture(lecture_id)
    effective_privacy = body.privacy_mode if body.privacy_mode is not None else lecture.privacy_mode
    effective_provider = body.translation_provider or lecture.translation_provider
    effective_transcription = body.transcription_provider or lecture.transcription_provider
    effective_whisper_model = body.whisper_model or lecture.whisper_model
    if effective_privacy and effective_transcription in {"huggingface", "speechmatics"}:
        raise HTTPException(400, "Hosted transcription cannot be used while privacy mode is enabled")
    if body.transcription_provider == "huggingface" and not huggingface_whisper.status()["available"]:
        raise HTTPException(400, "Hugging Face Whisper requires HF_TOKEN with Inference Providers permission")
    if effective_transcription == "huggingface" and not huggingface_whisper.supports_model(effective_whisper_model):
        raise HTTPException(400, "Hosted Whisper supports large-v3, large-v3-turbo, or an explicit Hugging Face model ID")
    if body.transcription_provider == "cohere" and not cohere_arabic.status()["configured"]:
        raise HTTPException(400, "Cohere Arabic ASR requires HF_TOKEN, torch, and transformers>=5.4.0")
    if body.transcription_provider == "speechmatics" and not speechmatics.status()["available"]:
        raise HTTPException(400, "Speechmatics requires SPEECHMATICS_API_KEY")
    if effective_privacy and effective_provider == "smartcat":
        raise HTTPException(400, "Smartcat cannot be used while privacy mode is enabled")
    if body.translation_provider == "google" and not translator.status()["google"]:
        raise HTTPException(400, "Google Translate API key is not configured")
    if body.translation_provider == "deepl" and not translator.status()["deepl"]:
        raise HTTPException(400, "DeepL API Free key is not configured")
    if body.translation_provider == "microsoft" and not translator.status()["microsoft"]:
        raise HTTPException(400, "Microsoft Translator credentials are not configured")
    if body.translation_provider == "libretranslate" and not translator.status()["libretranslate"]:
        raise HTTPException(400, "LibreTranslate is not reachable or its Arabic model is not loaded")
    if body.translation_provider == "smartcat" and not translator.status()["smartcat"]:
        raise HTTPException(400, "Smartcat account, API key, and translation profile are not configured")
    if body.translation_provider == "gemma" and not translator.status()["gemma"]:
        raise HTTPException(400, "No local Gemma model is installed or Ollama is not running")
    if body.translation_provider == "hunyuan" and not translator.status()["hunyuan"]:
        raise HTTPException(400, "The local Hunyuan translation server is not running")
    if body.transcription_provider == "gemma" and not gemma_audio.status()["available"]:
        raise HTTPException(400, "No local Gemma model is installed or Ollama is not running")
    if body.transcript_correction_provider == "gemma" and not translator.status()["gemma"]:
        raise HTTPException(400, "No local Gemma model is installed or Ollama is not running")
    for field, value in body.model_dump(exclude_none=True).items():
        setattr(lecture, field, value)
    await hub.publish(lecture_id, {"type": "lecture_updated", "payload": lecture.model_dump(mode="json")})
    return lecture


@app.get("/api/lectures/{lecture_id}/segments", response_model=list[Segment])
def list_segments(lecture_id: UUID) -> list[Segment]:
    get_lecture(lecture_id)
    return store.segments[lecture_id]


@app.post("/api/lectures/{lecture_id}/segments", response_model=Segment, status_code=201)
async def create_segment(lecture_id: UUID, body: SegmentCreate) -> Segment:
    lecture = get_lecture(lecture_id)
    return await create_lecture_segment(lecture, body)


async def create_lecture_segment(
    lecture: Lecture,
    body: SegmentCreate,
    translation_overrides: dict[str, str] | None = None,
    stage_timings: dict[str, float] | None = None,
) -> Segment:
    stage_timings = stage_timings if stage_timings is not None else {}
    best_text = body.admin_corrected_text or body.arabic_text
    started = perf_counter()
    detected_references = await run_in_threadpool(
        references.detect, best_text, body.confidence
    )
    stage_timings["citation_detection"] = stage_timings.get(
        "citation_detection", 0.0
    ) + (perf_counter() - started) * 1000
    try:
        started = perf_counter()
        translations = await run_in_threadpool(
            translator.translate_with_detected_references,
            best_text,
            lecture.languages,
            detected_references,
            lecture.source_language,
            lecture.translation_provider,
            lecture.privacy_mode,
        )
        stage_timings["translation"] = stage_timings.get(
            "translation", 0.0
        ) + (perf_counter() - started) * 1000
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc
    if not lecture.moderator_enabled:
        detected_references = references.accept_reference_suggestions(
            detected_references,
            confidence_threshold=lecture.reference_auto_accept_threshold,
            approval_status="auto_applied",
        )
    for translation in translations:
        if translation_overrides and translation.language in translation_overrides:
            translation.text = translation_overrides[translation.language]
    segment = Segment(
        lecture_id=lecture.id,
        **body.model_dump(exclude={
            "arabic_text",
            "raw_text",
            "llm_corrected_text",
            "admin_corrected_text",
            "language",
            "asr_model",
        }),
        arabic_text=best_text,
        raw_text=body.raw_text or body.arabic_text,
        llm_corrected_text=body.llm_corrected_text,
        admin_corrected_text=body.admin_corrected_text,
        normalized_text=normalize_arabic(best_text),
        language=body.language or lecture.source_language,
        asr_model=body.asr_model or asr_router.select(lecture.source_language, lecture.source_dialect, lecture.whisper_model),
        translations=translations,
        references=detected_references,
        status=Status.DRAFT if lecture.moderator_enabled else Status.PUBLISHED,
    )
    if not lecture.moderator_enabled:
        for item in segment.translations:
            item.approved = True
    store.segments[lecture.id].append(segment)
    started = perf_counter()
    await hub.publish(lecture.id, {"type": "segment_created", "payload": segment.model_dump(mode="json")})
    stage_timings["broadcast"] = stage_timings.get(
        "broadcast", 0.0
    ) + (perf_counter() - started) * 1000
    return segment


@app.post("/api/lectures/{lecture_id}/audio/transcribe", response_model=list[Segment])
async def transcribe_audio(
    lecture_id: UUID,
    response: Response,
    audio: UploadFile = File(...),
    offset_seconds: float = Form(default=0, ge=0),
) -> list[Segment]:
    request_started = perf_counter()
    timings: dict[str, float] = {}
    lecture = get_lecture(lecture_id)
    original_name = Path(audio.filename or "audio.webm").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".wav", ".webm"}:
        suffix = ".bin"
    lecture_audio_dir = AUDIO_ROOT / str(lecture.id)
    lecture_audio_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid4().hex[:12]}-{safe_filename(Path(original_name).stem, 'audio')}{suffix}"
    audio_path = lecture_audio_dir / stored_name
    uploaded_bytes = 0
    try:
        started = perf_counter()
        with audio_path.open("wb") as stored_audio:
            while chunk := await audio.read(1024 * 1024):
                uploaded_bytes += len(chunk)
                if uploaded_bytes > MAX_AUDIO_BYTES:
                    raise HTTPException(413, f"Audio upload exceeds the {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit")
                stored_audio.write(chunk)
        timings["upload_store"] = (perf_counter() - started) * 1000
        started = perf_counter()
        recent_context = correction_context(lecture)
        recent_whisper_context = whisper_context(lecture)
        selected_model = asr_router.select(lecture.source_language, lecture.source_dialect, lecture.whisper_model)
        timings["context"] = (perf_counter() - started) * 1000
        started = perf_counter()
        provider_errors = []
        for selected_provider in transcription_provider_candidates(lecture):
            try:
                if selected_provider == "gemma":
                    result = await run_in_threadpool(
                        gemma_audio.transcribe,
                        audio_path,
                        lecture.source_language,
                        recent_whisper_context,
                        recent_context,
                    )
                elif selected_provider == "huggingface":
                    result = await run_in_threadpool(
                        huggingface_whisper.transcribe,
                        audio_path,
                        lecture.source_language,
                        selected_model,
                        recent_whisper_context,
                    )
                elif selected_provider == "cohere":
                    result = await run_in_threadpool(
                        cohere_arabic.transcribe,
                        audio_path,
                        lecture.source_language,
                        None,
                        recent_whisper_context,
                    )
                elif selected_provider == "speechmatics":
                    result = await run_in_threadpool(
                        speechmatics.transcribe,
                        audio_path,
                        lecture.source_language,
                        None,
                        recent_whisper_context,
                    )
                else:
                    result = await run_in_threadpool(
                        whisper.transcribe,
                        audio_path,
                        lecture.source_language,
                        selected_model,
                        recent_whisper_context,
                    )
                break
            except RuntimeError as exc:
                if lecture.transcription_provider != "auto":
                    raise
                provider_errors.append(f"{selected_provider}: {exc}")
        else:
            raise RuntimeError(
                "Automatic transcription failed for every available provider: "
                + "; ".join(provider_errors)
            )
        timings["transcription"] = (perf_counter() - started) * 1000
        correction_started = perf_counter()
        if selected_provider != "gemma" and lecture.transcript_correction_provider == "gemma":
            correction_history = [
                segment_best_text(segment)
                for segment in store.segments[lecture.id][-2:]
            ]
            for segment in result["segments"]:
                raw_text = segment["text"]
                segment_context = build_correction_context(
                    result.get("language") or lecture.source_language,
                    correction_history,
                )
                corrected = await run_in_threadpool(
                    translator.refine_transcript,
                    raw_text,
                    result.get("language") or lecture.source_language,
                    segment_context,
                )
                segment["raw_text"] = raw_text
                if corrected.strip():
                    segment["corrected_text"] = corrected.strip()
                    segment["correction_model"] = translator.status().get("gemma_model")
                correction_history.append(raw_text)
        timings["correction"] = (perf_counter() - correction_started) * 1000
        for segment in result["segments"]:
            segment.setdefault("asr_model", selected_model)
        created = []
        for item in result["segments"]:
            if not item["text"]:
                continue
            created.append(
                await create_lecture_segment(
                    lecture,
                    SegmentCreate(
                        arabic_text=item["text"],
                        raw_text=item.get("raw_text") or item["text"],
                        llm_corrected_text=item.get("corrected_text"),
                        language=result.get("language") or lecture.source_language,
                        asr_model=item.get("asr_model") or asr_router.select(
                            lecture.source_language, lecture.source_dialect, lecture.whisper_model
                        ),
                        correction_model=item.get("correction_model"),
                        confidence=item["confidence"],
                        start_seconds=offset_seconds + item["start"],
                        end_seconds=offset_seconds + item["end"],
                    ),
                    stage_timings=timings,
                )
            )
    except HTTPException:
        audio_path.unlink(missing_ok=True)
        raise
    except RuntimeError as exc:
        audio_path.unlink(missing_ok=True)
        raise HTTPException(503, str(exc)) from exc
    except Exception:
        audio_path.unlink(missing_ok=True)
        raise
    finally:
        await audio.close()
    store.audio_files[lecture.id].append(
        {
            "path": str(audio_path),
            "original_name": original_name,
            "stored_name": stored_name,
            "content_type": audio.content_type or "application/octet-stream",
            "size_bytes": uploaded_bytes,
            "offset_seconds": offset_seconds,
            "duration_seconds": max((item.get("end", 0) for item in result["segments"]), default=0),
        }
    )
    timings["total"] = (perf_counter() - request_started) * 1000
    performance.record("transcribe", selected_provider, timings)
    response.headers["Server-Timing"] = server_timing_header(timings)
    response.headers["X-ASR-Provider"] = selected_provider
    return created


@app.get("/api/lectures/{lecture_id}/export")
def export_lecture(lecture_id: UUID) -> FileResponse:
    lecture = get_lecture(lecture_id)
    output_path, download_name = build_lecture_export(
        lecture,
        store.segments[lecture_id],
        store.audio_files[lecture_id],
    )
    return FileResponse(
        output_path,
        media_type="application/zip",
        filename=download_name,
        background=BackgroundTask(output_path.unlink, missing_ok=True),
    )


@app.patch("/api/lectures/{lecture_id}/segments/{segment_id}", response_model=Segment)
async def update_segment(lecture_id: UUID, segment_id: UUID, body: SegmentUpdate) -> Segment:
    get_lecture(lecture_id)
    try:
        segment = store.segment(lecture_id, segment_id)
    except StopIteration as exc:
        raise HTTPException(404, "Segment not found") from exc
    edited_text = body.admin_corrected_text if body.admin_corrected_text is not None else body.arabic_text
    if edited_text is not None:
        segment.admin_corrected_text = edited_text
        segment.arabic_text = edited_text
        segment.normalized_text = normalize_arabic(edited_text)
        segment.references = await run_in_threadpool(
            references.detect, edited_text, segment.confidence
        )
        try:
            segment.translations = await run_in_threadpool(
                translator.translate_with_detected_references,
                edited_text,
                get_lecture(lecture_id).languages,
                segment.references,
                get_lecture(lecture_id).source_language,
                get_lecture(lecture_id).translation_provider,
                get_lecture(lecture_id).privacy_mode,
            )
        except RuntimeError:
            segment.translations = await run_in_threadpool(
                translator.translate,
                edited_text,
                get_lecture(lecture_id).languages,
                get_lecture(lecture_id).source_language,
                "local",
                True,
            )
        if segment.status == Status.PUBLISHED:
            for translation in segment.translations:
                translation.approved = True
    if body.status is not None:
        segment.status = body.status
        if body.status == Status.PUBLISHED:
            for item in segment.translations:
                item.approved = True
    await hub.publish(lecture_id, {"type": "segment_updated", "payload": segment.model_dump(mode="json")})
    return segment


@app.post("/api/lectures/{lecture_id}/segments/{segment_id}/references", response_model=Segment)
async def add_manual_reference(
    lecture_id: UUID, segment_id: UUID, body: ReferenceCreate
) -> Segment:
    get_lecture(lecture_id)
    try:
        segment = store.segment(lecture_id, segment_id)
    except StopIteration as exc:
        raise HTTPException(404, "Segment not found") from exc
    excerpt_start = segment.arabic_text.find(body.excerpt)
    if excerpt_start < 0:
        raise HTTPException(400, "The selected excerpt is not present in the current transcript")
    matches = [
        match for match in references.detect(body.excerpt, segment.confidence, body.kind)
        if match.kind == body.kind and match.start_char is not None and match.end_char is not None
    ]
    if not matches:
        label = "Quran" if body.kind == "quran" else "Hadith"
        raise HTTPException(404, f"No supported {label} match was found for the selected words")
    for match in matches:
        match.start_char += excerpt_start
        match.end_char += excerpt_start
        match.suggestion_accepted = False
    candidate_keys = {(match.kind, match.reference) for match in matches}
    segment.references = matches + [
        item for item in segment.references
        if (item.kind, item.reference) not in candidate_keys
    ]
    await hub.publish(lecture_id, {"type": "segment_updated", "payload": segment.model_dump(mode="json")})
    return segment


@app.post(
    "/api/lectures/{lecture_id}/segments/{segment_id}/references/publish-best",
    response_model=Segment,
)
async def publish_with_best_references(
    lecture_id: UUID, segment_id: UUID, response: Response
) -> Segment:
    request_started = perf_counter()
    timings: dict[str, float] = {}
    lecture = get_lecture(lecture_id)
    try:
        segment = store.segment(lecture_id, segment_id)
    except StopIteration as exc:
        raise HTTPException(404, "Segment not found") from exc

    trusted_by_key = {
        (match.kind, match.reference): match.model_copy(deep=True)
        for match in segment.references
        if has_trusted_reference_translations(match, lecture.languages)
    }
    started = perf_counter()
    accepted = references.accept_reference_suggestions(
        segment.references,
        confidence_threshold=-1,
        approval_status="admin_approved",
    )
    if not accepted:
        raise HTTPException(400, "No citation suggestion has a detected transcript span")
    timings["citation_selection"] = (perf_counter() - started) * 1000

    segment.references = accepted
    trusted_selected = [
        trusted_by_key[(match.kind, match.reference)]
        for match in accepted
        if (match.kind, match.reference) in trusted_by_key
    ]
    translation_by_language = {
        translation.language: translation.text
        for translation in segment.translations
    }
    already_reference_aware = all(
        reference.translations.get(language, "") in translation_by_language.get(language, "")
        for reference in trusted_selected
        for language in lecture.languages
    )
    started = perf_counter()
    if trusted_selected and not already_reference_aware:
        segment.translations = await translate_with_selected_references(
            lecture,
            segment.arabic_text,
            trusted_selected,
        )
    timings["translation"] = (perf_counter() - started) * 1000
    segment.status = Status.PUBLISHED
    for translation in segment.translations:
        translation.approved = True
    started = perf_counter()
    await hub.publish(
        lecture_id,
        {"type": "segment_updated", "payload": segment.model_dump(mode="json")},
    )
    timings["broadcast"] = (perf_counter() - started) * 1000
    timings["total"] = (perf_counter() - request_started) * 1000
    performance.record("publish_citation", lecture.translation_provider, timings)
    response.headers["Server-Timing"] = server_timing_header(timings)
    return segment


@app.post("/api/lectures/{lecture_id}/segments/{segment_id}/references/apply", response_model=Segment)
async def apply_detected_reference(
    lecture_id: UUID, segment_id: UUID, body: ReferenceApply
) -> Segment:
    lecture = get_lecture(lecture_id)
    try:
        segment = store.segment(lecture_id, segment_id)
        match = next(
            item
            for item in segment.references
            if item.kind == body.kind and item.reference == body.reference
        )
    except (KeyError, StopIteration) as exc:
        raise HTTPException(404, "Reference suggestion not found") from exc
    has_trusted_translations = has_trusted_reference_translations(match, lecture.languages)
    if body.publish and not has_trusted_translations:
        raise HTTPException(
            409,
            "This citation does not have a verified corpus translation for every target language",
        )
    accepted = references.accept_reference_suggestions(
        [match],
        confidence_threshold=-1,
        approval_status="admin_approved",
    )
    if not accepted:
        raise HTTPException(400, "Reference suggestion has no detected transcript span")
    match = accepted[0]
    segment.references = [match] + [
        item
        for item in segment.references
        if item is not match and not (
            item.start_char is not None
            and item.end_char is not None
            and match.start_char < item.end_char
            and match.end_char > item.start_char
        )
    ]
    if body.publish:
        try:
            segment.translations = await run_in_threadpool(
                translator.translate_with_reference,
                segment.arabic_text,
                lecture.languages,
                match,
                lecture.source_language,
                lecture.translation_provider,
                lecture.privacy_mode,
            )
        except RuntimeError:
            segment.translations = await run_in_threadpool(
                translator.translate_with_reference,
                segment.arabic_text,
                lecture.languages,
                match,
                lecture.source_language,
                "local",
                True,
            )
        segment.status = Status.PUBLISHED
        for translation in segment.translations:
            translation.approved = True
    await hub.publish(lecture_id, {"type": "segment_updated", "payload": segment.model_dump(mode="json")})
    return segment


@app.patch("/api/lectures/{lecture_id}/segments/{segment_id}/translations/{language}", response_model=Segment)
async def update_translation(
    lecture_id: UUID, segment_id: UUID, language: str, body: TranslationUpdate
) -> Segment:
    try:
        segment = store.segment(lecture_id, segment_id)
        item = next(t for t in segment.translations if t.language == language)
    except (KeyError, StopIteration) as exc:
        raise HTTPException(404, "Translation not found") from exc
    item.text = body.text
    item.edited = True
    item.approved = body.approved
    await hub.publish(lecture_id, {"type": "translation_updated", "payload": segment.model_dump(mode="json")})
    return segment


@app.post(
    "/api/lectures/{lecture_id}/segments/{segment_id}/translations/retranslate",
    response_model=Segment,
)
async def retranslate_segment(
    lecture_id: UUID,
    segment_id: UUID,
    body: RetranslateRequest,
) -> Segment:
    lecture = get_lecture(lecture_id)
    if body.language not in lecture.languages:
        raise HTTPException(400, "The requested language is not enabled for this lecture")
    try:
        segment = store.segment(lecture_id, segment_id)
    except StopIteration as exc:
        raise HTTPException(404, "Segment not found") from exc

    try:
        translated = await run_in_threadpool(
            translator.translate,
            segment.arabic_text,
            [body.language],
            lecture.source_language,
            body.provider,
            lecture.privacy_mode,
        )
    except RuntimeError as exc:
        raise HTTPException(502, str(exc)) from exc

    replacement = translated[0]
    replacement.retranslated = True
    replacement.approved = segment.status == Status.PUBLISHED
    segment.translations = [
        replacement if item.language == body.language else item
        for item in segment.translations
    ]
    if not any(item.language == body.language for item in segment.translations):
        segment.translations.append(replacement)
    await hub.publish(
        lecture_id,
        {"type": "translation_updated", "payload": segment.model_dump(mode="json")},
    )
    return segment


@app.post("/api/lectures/{lecture_id}/demo", response_model=list[Segment])
async def seed_demo(lecture_id: UUID) -> list[Segment]:
    lecture = get_lecture(lecture_id)
    samples = [
        "السلام عليكم ورحمة الله وبركاته",
        "قال الله تعالى إن مع العسر يسرا",
        "وقال رسول الله صلى الله عليه وسلم إنما الأعمال بالنيات",
    ]
    created = []
    for text in samples:
        created.append(await create_lecture_segment(lecture, SegmentCreate(arabic_text=text)))
    return created


@app.websocket("/ws/lectures/{lecture_id}")
async def lecture_socket(websocket: WebSocket, lecture_id: UUID) -> None:
    await hub.connect(lecture_id, websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        hub.disconnect(lecture_id, websocket)


LIVE_FRONTEND_ROOT = ROOT / "frontend-live" / "dist"
LIVE_FRONTEND_INDEX = LIVE_FRONTEND_ROOT / "index.html"


@app.get("/")
@app.get("/overlay")
def admin_app() -> FileResponse:
    if LIVE_FRONTEND_INDEX.exists():
        return FileResponse(LIVE_FRONTEND_INDEX)
    return FileResponse(ROOT / "frontend-admin" / "index.html")


@app.get("/audience")
def audience_app() -> FileResponse:
    if LIVE_FRONTEND_INDEX.exists():
        return FileResponse(LIVE_FRONTEND_INDEX)
    return FileResponse(ROOT / "frontend-audience" / "index.html")


if not LEGACY_API_ENABLED:
    disabled_prefixes = (
        "/api/lectures",
        "/api/references",
        "/api/whisper",
        "/ws/lectures",
    )
    app.router.routes = [
        route
        for route in app.router.routes
        if not str(getattr(route, "path", "")).startswith(disabled_prefixes)
    ]


if LIVE_FRONTEND_ROOT.exists():
    app.mount(
        "/live-assets",
        StaticFiles(directory=LIVE_FRONTEND_ROOT),
        name="live-assets",
    )
app.mount("/admin-assets", StaticFiles(directory=ROOT / "frontend-admin"), name="admin-assets")
app.mount("/audience-assets", StaticFiles(directory=ROOT / "frontend-audience"), name="audience-assets")
