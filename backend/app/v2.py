from __future__ import annotations

import asyncio
import base64
import plistlib
import struct
from datetime import datetime, timezone
from uuid import NAMESPACE_DNS, UUID, uuid5

from fastapi import (
    APIRouter,
    Body,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Response,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import Response as FastAPIResponse, StreamingResponse

from .live_auth import live_auth
from .live_exports import export_zip, transcript_text, subtitle_text
from .caption_outputs import MediaClockAnchor
from pydantic import BaseModel, Field
from .live_models import (
    EngineHypothesis,
    LiveSegment,
    LiveSegmentPatch,
    LiveSession,
    LiveSessionCreate,
    LoginRequest,
    Readiness,
    ReferenceDecision,
    ReferenceSearchRequest,
    ReferenceSearchResponse,
    SegmentDiscardRequest,
    SegmentEditingRequest,
    SegmentAttentionRequest,
    SegmentHoldRequest,
    SegmentRestoreRequest,
    SegmentRevision,
    SegmentSuggestionRequest,
    SegmentSuggestionResponse,
    SessionPublicationPatch,
    TranslationCancelRequest,
    TranslationRetryRequest,
)
from .live_service import CaptureConflict, live_runtime, venue_tls_ca_path
from .live_store import RevisionConflict
from .media_sources import MediaSourceInfo, MediaSourceRequest, media_sources
from .live_providers import LocalTtsClient
from .voice_profiles import (
    MAX_SAMPLE_BYTES,
    VOICE_ID_PATTERN,
    VoiceConsent,
    VoiceProfile,
    voice_profiles,
)


router = APIRouter(prefix="/api/v2", tags=["live-v2"])


class OutputSettingsPatch(BaseModel):
    paused: bool


class TrialFlag(BaseModel):
    segment_id: UUID | None = None
    note: str = Field(default="", max_length=500)


@router.post("/sessions/{session_id}/output-token", dependencies=[Depends(live_auth.require_admin)])
def output_token(session_id: UUID, revoke_previous: bool = False):
    session = _session_or_404(session_id)
    if revoke_previous:
        session = live_runtime.store.revoke_output_tokens(session_id)
    return {"token": live_auth.issue_output(session_id, session.output_token_version)}


@router.patch("/sessions/{session_id}/outputs", dependencies=[Depends(live_auth.require_admin)])
async def pause_outputs(session_id: UUID, body: OutputSettingsPatch):
    session = _session_or_404(session_id)
    if session.status in {"ending", "ended"}:
        raise HTTPException(409, "The session has ended")
    async with live_runtime.pipeline._publication_locks[session_id]:
        session = live_runtime.store.set_output_paused(session_id, body.paused)
        live_runtime.store.audit(session_id, "outputs.paused" if body.paused else "outputs.resumed", "moderator", {})
        if not body.paused:
            live_runtime.pipeline.outputs.flush(session_id)
            await live_runtime.pipeline._flush_publication_queue_locked(session_id)
    live_runtime.broker.publish(session_id, "session.output_settings_changed", {"session": session.model_dump(mode="json")}, audience_visible=True)
    return session


@router.get("/sessions/{session_id}/outputs")
def output_snapshot(session_id: UUID, token: str = Query()):
    session = _session_or_404(session_id)
    if not (live_auth.output_allowed(token, session_id, session.output_token_version) or live_auth.audience_allowed(token, session_id)):
        raise HTTPException(401, "Invalid or expired output link")
    return {"session": _public_output_session(session), "outputs": live_runtime.pipeline.outputs.published(session_id)}


def _public_output_session(session: LiveSession) -> dict:
    # Output links cannot reveal operator hints, configuration, or other tokens.
    return session.model_dump(mode="json", include={
        "id", "title", "speaker", "status", "source_locale", "target_locale",
        "target_locales", "caption_delivery", "output_paused", "spoken_locales",
    })


@router.get("/sessions/{session_id}/sync", dependencies=[Depends(live_auth.require_admin)])
def sync_markers(session_id: UUID):
    _session_or_404(session_id)
    return live_runtime.pipeline.outputs.anchors(session_id)


@router.post("/sessions/{session_id}/sync", dependencies=[Depends(live_auth.require_admin)])
def add_sync_marker(session_id: UUID, body: MediaClockAnchor):
    _session_or_404(session_id)
    return live_runtime.pipeline.outputs.add_anchor(session_id, body)


@router.post("/sessions/{session_id}/flags", dependencies=[Depends(live_auth.require_admin)])
def flag_moment(session_id: UUID, body: TrialFlag):
    session = _session_or_404(session_id)
    timings = {}
    if body.segment_id:
        segment = _segment_or_404(body.segment_id)
        if segment.session_id != session_id:
            raise HTTPException(404, "Caption is not in this session")
        timings = segment.stage_timings_ms
    live_runtime.store.audit(session_id, "trial.flagged", "moderator", {
        "segment_id": str(body.segment_id) if body.segment_id else None,
        "sample_cursor": session.audio_sample_cursor, "timings": timings, "note": body.note,
    })
    return {"recorded": True}


@router.get("/sessions/{session_id}/subtitles", dependencies=[Depends(live_auth.require_admin)])
def export_subtitles(session_id: UUID, locale: str = Query(default="en", pattern="^(ar|en|de)$"),
                     format: str = Query(default="srt", pattern="^(srt|vtt)$"),
                     clock: str = Query(default="session", pattern="^(session|media)$"),
                     source_id: str = "recording", offset_seconds: float = Query(default=0, ge=-86400, le=86400)):
    _session_or_404(session_id)
    anchors = [a for a in live_runtime.pipeline.outputs.anchors(session_id) if a.source_id == source_id] if clock == "media" else []
    if clock == "media" and not anchors:
        raise HTTPException(422, "Add a recording sync marker first")
    try:
        content = subtitle_text(live_runtime.store.segments(session_id), locale, format, anchors=anchors, offset_seconds=offset_seconds)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return FastAPIResponse(content, media_type="text/vtt" if format == "vtt" else "application/x-subrip",
                           headers={"Content-Disposition": f'attachment; filename="captions-{locale}.{format}"', "Cache-Control": "no-store"})


def _session_or_404(session_id: UUID) -> LiveSession:
    try:
        return live_runtime.store.session(session_id)
    except KeyError as exc:
        raise HTTPException(404, "Live session not found") from exc


def _segment_or_404(segment_id: UUID) -> LiveSegment:
    try:
        return live_runtime.store.segment(segment_id)
    except KeyError as exc:
        raise HTTPException(404, "Live segment not found") from exc


@router.get("/health/live")
def liveness() -> dict:
    return {"status": "ok", "service": "iltp-edge-v2"}


@router.get("/health/ready", response_model=Readiness)
async def readiness() -> dict:
    return await live_runtime.readiness()


@router.get("/network/venue-ca.mobileconfig")
def venue_ca_profile() -> FastAPIResponse:
    certificate_path = venue_tls_ca_path()
    try:
        pem = certificate_path.read_text(encoding="ascii")
        encoded = "".join(
            line.strip()
            for line in pem.splitlines()
            if line and not line.startswith("-----")
        )
        certificate = base64.b64decode(encoded, validate=True)
    except (OSError, ValueError) as exc:
        raise HTTPException(404, "Venue HTTPS certificate is not ready") from exc
    profile_id = str(uuid5(NAMESPACE_DNS, "bayan.venue.ca.profile")).upper()
    certificate_id = str(uuid5(NAMESPACE_DNS, "bayan.venue.ca.certificate")).upper()
    payload = {
        "PayloadContent": [
            {
                "PayloadCertificateFileName": "Bayan-Venue-CA.cer",
                "PayloadContent": certificate,
                "PayloadDescription": "Trusts the local Bayan venue HTTPS service.",
                "PayloadDisplayName": "Bayan Venue Local CA",
                "PayloadIdentifier": "app.bayan.venue.ca",
                "PayloadType": "com.apple.security.root",
                "PayloadUUID": certificate_id,
                "PayloadVersion": 1,
            }
        ],
        "PayloadDescription": (
            "Allows secure microphone capture and full moderator access on "
            "this venue's private Wi-Fi or hotspot."
        ),
        "PayloadDisplayName": "Bayan Venue HTTPS",
        "PayloadIdentifier": "app.bayan.venue.profile",
        "PayloadOrganization": "Bayan Live Captions",
        "PayloadRemovalDisallowed": False,
        "PayloadType": "Configuration",
        "PayloadUUID": profile_id,
        "PayloadVersion": 1,
    }
    return FastAPIResponse(
        content=plistlib.dumps(payload, fmt=plistlib.FMT_XML),
        media_type="application/x-apple-aspen-config",
        headers={
            "Content-Disposition": 'attachment; filename="Bayan-Venue-HTTPS.mobileconfig"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/network/venue-ca.crt")
def venue_ca_certificate() -> FastAPIResponse:
    certificate_path = venue_tls_ca_path()
    try:
        certificate = certificate_path.read_bytes()
    except OSError as exc:
        raise HTTPException(404, "Venue HTTPS certificate is not ready") from exc
    return FastAPIResponse(
        content=certificate,
        media_type="application/x-x509-ca-cert",
        headers={
            "Content-Disposition": 'attachment; filename="Bayan-Venue-CA.crt"',
            "Cache-Control": "no-store",
        },
    )


@router.post("/auth/login")
def login(body: LoginRequest, response: Response) -> dict:
    if not live_auth.enabled:
        return {"authenticated": True, "authentication_enabled": False}
    if not live_auth.verify_password(body.password):
        raise HTTPException(401, "Invalid moderator password")
    token, csrf = live_auth.issue_admin()
    response.set_cookie(
        live_auth.cookie_name,
        token,
        httponly=True,
        secure=live_auth.secure_cookie,
        samesite="strict",
        max_age=12 * 60 * 60,
    )
    response.set_cookie(
        live_auth.csrf_cookie_name,
        csrf,
        httponly=False,
        secure=live_auth.secure_cookie,
        samesite="strict",
        max_age=12 * 60 * 60,
    )
    return {"authenticated": True, "authentication_enabled": True}


@router.post("/auth/logout")
def logout(response: Response) -> dict:
    response.delete_cookie(live_auth.cookie_name)
    response.delete_cookie(live_auth.csrf_cookie_name)
    return {"authenticated": False}


@router.get("/auth/status")
def auth_status() -> dict:
    return {"authentication_enabled": live_auth.enabled}


@router.post(
    "/media-sources",
    response_model=MediaSourceInfo,
    status_code=201,
    dependencies=[Depends(live_auth.require_admin)],
)
async def resolve_media_source(body: MediaSourceRequest) -> MediaSourceInfo:
    try:
        return await media_sources.resolve(str(body.url))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get(
    "/media-sources/{source_id}/content",
    dependencies=[Depends(live_auth.require_admin)],
)
async def media_source_content(source_id: UUID, request: Request):
    return await media_sources.proxy(source_id, request)


@router.head(
    "/media-sources/{source_id}/content",
    dependencies=[Depends(live_auth.require_admin)],
)
async def media_source_content_head(source_id: UUID, request: Request):
    return await media_sources.proxy(source_id, request)


@router.get(
    "/media-sources/{source_id}/audio",
    dependencies=[Depends(live_auth.require_admin)],
)
async def media_source_audio(source_id: UUID, request: Request):
    return await media_sources.proxy(source_id, request, "audio")


@router.head(
    "/media-sources/{source_id}/audio",
    dependencies=[Depends(live_auth.require_admin)],
)
async def media_source_audio_head(source_id: UUID, request: Request):
    return await media_sources.proxy(source_id, request, "audio")


@router.get(
    "/media-sources/{source_id}",
    response_model=MediaSourceInfo,
    dependencies=[Depends(live_auth.require_admin)],
)
async def media_source_info(source_id: UUID) -> MediaSourceInfo:
    try:
        return (await media_sources.source(source_id)).public()
    except KeyError as exc:
        raise HTTPException(404, "Video source expired; load the URL again") from exc


@router.delete(
    "/media-sources/{source_id}",
    status_code=204,
    dependencies=[Depends(live_auth.require_admin)],
)
async def delete_media_source(source_id: UUID) -> FastAPIResponse:
    await media_sources.delete(source_id)
    return FastAPIResponse(status_code=204)


@router.get(
    "/sessions",
    response_model=list[LiveSession],
    dependencies=[Depends(live_auth.require_admin)],
)
def list_sessions() -> list[LiveSession]:
    return live_runtime.store.sessions()


def _check_spoken_language_count(locales: list[str]) -> None:
    limit = LocalTtsClient.max_languages()
    if len(locales) > limit:
        raise HTTPException(
            422, "This computer can speak one translation language at a time; choose English or German",
        )


@router.post(
    "/sessions",
    response_model=LiveSession,
    status_code=201,
    dependencies=[Depends(live_auth.require_admin)],
)
async def create_session(body: LiveSessionCreate) -> LiveSession:
    _check_spoken_language_count(body.spoken_locales)
    if body.speech_voice_id is not None:
        try:
            voice_profiles.get(body.speech_voice_id)
        except KeyError as exc:
            raise HTTPException(422, "The chosen voice profile no longer exists") from exc
    selected_asr, selected_translation = await live_runtime.select_engines(body)
    if "unavailable" in {selected_asr, selected_translation}:
        failures = await live_runtime.selection_failures(body)
        raise HTTPException(
            409,
            "; ".join(failures) or "The selected models are unavailable",
        )
    session = live_runtime.store.create_session(
        body,
        selected_asr=selected_asr,
        selected_translation=selected_translation,
    )
    session.audience_token = live_auth.issue_audience(session.id)
    await live_runtime.prepare_session(session)
    event = live_runtime.broker.publish(
        session.id,
        "session.ready",
        {"session": session.model_dump(mode="json")},
    )
    await live_runtime.relay.publish(event.model_dump(mode="json"))
    return session


@router.get("/sessions/{session_id}", response_model=LiveSession)
def read_session(
    session_id: UUID,
    request: Request,
    audience_token: str | None = Query(default=None, alias="token"),
) -> LiveSession:
    session = _session_or_404(session_id)
    if audience_token:
        if not live_auth.audience_allowed(audience_token, session_id):
            raise HTTPException(401, "Invalid or expired audience token")
        return session
    live_auth.require_admin(
        request,
        admin_cookie=request.cookies.get(live_auth.cookie_name),
        csrf_cookie=request.cookies.get(live_auth.csrf_cookie_name),
        csrf_header=request.headers.get("X-CSRF-Token"),
    )
    session.audience_token = live_auth.issue_audience(session.id)
    return session


@router.post(
    "/sessions/{session_id}/start",
    response_model=LiveSession,
    dependencies=[Depends(live_auth.require_admin)],
)
async def start_session(session_id: UUID) -> LiveSession:
    current = _session_or_404(session_id)
    if not await live_runtime.session_models_ready(current):
        raise HTTPException(409, "Local models are still warming")
    # Older studio versions exposed a separate output pause. Starting or
    # resuming capture is now the single operator control, so clear any stale
    # output hold left by that retired control.
    if current.output_paused:
        async with live_runtime.pipeline._publication_locks[session_id]:
            live_runtime.store.set_output_paused(session_id, False)
            live_runtime.pipeline.outputs.flush(session_id)
            await live_runtime.pipeline._flush_publication_queue_locked(session_id)
    session = live_runtime.store.set_session_status(session_id, "live")
    event = live_runtime.broker.publish(
        session_id,
        "session.started",
        {"session": session.model_dump(mode="json")},
        audience_visible=True,
    )
    await live_runtime.relay.publish(event.model_dump(mode="json"))
    return session


@router.get(
    "/sessions/{session_id}/preflight",
    dependencies=[Depends(live_auth.require_admin)],
)
async def session_preflight(session_id: UUID) -> dict[str, object]:
    session = _session_or_404(session_id)
    return await live_runtime.session_preflight(session)


@router.patch(
    "/sessions/{session_id}/publication",
    response_model=LiveSession,
    dependencies=[Depends(live_auth.require_admin)],
)
async def update_publication_settings(
    session_id: UUID,
    body: SessionPublicationPatch,
) -> LiveSession:
    session = _session_or_404(session_id)
    try:
        if body.spoken_locales is not None:
            if any(locale not in session.target_locales for locale in body.spoken_locales):
                raise HTTPException(422, "Spoken languages must be caption languages")
            _check_spoken_language_count(body.spoken_locales)
            session = live_runtime.store.set_spoken_locales(session_id, body.spoken_locales)
            live_runtime.speech.reconcile(session)
            live_runtime.broker.publish(
                session_id,
                "session.output_settings_changed",
                {"session": session.model_dump(mode="json")},
                audience_visible=True,
            )
        if body.auto_publish_delay_seconds is not None:
            session = await live_runtime.pipeline.update_publication_delay(
                session_id,
                body.auto_publish_delay_seconds,
            )
        return session
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get(
    "/sessions/{session_id}/speech",
    dependencies=[Depends(live_auth.require_admin)],
)
async def speech_status(session_id: UUID) -> dict:
    session = _session_or_404(session_id)
    return {
        "spoken_locales": session.spoken_locales,
        "tts": await live_runtime.tts.status(),
        "capture": live_runtime.voice_capture.status(session_id),
        **live_runtime.speech.status(session_id),
    }


class LiveVoiceCaptureRequest(BaseModel):
    speaker_name: str = ""
    recorded_by: str = ""
    consent_text: str = ""
    consent_accepted: bool = False
    intended_use: str = ""


@router.post(
    "/sessions/{session_id}/voice-capture",
    dependencies=[Depends(live_auth.require_admin)],
)
async def start_voice_capture(session_id: UUID, body: LiveVoiceCaptureRequest) -> dict:
    """Clone the speaker's voice from this session's audio, with his consent."""
    from datetime import date

    from pydantic import ValidationError

    session = _session_or_404(session_id)
    if session.status in {"ending", "ended"}:
        raise HTTPException(409, "This session has ended")
    try:
        consent = VoiceConsent(**body.model_dump(), recorded_on=date.today())
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    live_runtime.store.audit(session_id, "voice_capture.started", "moderator", {
        "speaker_name": consent.speaker_name, "recorded_by": consent.recorded_by,
    })
    return live_runtime.voice_capture.start(session_id, consent)


@router.delete(
    "/sessions/{session_id}/voice-capture",
    dependencies=[Depends(live_auth.require_admin)],
)
async def cancel_voice_capture(session_id: UUID) -> dict:
    _session_or_404(session_id)
    return live_runtime.voice_capture.cancel(session_id)


@router.get("/sessions/{session_id}/audio/{locale}.mp3")
async def speech_audio(
    session_id: UUID,
    locale: str = Path(pattern="^(en|de)$"),
    token: str | None = Query(default=None),
) -> StreamingResponse:
    session = _session_or_404(session_id)
    # The same audience link that opens the caption stream.
    if not live_auth.audience_allowed(token, session_id):
        raise HTTPException(401, "Invalid or expired audience token")
    if session.status in {"ending", "ended"} or locale not in session.spoken_locales:
        raise HTTPException(404, "Spoken translation is off for this language")
    listener = live_runtime.speech.listen(session, locale)
    if listener is None:
        raise HTTPException(404, "Spoken translation is off for this language")
    return StreamingResponse(
        listener.chunks(),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


@router.get(
    "/voices",
    response_model=list[VoiceProfile],
    dependencies=[Depends(live_auth.require_admin)],
)
def list_voices() -> list[VoiceProfile]:
    return voice_profiles.list()


@router.post(
    "/voices",
    response_model=VoiceProfile,
    status_code=201,
    dependencies=[Depends(live_auth.require_admin)],
)
async def create_voice(
    file: UploadFile = File(...),
    speaker_name: str = Form(""),
    recorded_by: str = Form(""),
    recorded_on: str = Form(""),
    consent_text: str = Form(""),
    consent_accepted: bool = Form(False),
    intended_use: str = Form(""),
) -> VoiceProfile:
    from pydantic import ValidationError

    try:
        consent = VoiceConsent(
            speaker_name=speaker_name,
            recorded_by=recorded_by,
            recorded_on=recorded_on,
            consent_text=consent_text,
            consent_accepted=consent_accepted,
            intended_use=intended_use,
        )
    except ValidationError as exc:
        raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
    data = await file.read(MAX_SAMPLE_BYTES + 1)
    try:
        profile = voice_profiles.create(consent, data)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        data = b""
    live_runtime.store.audit(None, "voice_profile.created", "moderator", {
        "voice_id": profile.id, "speaker_name": consent.speaker_name,
        "recorded_by": consent.recorded_by, "intended_use": consent.intended_use,
    })
    return profile


@router.delete(
    "/voices/{voice_id}",
    status_code=204,
    dependencies=[Depends(live_auth.require_admin)],
)
async def delete_voice(voice_id: str = Path(pattern=VOICE_ID_PATTERN)) -> FastAPIResponse:
    if any(
        session.speech_voice_id == voice_id and session.status != "ended"
        for session in live_runtime.store.sessions()
    ):
        raise HTTPException(409, "End the session that uses this voice before deleting it")
    try:
        voice_profiles.delete(voice_id)
    except KeyError as exc:
        raise HTTPException(404, "Voice profile not found") from exc
    await live_runtime.tts.forget_voice(voice_id)
    live_runtime.store.audit(None, "voice_profile.deleted", "moderator", {"voice_id": voice_id})
    return FastAPIResponse(status_code=204)


@router.post(
    "/sessions/{session_id}/end",
    response_model=LiveSession,
    dependencies=[Depends(live_auth.require_admin)],
)
async def end_session(session_id: UUID) -> LiveSession:
    previous = _session_or_404(session_id)
    if previous.status == "ended":
        return previous
    try:
        await live_runtime.begin_ending(session_id)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    await live_runtime.stop_session_audio(session_id)
    await live_runtime.pipeline.drain(session_id, timeout=35)
    ending_session = live_runtime.store.session(session_id)
    await live_runtime.release_session_models(ending_session)
    session = await live_runtime.finish_ending(session_id)
    event = live_runtime.broker.publish(
        session_id,
        "session.ended",
        {"session": session.model_dump(mode="json")},
        audience_visible=True,
    )
    await live_runtime.relay.publish(event.model_dump(mode="json"))
    return session


@router.get("/sessions/{session_id}/segments", response_model=list[LiveSegment])
def list_segments(
    session_id: UUID,
    request: Request,
    token: str | None = Query(default=None),
) -> list[LiveSegment]:
    _session_or_404(session_id)
    if token:
        if not live_auth.audience_allowed(token, session_id):
            raise HTTPException(401, "Invalid or expired audience token")
        return live_runtime.store.segments(session_id, published_only=True)
    live_auth.require_admin(
        request,
        admin_cookie=request.cookies.get(live_auth.cookie_name),
        csrf_cookie=request.cookies.get(live_auth.csrf_cookie_name),
        csrf_header=request.headers.get("X-CSRF-Token"),
    )
    return live_runtime.store.segments(session_id)


@router.get(
    "/sessions/{session_id}/metrics",
    dependencies=[Depends(live_auth.require_admin)],
)
def session_metrics(session_id: UUID) -> dict:
    _session_or_404(session_id)
    return {
        **live_runtime.store.metrics(session_id),
        **live_runtime.broker.metrics(session_id),
        "audio_stream_active": session_id in live_runtime._active_audio,
    }


@router.get(
    "/sessions/{session_id}/export.zip",
    dependencies=[Depends(live_auth.require_admin)],
)
def export_session_zip(session_id: UUID) -> FastAPIResponse:
    session = _session_or_404(session_id)
    payload = export_zip(session, live_runtime.store.segments(session_id), anchors=live_runtime.pipeline.outputs.anchors(session_id))
    return FastAPIResponse(
        payload,
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="bayan-{session_id}.zip"',
            "Cache-Control": "no-store",
        },
    )


@router.get(
    "/sessions/{session_id}/export.txt",
    dependencies=[Depends(live_auth.require_admin)],
)
def export_session_text(session_id: UUID) -> FastAPIResponse:
    session = _session_or_404(session_id)
    payload = transcript_text(session, live_runtime.store.segments(session_id))
    return FastAPIResponse(
        payload,
        media_type="text/plain; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="bayan-{session_id}.txt"',
            "Cache-Control": "no-store",
        },
    )


@router.delete(
    "/sessions/{session_id}",
    status_code=204,
    dependencies=[Depends(live_auth.require_admin)],
)
async def delete_session(session_id: UUID) -> FastAPIResponse:
    session = _session_or_404(session_id)
    if session_id in live_runtime._active_audio:
        raise HTTPException(409, "Stop audio capture before deleting the session")
    if session.status != "ended":
        raise HTTPException(409, "End the session before deleting it")
    try:
        await live_runtime.delete_ended_session(session_id)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return FastAPIResponse(status_code=204)


@router.post(
    "/sessions/{session_id}/segments",
    response_model=LiveSegment,
    status_code=201,
    dependencies=[Depends(live_auth.require_admin)],
)
async def inject_final_transcript(
    session_id: UUID,
    text: str = Body(embed=True, min_length=1),
    confidence: float | None = Body(default=None, embed=True, ge=0, le=1),
) -> LiveSegment:
    """Operational fallback for a typed/pasted transcript; does not accept audio."""
    session = _session_or_404(session_id)
    if session.status in {"ending", "ended"}:
        raise HTTPException(409, "This session is ending or has ended")
    return await live_runtime.pipeline.final(
        session_id,
        EngineHypothesis(
            text=text,
            final=True,
            provider="moderator-input",
            confidence=confidence,
        ),
    )


@router.patch(
    "/segments/{segment_id}",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def revise_segment(segment_id: UUID, body: LiveSegmentPatch) -> LiveSegment:
    _segment_or_404(segment_id)
    try:
        return await live_runtime.pipeline.revise(
            segment_id,
            body.arabic_text,
            body.translation,
            body.translations,
            body.expected_revision,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get(
    "/segments/{segment_id}",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
def read_segment(segment_id: UUID) -> LiveSegment:
    return _segment_or_404(segment_id)


@router.get(
    "/segments/{segment_id}/revisions",
    response_model=list[SegmentRevision],
    dependencies=[Depends(live_auth.require_admin)],
)
def segment_revisions(segment_id: UUID) -> list[SegmentRevision]:
    _segment_or_404(segment_id)
    return live_runtime.store.segment_revisions(segment_id)


@router.post(
    "/segments/{segment_id}/revisions/restore",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def restore_segment_revision(
    segment_id: UUID,
    body: SegmentRestoreRequest,
) -> LiveSegment:
    current = _segment_or_404(segment_id)
    if current.revision != body.expected_revision:
        raise HTTPException(
            409,
            (
                f"Revision conflict: expected {body.expected_revision}, "
                f"current {current.revision}"
            ),
        )
    revision = next(
        (
            item
            for item in live_runtime.store.segment_revisions(segment_id)
            if item.revision == body.source_revision
        ),
        None,
    )
    if revision is None:
        raise HTTPException(404, "Revision not found")
    try:
        return await live_runtime.pipeline.revise(
            segment_id,
            revision.arabic_text,
            None,
            revision.translations,
            body.expected_revision,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/suggestions",
    response_model=SegmentSuggestionResponse,
    dependencies=[Depends(live_auth.require_admin)],
)
async def suggest_segment_replacements(
    segment_id: UUID,
    body: SegmentSuggestionRequest,
) -> SegmentSuggestionResponse:
    segment = _segment_or_404(segment_id)
    if segment.revision != body.expected_revision:
        raise HTTPException(
            409,
            (
                f"Revision conflict: expected {body.expected_revision}, "
                f"current {segment.revision}"
            ),
        )
    target_locale = (
        "en"
        if body.field in {"translation", "translation_en"}
        else "de"
        if body.field == "translation_de"
        else None
    )
    if target_locale and not segment.translations.get(target_locale):
        raise HTTPException(409, f"{target_locale} translation is not ready")
    session = _session_or_404(segment.session_id)
    session_segments = live_runtime.store.segments(session.id)
    segment_index = next(
        (
            index
            for index, candidate in enumerate(session_segments)
            if candidate.id == segment.id
        ),
        0,
    )
    previous_context = next(
        (
            candidate.translations.get(target_locale or "en")
            for candidate in reversed(session_segments[:segment_index])
            if candidate.published
            and candidate.translations.get(target_locale or "en")
        ),
        None,
    )
    try:
        return await live_runtime.suggestions.suggest(
            segment,
            session,
            body.field,
            body.start_char,
            body.end_char,
            previous_context,
            include_model=body.include_model,
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/translations/retry",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def retry_segment_translations(
    segment_id: UUID,
    body: TranslationRetryRequest,
) -> LiveSegment:
    _segment_or_404(segment_id)
    try:
        return await live_runtime.pipeline.retry_translations(
            segment_id,
            body.expected_revision,
            body.locales or None,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/translations/cancel",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def cancel_segment_translations(
    segment_id: UUID,
    body: TranslationCancelRequest,
) -> LiveSegment:
    _segment_or_404(segment_id)
    try:
        return await live_runtime.pipeline.cancel_translations(
            segment_id,
            body.expected_revision,
            body.locales,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/publish",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def publish_segment(
    segment_id: UUID,
    expected_revision: int = Body(embed=True, ge=1),
) -> LiveSegment:
    _segment_or_404(segment_id)
    try:
        return await live_runtime.pipeline.publish_segment(
            segment_id, expected_revision
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/hold",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def hold_segment(
    segment_id: UUID,
    body: SegmentHoldRequest,
) -> LiveSegment:
    _segment_or_404(segment_id)
    try:
        return await live_runtime.pipeline.hold_auto_publish(
            segment_id,
            body.expected_revision,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/attention",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def segment_attention(
    segment_id: UUID,
    body: SegmentAttentionRequest,
) -> LiveSegment:
    """Pause (active) or resume this caption's countdowns. Renew while active."""

    _segment_or_404(segment_id)
    if body.active:
        return await live_runtime.pipeline.pause_countdown(segment_id)
    return await live_runtime.pipeline.resume_countdown(segment_id)


@router.post(
    "/segments/{segment_id}/editing/start",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def start_segment_editing(
    segment_id: UUID,
    body: SegmentEditingRequest,
) -> LiveSegment:
    _segment_or_404(segment_id)
    try:
        return await live_runtime.pipeline.pause_auto_publish_for_editing(
            segment_id,
            body.expected_revision,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/editing/finish",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def finish_segment_editing(
    segment_id: UUID,
    body: SegmentEditingRequest,
) -> LiveSegment:
    _segment_or_404(segment_id)
    try:
        return await live_runtime.pipeline.resume_auto_publish_after_editing(
            segment_id,
            body.expected_revision,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/references/search",
    response_model=ReferenceSearchResponse,
    dependencies=[Depends(live_auth.require_admin)],
)
async def search_segment_reference(
    segment_id: UUID,
    body: ReferenceSearchRequest,
) -> ReferenceSearchResponse:
    _segment_or_404(segment_id)
    try:
        segment, matches = await live_runtime.pipeline.search_reference_span(
            segment_id,
            body.expected_revision,
            body.kind,
            body.start_char,
            body.end_char,
        )
        return ReferenceSearchResponse(segment=segment, matches=matches)
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post(
    "/segments/{segment_id}/discard",
    status_code=204,
    dependencies=[Depends(live_auth.require_admin)],
)
async def discard_segment(
    segment_id: UUID,
    body: SegmentDiscardRequest,
) -> FastAPIResponse:
    _segment_or_404(segment_id)
    try:
        await live_runtime.pipeline.discard_segment(
            segment_id,
            body.expected_revision,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    return FastAPIResponse(status_code=204)


@router.post(
    "/segments/{segment_id}/references/accept",
    response_model=LiveSegment,
    dependencies=[Depends(live_auth.require_admin)],
)
async def accept_reference(
    segment_id: UUID, body: ReferenceDecision
) -> LiveSegment:
    _segment_or_404(segment_id)
    try:
        return await live_runtime.pipeline.accept_reference(
            segment_id,
            body.expected_revision,
            body.kind,
            body.reference,
            body.action,
        )
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, "Reference candidate not found") from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.websocket("/sessions/{session_id}/events")
async def event_socket(
    websocket: WebSocket,
    session_id: UUID,
    role: str = Query(default="audience", pattern="^(moderator|audience|output)$"),
    after_seq: int = Query(default=0, ge=0),
    token: str | None = Query(default=None),
) -> None:
    try:
        socket_session = live_runtime.store.session(session_id)
    except KeyError:
        await websocket.accept()
        await websocket.close(code=4404)
        return
    if role == "moderator":
        allowed = live_auth.websocket_admin(websocket)
    elif role == "output":
        allowed = live_auth.output_allowed(token, session_id, socket_session.output_token_version)
    else:
        allowed = live_auth.audience_allowed(token, session_id)
    if not allowed:
        # Complete the WebSocket handshake so browsers receive the private
        # close code. A rejected HTTP upgrade is exposed only as code 1006,
        # which made expired audience pages reconnect forever.
        await websocket.accept()
        await websocket.close(code=4401)
        return
    await websocket.accept()
    subscription = live_runtime.broker.subscribe(session_id, role)
    delivered_seq = after_seq
    observed_drops = 0
    disconnect_task: asyncio.Task | None = None
    event_task: asyncio.Task | None = None
    output_types = {"caption.published", "caption.updated", "segments.discarded", "session.ended", "session.output_settings_changed"}

    def wire_event(event):
        data = event.model_dump(mode="json")
        if role != "moderator" and isinstance(data["payload"].get("session"), dict):
            allowed = set(_public_output_session(socket_session))
            data["payload"]["session"] = {key: value for key, value in data["payload"]["session"].items() if key in allowed}
        return data

    async def replay_through(watermark: int) -> None:
        nonlocal delivered_seq
        while delivered_seq < watermark:
            page = live_runtime.store.events_after(
                session_id,
                delivered_seq,
                audience_only=role != "moderator",
                through_seq=watermark,
                limit=500,
            )
            if not page:
                # Moderator-only events legitimately leave holes in an
                # audience cursor. Advance to the watermark without inventing
                # contiguous public sequence numbers.
                delivered_seq = watermark
                return
            for event in page:
                if event.seq <= delivered_seq:
                    continue
                if role != "output" or event.type in output_types:
                    await websocket.send_json(wire_event(event))
                delivered_seq = event.seq
            if len(page) < 500:
                delivered_seq = max(delivered_seq, watermark)
                return

    async def send_snapshot(watermark: int) -> None:
        nonlocal delivered_seq
        session = live_runtime.store.session(session_id)
        segments = live_runtime.store.segments(
            session_id,
            published_only=role != "moderator",
        )
        await websocket.send_json(
            {
                "type": "stream.snapshot",
                "session_id": str(session_id),
                "seq": watermark,
                "segment_id": None,
                "revision": None,
                "occurred_at": datetime.now(timezone.utc).isoformat(),
                "payload": {
                    "session": session.model_dump(mode="json") if role == "moderator" else _public_output_session(session),
                    "segments": [
                        segment.model_dump(mode="json") for segment in segments
                    ] if role != "output" else [],
                    "outputs": [output.model_dump(mode="json") for output in live_runtime.pipeline.outputs.published(session_id)],
                    "live_draft": (
                        live_runtime.pipeline._draft_payload(
                            live_runtime.store.live_draft(session_id)
                        )
                        if role == "moderator"
                        else None
                    ),
                    "reset_seq": watermark,
                },
            }
        )
        delivered_seq = watermark

    try:
        retained_min, replay_watermark = live_runtime.store.event_window(session_id)
        if retained_min is not None and after_seq < retained_min - 1:
            await send_snapshot(replay_watermark)
        else:
            await replay_through(replay_watermark)
            if after_seq == 0:
                await send_snapshot(replay_watermark)
        disconnect_task = asyncio.create_task(websocket.receive())
        while True:
            if role == "output" and not live_auth.output_allowed(token, session_id, live_runtime.store.session(session_id).output_token_version):
                await websocket.close(code=4401)
                break
            if subscription.dropped_events > observed_drops:
                observed_drops = subscription.dropped_events
                _minimum, catchup_watermark = live_runtime.store.event_window(
                    session_id
                )
                await websocket.send_json(
                    {
                        "type": "stream.resync",
                        "session_id": str(session_id),
                        "seq": delivered_seq,
                        "segment_id": None,
                        "revision": None,
                        "occurred_at": datetime.now(timezone.utc).isoformat(),
                        "payload": {"through_seq": catchup_watermark},
                    }
                )
                await replay_through(catchup_watermark)
            event_task = asyncio.create_task(subscription.queue.get())
            done, _pending = await asyncio.wait(
                {disconnect_task, event_task},
                timeout=20,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnect_task in done:
                event_task.cancel()
                break
            if event_task in done:
                event = event_task.result()
                if subscription.dropped_events > observed_drops:
                    observed_drops = subscription.dropped_events
                    _minimum, catchup_watermark = live_runtime.store.event_window(
                        session_id
                    )
                    await websocket.send_json(
                        {
                            "type": "stream.resync",
                            "session_id": str(session_id),
                            "seq": delivered_seq,
                            "segment_id": None,
                            "revision": None,
                            "occurred_at": datetime.now(timezone.utc).isoformat(),
                            "payload": {"through_seq": catchup_watermark},
                        }
                    )
                    await replay_through(catchup_watermark)
                    continue
                if event.seq > delivered_seq:
                    if role != "output" or event.type in output_types:
                        await websocket.send_json(wire_event(event))
                    delivered_seq = event.seq
            else:
                event_task.cancel()
                await websocket.send_json(
                    {
                        "type": "heartbeat",
                        "session_id": str(session_id),
                        "seq": delivered_seq,
                        "segment_id": None,
                        "revision": None,
                        "occurred_at": datetime.now(timezone.utc).isoformat(),
                        "payload": {"dropped_events": subscription.dropped_events},
                    }
                )
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        for task in (disconnect_task, event_task):
            if task is not None and not task.done():
                task.cancel()
        live_runtime.broker.unsubscribe(subscription)


@router.post("/sessions/{session_id}/recover", status_code=202, dependencies=[Depends(live_auth.require_admin)])
async def recover_capture(session_id: UUID):
    try:
        await live_runtime.recover_capture(session_id)
        return {"recovering": True}
    except KeyError as exc:
        raise HTTPException(404, "Session not found") from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.websocket("/sessions/{session_id}/audio")
async def audio_socket(
    websocket: WebSocket,
    session_id: UUID,
    capture_id: str = Query(default="legacy", min_length=1, max_length=80),
    owner: str = Query(default="This device", min_length=1, max_length=80),
    takeover: bool = Query(default=False),
) -> None:
    if not live_auth.websocket_admin(websocket):
        await websocket.close(code=4401)
        return
    try:
        session = live_runtime.store.session(session_id)
    except KeyError:
        await websocket.close(code=4404)
        return
    if session.status in {"ending", "ended"}:
        await websocket.close(code=4409)
        return
    await websocket.accept()
    try:
        stream = await live_runtime.open_audio(
            session,
            capture_id,
            owner,
            takeover=takeover,
        )
    except CaptureConflict as exc:
        await websocket.send_json(
            {
                "type": "error",
                "code": "capture_in_use",
                "detail": str(exc),
                "owner": exc.owner_label,
            }
        )
        await websocket.close(code=4409)
        return
    except RuntimeError as exc:
        await websocket.send_json({"type": "error", "detail": str(exc)})
        await websocket.close(code=4409)
        return
    connection_generation = getattr(stream, "connection_generation", 0)
    await websocket.send_json(
        {
            "type": "capture.ready",
            "session_id": str(session_id),
            "seq": stream.last_seq or 0,
            "segment_id": None,
            "revision": None,
            "occurred_at": datetime.now(timezone.utc).isoformat(),
            "payload": {
                "owner": owner,
                "audio_sample_cursor": round(stream.timeline_end_seconds * 16000),
                "last_accepted_audio_seq": (
                    stream.last_seq if stream.last_seq is not None else -1
                ),
            },
        }
    )
    if session.status == "preflight":
        live_runtime.store.set_session_status(session_id, "live")
    stream_closed = False
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            packet = message.get("bytes")
            if message.get("text") == "stop":
                await live_runtime.close_audio(
                    session_id,
                    capture_id,
                    stopped=True,
                    connection_generation=connection_generation,
                )
                stream_closed = True
                await websocket.send_json(
                    {
                        "type": "audio.stopped",
                        "session_id": str(session_id),
                        "seq": stream.last_seq or 0,
                        "segment_id": None,
                        "revision": None,
                        "occurred_at": datetime.now(timezone.utc).isoformat(),
                        "payload": {},
                    }
                )
                break
            if packet is None:
                continue
            if not live_runtime.owns_audio(
                session_id,
                capture_id,
                stream,
                connection_generation,
            ):
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "capture_replaced",
                        "detail": "Audio capture moved to another device",
                    }
                )
                await websocket.close(code=4409)
                break
            if len(packet) < 15:
                await websocket.send_json(
                    {"type": "error", "detail": "Audio packet is too short"}
                )
                continue
            seq, timestamp_ms, flags = struct.unpack_from("<IdB", packet, 0)
            pcm = packet[13:]
            if not pcm or len(pcm) % 2 or len(pcm) > 6_400:
                await websocket.send_json(
                    {"type": "error", "detail": "Invalid PCM16 payload"}
                )
                continue
            try:
                accepted_seq = await stream.push(
                    seq,
                    pcm,
                    packet_start_sample=(
                        max(0, round(timestamp_ms * 16))
                        if flags & 4
                        else None
                    ),
                )
            except RuntimeError as exc:
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "capture_replaced",
                        "detail": str(exc),
                    }
                )
                await websocket.close(code=4409)
                break
            if accepted_seq is None:
                accepted_seq = seq
            if seq % 50 == 0 and hasattr(stream, "timeline_end_seconds"):
                live_runtime.store.set_audio_sample_cursor(
                    session_id,
                    round(stream.timeline_end_seconds * 16_000),
                )
            if seq % 5 == 0 or flags & 1 or accepted_seq != seq:
                await websocket.send_json(
                    {
                        "type": "audio.ack",
                        "session_id": str(session_id),
                        "seq": seq,
                        "segment_id": None,
                        "revision": None,
                        "occurred_at": datetime.now(timezone.utc).isoformat(),
                        "payload": {
                            "audio_seq": accepted_seq,
                            "timestamp_ms": timestamp_ms,
                            "buffered_seconds": stream.buffered_seconds,
                        },
                    }
                )
    except WebSocketDisconnect:
        pass
    finally:
        if not stream_closed:
            await live_runtime.close_audio(
                session_id,
                capture_id,
                stopped=False,
                connection_generation=connection_generation,
            )
