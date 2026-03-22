"""
CosyVoice3 TTS WebSocket Server

Production-grade server:
  - Triton gRPC connection pool (N clients, round-robin, auto-reconnect)
  - Concurrency control via asyncio.Semaphore
  - CPU-bound text processing offloaded to ThreadPoolExecutor
  - FastAPI lifespan for graceful startup / shutdown
  - Prometheus metrics
  - Real health check against Triton
"""

import asyncio
import base64
import contextlib
import itertools
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import AsyncGenerator, Optional

import numpy as np
import torch
import tritonclient.grpc as grpcclient
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from prometheus_client import (
    Counter, Histogram, Gauge,
    generate_latest, CONTENT_TYPE_LATEST,
)
from starlette.responses import Response
from tritonclient.utils import InferenceServerException

from models import SessionParams, SessionStats
from utils import (
    logger, TARGET_SR, accentizer,
    split_into_sentences, apply_time_stretch, resample_audio,
    prepare_triton_inputs, load_voices 
)

# ─── Configuration ───────────────────────────────────────────────────────────

TRITON_URL = os.getenv("TRITON_URL", "localhost:18001")
MODEL_NAME = os.getenv("MODEL_NAME", "cosyvoice3")
POOL_SIZE = int(os.getenv("TRITON_POOL_SIZE", "8"))
MAX_CONCURRENT = int(os.getenv("MAX_CONCURRENT_INFER", "16"))
INFER_TIMEOUT_S = int(os.getenv("INFER_TIMEOUT_S", "30"))
TEXT_WORKERS = int(os.getenv("TEXT_WORKERS", "8"))

_text_executor = ThreadPoolExecutor(
    max_workers=TEXT_WORKERS, thread_name_prefix="txt-proc"
)

# ─── Triton Connection Pool ─────────────────────────────────────────────────

class TritonPool:
    """
    Pool of Triton gRPC streaming clients with request-level routing.

    One gRPC bidirectional stream can multiplex many inference requests
    identified by request_id.  The pool distributes submissions across
    N clients via round-robin and limits total concurrency with a semaphore.
    """

    def __init__(self, url: str, pool_size: int, max_concurrent: int):
        self._url = url
        self._pool_size = pool_size
        self._max_concurrent = max_concurrent
        self._clients: list = []
        self._registry: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._counter = itertools.count()
        self._semaphore: Optional[asyncio.Semaphore] = None

    # ── Lifecycle ────────────────────────────────────────────────────────────

    async def start(self):
        self._semaphore = asyncio.Semaphore(self._max_concurrent)
        for _ in range(self._pool_size):
            self._create_client()
        logger.info(
            "Triton pool started: url=%s, clients=%d, max_concurrent=%d",
            self._url, self._pool_size, self._max_concurrent,
        )

    async def stop(self):
        for client in self._clients:
            try:
                client.stop_stream()
            except Exception:
                pass
        self._clients.clear()
        self._registry.clear()
        logger.info("Triton pool stopped")

    def _create_client(self):
        client = grpcclient.InferenceServerClient(url=self._url, verbose=False)
        client.start_stream(callback=self._on_response)
        self._clients.append(client)

    def _reconnect(self, idx: int):
        try:
            self._clients[idx].stop_stream()
        except Exception:
            pass
        client = grpcclient.InferenceServerClient(url=self._url, verbose=False)
        client.start_stream(callback=self._on_response)
        self._clients[idx] = client
        logger.warning("Triton client #%d reconnected", idx)

    # ── Callback (gRPC thread → asyncio event loop) ─────────────────────────

    def _on_response(self, result, error):
        """Called from gRPC background thread for every Triton response."""
        rid = None
        if result:
            try:
                rid = result.get_response().id
            except Exception:
                return
        if rid:
            entry = self._registry.get(rid)
            if entry:
                loop, queue = entry
                loop.call_soon_threadsafe(queue.put_nowait, (result, error))
        elif error:
            logger.error("Triton stream-level error (no request_id): %s", error)

    # ── Inference API ────────────────────────────────────────────────────────

    @contextlib.asynccontextmanager
    async def inference(self, request_id: str):
        """
        Async context manager that:
          1. Acquires a concurrency slot (semaphore)
          2. Registers a result queue for this request_id
          3. Yields the queue for the caller to consume
          4. Cleans up on exit (releases slot, unregisters)
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        self._registry[request_id] = (loop, queue)
        await self._semaphore.acquire()
        try:
            yield queue
        finally:
            self._semaphore.release()
            self._registry.pop(request_id, None)

    def submit(self, model: str, inputs, outputs, request_id: str):
        """Submit inference to Triton via round-robin client selection."""
        idx = next(self._counter) % self._pool_size
        try:
            self._clients[idx].async_stream_infer(
                model, inputs, request_id=request_id,
                outputs=outputs, enable_empty_final_response=True,
            )
        except InferenceServerException as exc:
            if "stream is no longer in valid state" in str(exc).lower():
                logger.warning("Client #%d stream invalid, reconnecting", idx)
                self._reconnect(idx)
                self._clients[idx].async_stream_infer(
                    model, inputs, request_id=request_id,
                    outputs=outputs, enable_empty_final_response=True,
                )
            else:
                raise

    async def is_healthy(self) -> bool:
        if not self._clients:
            return False
        try:
            return await asyncio.to_thread(self._clients[0].is_server_ready)
        except Exception:
            return False


triton_pool = TritonPool(TRITON_URL, POOL_SIZE, MAX_CONCURRENT)


# ─── Prometheus Metrics ──────────────────────────────────────────────────────

requests_total = Counter(
    "tts_requests_total", "Total TTS requests",
    ["voice_id", "status"],
)
audio_chunks_total = Counter(
    "tts_audio_chunks_total", "Audio chunks sent",
    ["voice_id"],
)
errors_total = Counter(
    "tts_errors_total", "Errors by type",
    ["voice_id", "error_type"],
)
ws_connections_total = Counter(
    "tts_websocket_connections_total", "Total WS connections",
    ["voice_id"],
)
request_duration_seconds = Histogram(
    "tts_request_duration_seconds", "End-to-end request duration",
    ["voice_id"],
    buckets=[0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0],
)
ttft_seconds = Histogram(
    "tts_ttft_seconds",
    "Time from inference start to first non-empty audio chunk (PCM)",
    ["voice_id"],
    buckets=[0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0],
)
second_audio_chunk_seconds = Histogram(
    "tts_second_audio_chunk_seconds",
    "Time from inference start to second audio chunk (streaming cadence / generation keeping up)",
    ["voice_id"],
    buckets=[0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
)
text_processing_seconds = Histogram(
    "tts_text_processing_seconds", "RUAccent processing time",
    ["voice_id"],
    buckets=[0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5],
)
inference_duration_seconds = Histogram(
    "tts_inference_duration_seconds", "Triton inference duration",
    ["voice_id"],
    buckets=[0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0],
)
active_sessions = Gauge(
    "tts_active_sessions", "Active WebSocket sessions",
    ["voice_id"],
)
text_length_chars = Histogram(
    "tts_text_length_chars", "Input text length in characters",
    ["voice_id"],
    buckets=[10, 50, 100, 200, 500, 1000, 2000],
)
concurrent_inferences = Gauge(
    "tts_concurrent_inferences", "Currently running Triton inferences",
)


# ─── App Lifecycle ───────────────────────────────────────────────────────────

@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    load_voices()
    await triton_pool.start()
    logger.info("Server ready")
    yield
    await triton_pool.stop()
    _text_executor.shutdown(wait=False)
    logger.info("Server stopped")


app = FastAPI(lifespan=lifespan)


# ─── Audio Processing ────────────────────────────────────────────────────────

def _process_audio_chunk(raw: np.ndarray, speed: float) -> np.ndarray:
    """Resample, apply speed change, convert to int16 PCM."""
    audio_t = resample_audio(torch.from_numpy(raw).float())
    audio = audio_t.numpy()
    if speed != 1.0:
        audio = apply_time_stretch(audio, TARGET_SR, speed)
    return (np.clip(audio, -1, 1) * 32767).astype(np.int16)


# ─── Core Inference Generator ────────────────────────────────────────────────

async def run_inference(
    text: str,
    voice_id: str,
    gen_params: dict,
) -> AsyncGenerator[np.ndarray, None]:
    """
    Async generator: processes text → sends to Triton → yields int16 PCM chunks.

    Handles:
      - CPU-bound text processing in thread pool
      - Triton concurrency slot acquisition
      - Auto-cleanup on consumer disconnect (GeneratorExit)
    """
    loop = asyncio.get_running_loop()
    speed = gen_params.get("speed", 1.0)

    # 1. Text processing (CPU-bound → thread pool)
    t0 = loop.time()
    processed = await loop.run_in_executor(
        _text_executor, accentizer.process_all, text
    )
    logger.info(f"Processed text: {processed}")
    
    # processed = text
    proc_ms = (loop.time() - t0) * 1000
    text_processing_seconds.labels(voice_id=voice_id).observe(proc_ms / 1000)
    text_length_chars.labels(voice_id=voice_id).observe(len(text))

    # 2. Prepare Triton request
    inputs, outputs = prepare_triton_inputs(grpcclient, processed, gen_params, voice_id)
    rid = f"{voice_id}_{uuid.uuid4()}"

    # 3. Run inference with concurrency control
    concurrent_inferences.inc()
    try:
        async with triton_pool.inference(rid) as queue:
            triton_pool.submit(MODEL_NAME, inputs, outputs, rid)

            t_infer = loop.time()
            n_chunks = 0

            while True:
                try:
                    result, error = await asyncio.wait_for(
                        queue.get(), timeout=INFER_TIMEOUT_S
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "[%s] Inference timeout (%ds), rid=%s",
                        voice_id, INFER_TIMEOUT_S, rid[:16],
                    )
                    raise

                if error:
                    raise RuntimeError(f"Triton inference error: {error}")
                if result is None:
                    continue

                # Extract and yield audio; latency metrics on actual PCM chunks
                waveform = result.as_numpy("waveform")
                if waveform is not None and waveform.size > 0:
                    pcm = _process_audio_chunk(waveform.reshape(-1), speed)
                    if pcm.size > 0:
                        n_chunks += 1
                        elapsed_s = loop.time() - t_infer
                        elapsed_ms = elapsed_s * 1000
                        if n_chunks == 1:
                            ttft_seconds.labels(voice_id=voice_id).observe(elapsed_s)
                            logger.info(
                                "[%s] first_audio_chunk_ms=%0.f text_proc=%0.fms rid=%s",
                                voice_id, elapsed_ms, proc_ms, rid[:16],
                            )
                        elif n_chunks == 2:
                            second_audio_chunk_seconds.labels(
                                voice_id=voice_id
                            ).observe(elapsed_s)
                            logger.info(
                                "[%s] second_audio_chunk_ms=%0.f rid=%s",
                                voice_id, elapsed_ms, rid[:16],
                            )
                        yield pcm

                # Check for stream completion
                resp = result.get_response()
                final = resp.parameters.get("triton_final_response")
                if final and final.bool_param:
                    dur_ms = (loop.time() - t_infer) * 1000
                    inference_duration_seconds.labels(
                        voice_id=voice_id
                    ).observe(dur_ms / 1000)
                    logger.info(
                        "[%s] Inference done: %d chunks, %0.fms, rid=%s",
                        voice_id, n_chunks, dur_ms, rid[:16],
                    )
                    break
    finally:
        concurrent_inferences.dec()


# ─── Helpers ─────────────────────────────────────────────────────────────────

async def _safe_send(ws: WebSocket, data: dict) -> bool:
    """Send JSON to WebSocket, return False if connection is dead."""
    try:
        if ws.client_state.name != "CONNECTED":
            return False
        await ws.send_json(data)
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False
    except Exception as exc:
        logger.warning("WebSocket send error: %s", exc)
        return False


async def _safe_close(ws: WebSocket, code: int = 1000, reason: str = ""):
    """Send a proper WebSocket close frame. Silently ignores failures."""
    try:
        if ws.client_state.name == "CONNECTED":
            await ws.close(code=code, reason=reason)
    except Exception:
        pass


async def _stream_sentence(
    ws: WebSocket,
    text: str,
    voice_id: str,
    gen_params: dict,
    stats: SessionStats,
):
    """Run inference for one sentence, stream audio chunks to the client."""
    if not text.strip():
        return

    stats.requests_count += 1
    stats.total_text_length += len(text)
    t0 = asyncio.get_running_loop().time()

    try:
        async for pcm in run_inference(text, voice_id, gen_params):
            b64 = base64.b64encode(pcm.tobytes()).decode()
            if not await _safe_send(ws, {"audio": b64, "isFinal": False}):
                logger.info("[%s] Client disconnected mid-stream", voice_id)
                return
            stats.audio_chunks_sent += 1
            audio_chunks_total.labels(voice_id=voice_id).inc()

        requests_total.labels(voice_id=voice_id, status="success").inc()
        request_duration_seconds.labels(voice_id=voice_id).observe(
            asyncio.get_running_loop().time() - t0
        )
    except asyncio.TimeoutError:
        stats.errors_count += 1
        errors_total.labels(voice_id=voice_id, error_type="timeout").inc()
        requests_total.labels(voice_id=voice_id, status="error").inc()
    except Exception as exc:
        logger.error("[%s] Sentence error: %s", voice_id, exc, exc_info=True)
        stats.errors_count += 1
        errors_total.labels(voice_id=voice_id, error_type="inference").inc()
        requests_total.labels(voice_id=voice_id, status="error").inc()


def _json_error(msg: str, status: int) -> Response:
    return Response(
        content=json.dumps({"error": msg}),
        status_code=status,
        media_type="application/json",
    )


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


# ─── Endpoints: Health & Metrics ─────────────────────────────────────────────

@app.get("/health")
async def health():
    triton_ok = await triton_pool.is_healthy()
    status = "healthy" if triton_ok else "degraded"
    return Response(
        content=json.dumps({
            "status": status,
            "triton": triton_ok,
            "service": "cosyvoice-websocket",
        }),
        status_code=200 if triton_ok else 503,
        media_type="application/json",
    )


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ─── Endpoint: HTTP POST (synchronous generation) ───────────────────────────

@app.post("/v1/text-to-speech/generate")
async def http_generate(request: Request):
    """
    HTTP endpoint for complete audio generation.

    Request:
        {"text": "...", "voice_id": "anastasia", "speed": 1.0,
         "topP": 0.8, "topK": 50, "temperature": 1.0}

    Response:
        {"audio": "<base64 PCM16>", "format": "pcm_int16",
         "sample_rate": 22050, "channels": 1, "samples": N,
         "duration": 5.6, "voice_id": "anastasia"}
    """
    try:
        body = await request.json()
    except Exception:
        return _json_error("Invalid JSON", 400)

    text = body.get("text", "").strip()
    voice_id = body.get("voice_id", "anastasia")

    if not text:
        return _json_error("Text is required", 400)

    gen_params = {
        "speed": _clamp(float(body.get("speed", 1.0)), 0.5, 3.0),
        "top_p": _clamp(float(body.get("topP", 0.8)), 0.01, 1.0),
        "top_k": max(1, min(100, int(body.get("topK", 50)))),
        "temperature": _clamp(float(body.get("temperature", 1.0)), 0.01, 2.0),
        "repetition_penalty": _clamp(
            float(body.get("repetitionPenalty", 1.5)), 0.5, 2.0,
        ),
    }

    logger.info("[%s] HTTP generate: %d chars", voice_id, len(text))

    try:
        chunks: list[np.ndarray] = []
        async for pcm in run_inference(text, voice_id, gen_params):
            chunks.append(pcm)

        if not chunks:
            return _json_error("No audio generated", 500)

        full_audio = np.concatenate(chunks)
        duration = len(full_audio) / TARGET_SR

        requests_total.labels(voice_id=voice_id, status="success").inc()
        text_length_chars.labels(voice_id=voice_id).observe(len(text))

        return Response(
            content=json.dumps({
                "audio": base64.b64encode(full_audio.tobytes()).decode(),
                "format": "pcm_int16",
                "sample_rate": TARGET_SR,
                "channels": 1,
                "samples": len(full_audio),
                "duration": round(duration, 3),
                "voice_id": voice_id,
            }),
            media_type="application/json",
        )
    except asyncio.TimeoutError:
        errors_total.labels(voice_id=voice_id, error_type="timeout").inc()
        requests_total.labels(voice_id=voice_id, status="error").inc()
        return _json_error("Inference timeout", 504)
    except Exception as exc:
        logger.error("[%s] HTTP error: %s", voice_id, exc, exc_info=True)
        requests_total.labels(voice_id=voice_id, status="error").inc()
        return _json_error(str(exc), 500)


# ─── Endpoint: WebSocket streaming ──────────────────────────────────────────

@app.websocket("/v1/text-to-speech/stream-input")
async def ws_stream_default(websocket: WebSocket):
    """Default streaming endpoint (voice_id=anastasia)."""
    await ws_stream(websocket, voice_id="anastasia")


@app.websocket("/v1/text-to-speech/{voice_id}/stream-input")
async def ws_stream(websocket: WebSocket, voice_id: str):
    """
    Streaming TTS endpoint.

    Client sends JSON messages with incremental text:
        {"text": "Hello ", "semantic_split": true}
        {"text": "world!", "flush": true}
        {"text": ""}  ← end-of-stream

    Server responds with audio chunks:
        {"audio": "<base64 PCM16>", "isFinal": false}
        ...
        {"isFinal": true}
    """
    await websocket.accept()

    session_params = SessionParams(websocket, voice_id)
    session_stats = SessionStats(voice_id)

    ws_connections_total.labels(voice_id=voice_id).inc()
    active_sessions.labels(voice_id=voice_id).inc()
    logger.info("[%s] Session started", voice_id)

    try:
        buf = ""
        sent_start: Optional[float] = None
        is_first_chunk = True

        while True:
            try:
                raw = await websocket.receive_text()
            except (WebSocketDisconnect, RuntimeError):
                break

            msg = json.loads(raw)
            text = msg.get("text", "")
            flush = msg.get("flush", False)
            semantic_split = msg.get("semantic_split", True)

            # Dynamic voice switch
            new_voice = msg.get("speaker") or msg.get("voice_id")
            if new_voice:
                voice_id = str(new_voice)
                session_params.voice_id = voice_id
                session_stats.voice_id = voice_id

            buf += text
            if not sent_start and buf.strip():
                sent_start = asyncio.get_running_loop().time()

            gen_params = session_params.get_generation_params(msg)

            is_end_of_stream = flush or text == ""

            if semantic_split:
                sentences, buf = split_into_sentences(
                    buf, 
                    is_first_chunk=is_first_chunk, 
                    is_flush=is_end_of_stream
                )
                for sentence in sentences:
                    await _stream_sentence(
                        websocket, sentence, voice_id, gen_params, session_stats,
                    )
                    is_first_chunk = False  # Первый кусок отправлен, дальше ждем большие блоки
                    sent_start = (
                        asyncio.get_running_loop().time() if buf.strip() else None
                    )

            # Если пришел сигнал завершения (flush)
            if is_end_of_stream:
                # Если в буфере что-то осталось (например semantic_split был False)
                if buf.strip():
                    await _stream_sentence(
                        websocket, buf.strip(), voice_id, gen_params, session_stats,
                    )
                    buf = ""
                    sent_start = None

                await _safe_send(websocket, {"isFinal": True})

                if text == "":
                    break

    except WebSocketDisconnect:
        logger.info("[%s] Client disconnected", voice_id)
    except Exception as exc:
        logger.error("[%s] Session error: %s", voice_id, exc, exc_info=True)
        session_stats.errors_count += 1
    finally:
        await _safe_close(websocket, 1000, "stream complete")
        session_stats.log_summary()
        active_sessions.labels(voice_id=voice_id).dec()
        logger.info("[%s] Session closed", voice_id)


# ─── Endpoint: WebSocket offline (full audio response) ──────────────────────

@app.websocket("/v1/text-to-speech/offline-input")
async def ws_offline(websocket: WebSocket):
    """
    Offline endpoint: receives complete text, returns full audio at once.

    Client sends one message:
        {"text": "...", "voice_id": "anastasia", ...params}

    Server responds once:
        {"audio": "<base64>", "format": "pcm_int16", "sample_rate": ...,
         "samples": N, "duration": ..., "isFinal": true}
    """
    await websocket.accept()
    voice_id = "anastasia"

    try:
        raw = await websocket.receive_text()
        msg = json.loads(raw)

        text = msg.get("text", "").strip()
        voice_id = msg.get("voice_id") or msg.get("speaker") or voice_id

        if not text:
            await _safe_send(websocket, {"error": "Text is required", "isFinal": True})
            return

        session_params = SessionParams(websocket, voice_id)
        gen_params = session_params.get_generation_params(msg)

        logger.info("[%s] Offline: %d chars", voice_id, len(text))

        chunks: list[np.ndarray] = []
        async for pcm in run_inference(text, voice_id, gen_params):
            chunks.append(pcm)

        if not chunks:
            await _safe_send(
                websocket, {"error": "No audio generated", "isFinal": True}
            )
            return

        full_audio = np.concatenate(chunks)
        duration = len(full_audio) / TARGET_SR

        await _safe_send(websocket, {
            "audio": base64.b64encode(full_audio.tobytes()).decode(),
            "format": "pcm_int16",
            "sample_rate": TARGET_SR,
            "samples": len(full_audio),
            "duration": round(duration, 3),
            "isFinal": True,
        })

        requests_total.labels(voice_id=voice_id, status="success").inc()
        text_length_chars.labels(voice_id=voice_id).observe(len(text))
        logger.info("[%s] Offline done: %d samples (%.2fs)", voice_id, len(full_audio), duration)

    except WebSocketDisconnect:
        logger.info("[%s] Offline client disconnected", voice_id)
    except asyncio.TimeoutError:
        await _safe_send(websocket, {"error": "Inference timeout", "isFinal": True})
        errors_total.labels(voice_id=voice_id, error_type="timeout").inc()
        requests_total.labels(voice_id=voice_id, status="error").inc()
    except Exception as exc:
        logger.error("[%s] Offline error: %s", voice_id, exc, exc_info=True)
        await _safe_send(websocket, {"error": str(exc), "isFinal": True})
        requests_total.labels(voice_id=voice_id, status="error").inc()
    finally:
        await _safe_close(websocket, 1000, "offline complete")


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    try:
        import uvloop
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        logger.info("Using uvloop")
    except ImportError:
        pass

    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "60216"))

    logger.info("Starting CosyVoice3 TTS on %s:%d", HOST, PORT)
    logger.info("  WS stream:  ws://%s:%d/v1/text-to-speech/{voice_id}/stream-input", HOST, PORT)
    logger.info("  WS offline: ws://%s:%d/v1/text-to-speech/offline-input", HOST, PORT)
    logger.info("  HTTP POST:  http://%s:%d/v1/text-to-speech/generate", HOST, PORT)
    logger.info("  Metrics:    http://%s:%d/metrics", HOST, PORT)
    logger.info("  Health:     http://%s:%d/health", HOST, PORT)

    uvicorn.run(app, host=HOST, port=PORT, log_level="info", access_log=True)