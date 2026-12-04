"""
POST /chat

Design choice: when request.stream is True, this returns a StreamingResponse
(text/event-stream) instead of the ChatResponse model -- FastAPI allows a
route to return different response types at runtime, but that means we
can't declare response_model=ChatResponse on the decorator (it would only
describe the non-streaming branch). This is a deliberate tradeoff: slightly
less complete OpenAPI docs in exchange for one endpoint serving both modes,
which matches how the frontend actually wants to call it (one form, a
toggle). The X-Session-Id response header lets the streaming client learn
the session_id without waiting for the final metadata event.

Langfuse v3 migration
─────────────────────
SDK 2.x used lf.trace() / trace.span() / trace.score() which posted to the
now-removed POST /api/public/ingestion endpoint (shut down 2026-11-19).
SDK 3.x uses OpenTelemetry via POST /api/public/otel/v1/traces.

v3 trace lifecycle:
  root = lf.start_span(trace_context=TraceContext(trace_id=lf.create_trace_id()), ...)
  child_span = root.start_span(name=...)   # child.update(...) then child.end()
  gen = root.start_generation(name=...)    # gen.update(...) then gen.end()
  root.score_trace(name=..., value=...)    # attaches a score to the trace
  root.update_trace(session_id=..., ...)   # update trace-level fields
  root.update(output=...)                  # update this span's output
  root.end()                               # close the root span
  lf.flush()                               # send buffered events
"""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from langfuse.types import TraceContext

from app.api.dependencies import get_chat_service
from app.core.langfuse_client import get_langfuse
from app.models.schemas import ChatRequest, ChatResponse
from app.services.chat.chat_service import ChatService

router = APIRouter()


@router.post("/chat")
async def chat(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
):
    lf = get_langfuse()

    # Build a root span that acts as the trace entry in Langfuse v3.
    # All child spans/generations created from this object share the same
    # trace_id and appear nested under it in the Langfuse UI.
    root_trace = None
    if lf:
        trace_id = lf.create_trace_id()
        root_trace = lf.start_span(
            trace_context=TraceContext(trace_id=trace_id),
            name="chat-turn",
            input=request.message,
            metadata={"stream": request.stream},
        )
        if request.session_id:
            root_trace.update_trace(session_id=request.session_id)

    if request.stream:
        session_id, token_stream = await chat_service.handle_message_stream(
            request.session_id, request.message, trace=root_trace
        )
        # For streaming, root_trace is ended inside generate_stream once
        # the final metadata chunk is emitted.
        return StreamingResponse(
            token_stream,
            media_type="text/event-stream",
            headers={"X-Session-Id": session_id},
        )

    response: ChatResponse = await chat_service.handle_message(
        request.session_id, request.message, trace=root_trace
    )
    if root_trace and lf:
        root_trace.update(output=response.answer)
        root_trace.end()
        try:
            lf.flush()
        except Exception:
            pass
    return response
