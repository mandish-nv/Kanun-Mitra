"""Answer a chat question: refine + retrieve, then stream the LLM answer as events.

`answer_events` yields (event, data) tuples; the router renders them as SSE or collects them into
one JSON answer. Persistence: the user message is saved before generation starts (by the router);
the assistant message is saved here when the stream ends, including when the client disconnects
mid-answer (marked `interrupted`).
"""
import json
import logging
import time
import uuid
from typing import Any, Iterator, Optional

from kanun_mitra.config import settings
from kanun_mitra.db import session_scope
from kanun_mitra.llm.client import generate_stream
from kanun_mitra.rag import qa
from kanun_mitra.rag.graph import prepare_answer
from kanun_mitra.services import chat as chat_svc

_SOURCE_FIELDS = ("chunk", "page_number", "source_file", "legal_act_name", "score")


def serializable_sources(docs: Optional[list]) -> list[dict[str, Any]]:
    out = []
    for d in docs or []:
        item = {k: d.get(k) for k in _SOURCE_FIELDS}
        if item.get("score") is not None:
            item["score"] = float(item["score"])  # numpy floats from the re-ranker
        out.append(item)
    return out


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def answer_events(
    *,
    chat_id: uuid.UUID,
    user_id: uuid.UUID,
    question: str,
    history: list[dict],
    collection_name: str,
    organization_id: Optional[uuid.UUID],
    llm_provider: Optional[str],
) -> Iterator[tuple[str, Any]]:
    started = time.time()
    answer_parts: list[str] = []
    docs: list = []
    refined: list[str] = []
    timings: dict[str, Any] = {}
    provider: Optional[str] = None
    finished = False
    try:
        prepared = prepare_answer(question, history, collection_name, llm_provider, organization_id)
        refined, docs, timings = prepared.refined_queries, prepared.docs, dict(prepared.timings)
        yield "meta", {"refined_queries": refined}

        if prepared.prompt is None:
            answer_parts.append(prepared.message or "No matching content found in documents.")
            yield "token", answer_parts[-1]
        else:
            gen_start = time.time()
            try:
                stream = generate_stream(prepared.prompt, provider=llm_provider, **qa.answer_generation_kwargs())
                provider = stream.provider
            except Exception as e:
                logging.error(f"LLM generation failed: {e}")
                stream = None
                answer_parts.append(qa.GENERATION_ERROR_MESSAGE)
                yield "token", answer_parts[-1]
            if stream is not None:
                try:
                    for chunk in stream.chunks:
                        answer_parts.append(chunk)
                        yield "token", chunk
                except Exception as e:  # failed mid-answer: keep what we have, tell the client
                    logging.error(f"LLM stream broke mid-answer: {e}")
                    note = "\n\n_(The answer was interrupted by a model error. Please try again.)_"
                    answer_parts.append(note)
                    yield "error", {"detail": "The model stopped responding mid-answer."}
                    yield "token", note
            timings["generate_ms"] = (time.time() - gen_start) * 1000

        timings["total_ms"] = (time.time() - started) * 1000
        if provider:
            timings["llm_provider"] = provider
        sources = serializable_sources(docs)
        yield "sources", sources
        message_id = _save(chat_id, user_id, "".join(answer_parts), sources, refined, timings, provider)
        finished = True
        yield "done", {"message_id": message_id, "timings": timings, "llm_provider": provider,
                       "refined_queries": refined}
    except Exception:
        # The 200 + headers are already sent: report the failure in-band instead of cutting the stream.
        logging.exception("Answer stream failed")
        note = "Sorry, something went wrong while answering. Please try again."
        answer_parts.append(("\n\n" if answer_parts else "") + note)
        yield "error", {"detail": "The answer could not be completed."}
        yield "token", answer_parts[-1]
        timings["total_ms"] = (time.time() - started) * 1000
        message_id = _save(chat_id, user_id, "".join(answer_parts), serializable_sources(docs), refined,
                           {**timings, "failed": True}, provider)
        finished = True
        yield "done", {"message_id": message_id, "timings": timings, "llm_provider": provider,
                       "refined_queries": refined}
    finally:
        if not finished and answer_parts:
            # client went away (or an unexpected error): keep the partial answer in the history
            _save(chat_id, user_id, "".join(answer_parts), serializable_sources(docs), refined,
                  {**timings, "interrupted": True}, provider)


def _save(chat_id, user_id, content, sources, refined, timings, provider) -> Optional[int]:
    try:
        with session_scope() as session:
            return chat_svc.add_message(
                session, chat_id, user_id, "assistant", content, sources=sources,
                meta={"timings": timings, "refined_queries": refined, "llm_provider": provider},
            )
    except Exception as e:
        logging.error(f"Could not save the assistant message: {e}")
        return None


def history_for_prompt(session, chat_id: uuid.UUID, user_id: uuid.UUID) -> list[dict]:
    """The most recent messages used as conversation context (before the new question)."""
    msgs = chat_svc.get_messages(session, chat_id, user_id, last=max(settings.CHAT_HISTORY_TURNS, 0) or 1)
    return [{"role": m["role"], "content": m["content"]} for m in msgs]
