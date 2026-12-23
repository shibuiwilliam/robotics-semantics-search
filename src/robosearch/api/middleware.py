"""Pure-ASGI request-body size limit (413 ``body_too_large``).

Checks ``Content-Length`` up front and counts the bytes of chunked bodies as they are read, so a
client cannot bypass the limit by omitting the header (the 413 is sent as soon as the limit is
crossed; whatever the app answers afterwards is dropped). The limit applies to HTTP requests only.
``path_limits`` gives named paths their own limit instead (the media-query upload, which carries a
clip of up to tens of MiB); every other path keeps ``max_body_bytes``.
"""

from __future__ import annotations

from collections.abc import Mapping

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from robosearch.api.errors import problem_response

__all__ = ["BodyLimitMiddleware"]


class BodyLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        max_body_bytes: int,
        path_limits: Mapping[str, int] | None = None,
    ) -> None:
        self._app = app
        self._default_limit = max_body_bytes
        self._path_limits: dict[str, int] = dict(path_limits or {})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        limit = self._path_limits.get(str(scope.get("path", "")), self._default_limit)
        headers = {k: v for k, v in scope.get("headers", [])}
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                too_big = int(declared) > limit
            except ValueError:
                too_big = False  # a malformed header is the server's problem, not ours
            if too_big:
                await self._reject(scope, receive, send, limit)
                return

        received = 0
        rejected = False

        async def counting_receive() -> Message:
            # Reaching the limit answers 413 right here and then reports a disconnect to the app
            # (raising from ``receive`` would be swallowed by FastAPI's body parsing as a 400).
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request" and not rejected:
                received += len(message.get("body", b""))
                if received > limit:
                    rejected = True
                    await self._reject(scope, receive, send, limit)
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            if not rejected:  # the app's own answer (to a body we cut off) is dropped
                await send(message)

        await self._app(scope, counting_receive, guarded_send)

    @staticmethod
    async def _reject(scope: Scope, receive: Receive, send: Send, limit: int) -> None:
        response = problem_response(
            413,
            "body_too_large",
            f"the request body exceeds the limit of {limit} bytes",
        )
        await response(scope, receive, send)
