import os
from collections import OrderedDict, deque
from hashlib import sha256
from time import monotonic

from starlette.responses import JSONResponse


class RequestLimits:
    """Shared fixed-window auth throttling, or bounded per-process local fallback."""

    def __init__(self, app):
        self.app = app
        self.history = OrderedDict()
        self.redis = None
        if url := os.environ.get("RATE_LIMIT_REDIS_URL"):
            from redis.asyncio import Redis

            self.redis = Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)

    async def allowed(self, peer):
        if self.redis is not None:
            key = "forge:auth:" + sha256(peer.encode()).hexdigest()
            return (
                await self.redis.eval(
                    "local n=redis.call('INCR',KEYS[1]); if n==1 then redis.call('EXPIRE',KEYS[1],60) end; return n",
                    1,
                    key,
                )
                <= 20
            )
        now = monotonic()
        events = self.history.setdefault(peer, deque())
        self.history.move_to_end(peer)
        if len(self.history) > 10000:
            self.history.popitem(last=False)
        while events and events[0] <= now - 60:
            events.popleft()
        if len(events) >= 20:
            return False
        events.append(now)
        return True

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        original_send = send

        async def safe_send(message):
            if message["type"] == "http.response.start":
                headers = message.setdefault("headers", [])
                headers.extend(
                    [
                        (b"cache-control", b"no-store"),
                        (b"x-frame-options", b"DENY"),
                        (b"referrer-policy", b"no-referrer"),
                    ]
                )
                if not any(k == b"x-content-type-options" for k, _ in headers):
                    headers.append((b"x-content-type-options", b"nosniff"))
            await original_send(message)

        send = safe_send
        if scope["method"] != "POST":
            return await self.app(scope, receive, send)
        if dict(scope["headers"]).get(b"sec-fetch-site") == b"cross-site":
            return await JSONResponse({"detail": "Cross-site submission denied"}, 403)(
                scope, receive, send
            )
        path = scope["path"]
        if path.startswith(("/api/auth/", "/api/auth-local/", "/api/account/")):
            from redis.exceptions import RedisError

            try:
                allowed = await self.allowed((scope.get("client") or ("unknown",))[0])
            except RedisError:
                return await JSONResponse({"detail": "Rate limiter unavailable"}, 503)(
                    scope, receive, send
                )
            if not allowed:
                return await JSONResponse(
                    {"detail": "Too many attempts. Retry in a minute."},
                    429,
                    headers={"Retry-After": "60"},
                )(scope, receive, send)
        limit = (
            11 * 1024**2
            if path.endswith("/files")
            else (1024**2 if path.endswith("predict") else 16384)
        )
        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if len(body) + len(message["body"]) > limit:
                return await JSONResponse({"detail": "Request too large"}, 413)(
                    scope, receive, send
                )
            body.extend(message["body"])
            if not message.get("more_body"):
                break
        delivered = False

        async def replay():
            nonlocal delivered
            if delivered:
                return await receive()
            delivered = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay, send)
