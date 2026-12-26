"""Serve the built frontend and API together on loopback."""
import uvicorn
from collections import deque
from time import monotonic
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import jobs
import main

site=FastAPI(lifespan=main.lifespan, docs_url=None, redoc_url=None, openapi_url=None)
public_posts = deque()


@site.middleware("http")
async def public_link(request, call_next):
    host = request.url.hostname or ""
    if host in {"localhost", "127.0.0.1", "::1"} and "cf-ray" not in request.headers:
        return await call_next(request)
    if not host.endswith(".trycloudflare.com"):
        return JSONResponse({"detail": "Unknown host."}, 403)
    if request.url.scheme != "https":
        from fastapi.responses import RedirectResponse
        return RedirectResponse(request.url.replace(scheme="https"), status_code=308)
    request.state.quick_tunnel = True
    if request.url.path in {"/api/docs", "/api/redoc", "/api/openapi.json"}:
        return JSONResponse({"detail": "Not found."}, 404)
    if request.method == "POST" and not request.url.path.startswith("/api/auth/"):
        now = monotonic()
        while public_posts and public_posts[0] <= now - 60:
            public_posts.popleft()
        if len(public_posts) >= 60:
            return JSONResponse({"detail": "Busy. Try again in a minute."}, 429)
        public_posts.append(now)
    response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    return response


site.mount("/api",main.app)
site.mount("/",StaticFiles(directory=jobs.ROOT.parent/"frontend"/"dist",html=True))

if __name__=="__main__":
    uvicorn.run(site, host="127.0.0.1",port=5175,access_log=False)
