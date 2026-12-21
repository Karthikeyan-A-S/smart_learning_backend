"""Serve the built frontend and API together on loopback."""
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

import jobs
import main

site=FastAPI(lifespan=main.lifespan, docs_url=None, redoc_url=None, openapi_url=None)
site.mount("/api",main.app)
site.mount("/",StaticFiles(directory=jobs.ROOT.parent/"frontend"/"dist",html=True))

if __name__=="__main__":
    uvicorn.run(site, host="127.0.0.1",port=5175,access_log=False)
