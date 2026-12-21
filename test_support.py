"""Isolated legacy route tests. Production always installs the session guard."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
import threading
import jobs
import main


@asynccontextmanager
async def worker(app):
    if jobs.DATA.resolve()==(jobs.ROOT/"data").resolve():
        raise RuntimeError("Use a disposable job directory")
    stop=threading.Event()
    thread=threading.Thread(target=jobs.work,args=(stop,),daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


test_api=FastAPI(lifespan=worker)
test_api.include_router(main.tools)
test_api.include_router(main.circuits.router)
