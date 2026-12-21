"""Exercise the production build against a disposable PostgreSQL schema."""
import os
import subprocess
import threading
import time
import uvicorn
import main
import jobs
from test_classroom import School


def verify():
    suite=School("test_access")
    try:
        suite.setUp()
        stop=threading.Event()
        worker=threading.Thread(target=jobs.work,args=(stop,),daemon=True)
        worker.start()
        server=uvicorn.Server(uvicorn.Config(main.app,host="127.0.0.1",port=0,lifespan="off",log_level="error"))
        thread=threading.Thread(target=server.run,daemon=True)
        thread.start()
        try:
            while thread.is_alive() and not server.started:
                time.sleep(.05)
            port=server.servers[0].sockets[0].getsockname()[1]
            subprocess.run(["node","scripts/test-school.mjs"],cwd=jobs.ROOT.parent/"frontend",check=True,
                           env=dict(os.environ,BACKEND_URL=f"http://127.0.0.1:{port}",
                                    TEST_SETUP=(jobs.DATA/"first-admin-code.txt").read_text()))
        finally:
            server.should_exit=True
            stop.set()
            thread.join()
            worker.join()
    finally:
        suite.doCleanups()


if __name__=="__main__":
    verify()
