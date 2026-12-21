"""Local stdio MCP interface to the running Circuit Lab API."""
from uuid import UUID
from typing import Literal
import base64
import os
import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("Circuit Lab")
API = "http://127.0.0.1:8015"


def call(path, **kwargs):
    session=os.getenv("LAB_SESSION")
    if not session:
        raise RuntimeError("Set LAB_SESSION in the local MCP process to an active Smart Learning session.")
    with httpx.Client(base_url=API, cookies={"lab_session":session}, timeout=630, trust_env=False) as client:
        response = client.request("POST" if kwargs else "GET", path, **kwargs)
        response.raise_for_status()
        return response.json()


@mcp.tool()
def trace_circuit(image_base64: str) -> dict:
    """Trace a base64 encoded PNG or JPEG locally and return the circuit or review warnings."""
    data = base64.b64decode(image_base64, validate=True)
    return call("/circuits/netlist", files={"file":("diagram.png",data)})


@mcp.tool()
def submit_lab(pdf_base64: str, provider: Literal["gemini","groq"]) -> dict:
    """Upload a base64 PDF. Sends extracted evidence to the chosen provider for lesson generation."""
    data = base64.b64decode(pdf_base64, validate=True)
    return call("/jobs", params={"provider":provider}, files={"file":("lab.pdf",data)})


@mcp.tool()
def lab_job(job_id: str, section: Literal["status","figures","result"]="status") -> dict:
    """Read processing status, visual review data or completed lessons for a known job."""
    return call("/jobs/"+str(UUID(job_id))+("" if section=="status" else "/"+section))


if __name__ == "__main__":
    mcp.run(transport="stdio")
