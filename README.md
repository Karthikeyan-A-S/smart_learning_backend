# Smart Learning backend

The backend extracts experiments from PDF manuals, identifies components and traces wires. It produces a netlist, a list of parts and electrical connections that the simulator can use. Teachers can review uncertain results before publishing a lesson.

[See the classroom screens](https://github.com/Karthikeyan-A-S/smart_learning_frontend#inside-the-classroom) · [Try the standalone simulator](https://karthikeyan-a-s.github.io/fluxbench/)

## How a diagram becomes a circuit

These three screens come from the app’s **How it works** walkthrough. They illustrate the processing stages using a sample diode experiment.

**1. Separate the inputs.** The instructions provide context for the lesson. The circuit image goes to the recognition pipeline, and the printed graph stays available for comparison.

![Sample manual split into instructions, a circuit diagram and a reference graph](docs/screenshots/split.png)

**2. Identify components.** OCR reads labels and values. YOLO locates the voltage source, resistor, diode and ground so the system can check their orientation.

![Walkthrough showing four detected components and their individual crops](docs/screenshots/detect.png)

**3. Trace the connections.** A crossing can represent two separate wires. The pipeline traces paths between pins and checks for junctions before exporting the connections.

![Wire tracing walkthrough showing how a bridge keeps two crossing wires separate](docs/screenshots/trace.png)

For a fresh clone, [install the recognition dependencies and verify the bundled models](smart_pipeline/README.md#set-up-another-checkout) before processing diagrams.

## Sample output from the pipeline

Compare the [original transistor circuit](smart_pipeline/examples/bjt/original.png) with the output below. Colored lines mark connected wires, and gold dots mark component pins. Follow the transistor’s emitter down to the shared ground connection.

![Transistor circuit with detected components, pin positions and traced wires](smart_pipeline/examples/bjt/overlay.png)

[View the exported netlist](smart_pipeline/examples/bjt/netlist.json) · [Explore the recognition code](smart_pipeline/)

See [Circuit v1 JSON templates](NETLIST_README.md) for the interactive diode lesson, RC circuit and amplifier.

## Classroom application

From this configured Windows workspace, run `backend\.venv\Scripts\python.exe backend\serve.py` at the workspace root. Open http://127.0.0.1:5175. The server serves only the built frontend and the API. Rebuild from frontend with `npm.cmd run build` after client changes. Stop the development servers before using this port.

On first start, open `backend/data/first-admin-code.txt` locally. Use that code and a new email and password to set up the first admin. The server removes the code after use. The admin inherits existing manuals and saved circuits. Never share the code, session cookie or database password. Students register through the site. In People, admins can create teachers, change roles or disable accounts. Use Administration to transfer courses or classrooms before demoting their owner. Source manuals remain with the uploader.

### Storage

The default local Windows install uses PostgreSQL 17 on 127.0.0.1 port 55437. Install its binaries once from backend with `npm.cmd install --prefix data/pg-tools --ignore-scripts @embedded-postgres/windows-x64@17.12.0-beta.19`. Startup initializes the database and applies Alembic migrations. To stop the local database after the app has exited, run `data\pg-tools\node_modules\@embedded-postgres\windows-x64\native\bin\pg_ctl.exe -D data/classroom-pg -m fast stop` from backend.

For an external PostgreSQL 15+ database, set `CLASSROOM_DATABASE_URL=postgresql+psycopg://user:password@host:5432/database` in backend/.env before first start. For a fresh Docker installation set POSTGRES_PASSWORD, run `docker compose up -d --wait` in backend, then use the lab user, classroom database and port 55438 in the URL. Keep this database paired with the same data folder. Changing the URL selects a different database. For a hosted installation use HTTPS, set LAB_SECURE_COOKIE=1, supply a trusted reverse proxy such as nginx.example.conf and restrict access to the data directory.

PostgreSQL stores accounts, sessions, permissions, document ownership, netlist history, editable lessons and published snapshots. SQLite still holds the job queue and intermediate processing checkpoints. On initial migration PostgreSQL imports all existing job IDs, completed results and saved circuit versions once. The source files are kept in place. Back up PostgreSQL and the upload folders plus jobs.sqlite3 together. Exclude credentials from version control. A Git checkout alone does not restore user material.

### Verification

From backend, run `.\.venv\Scripts\python.exe -m unittest discover` then `.\.venv\Scripts\python.exe verify_school.py` after a frontend build. These use a disposable PostgreSQL schema and temporary uploads. Set CLASSROOM_TEST_URL to use a dedicated external test database. Browser tests require Chrome.

### Processing API

The routes below require a signed-in user. The following legacy API examples assume you pass your session cookie. For the stdio MCP client set LAB_SESSION to the current lab_session cookie only in the local process environment. The API and web client share the same origin when started via serve.py. For development use the split server commands below.


This local FastAPI service accepts a searchable lab PDF and returns a separate student lesson for each circuit diagram, with one lesson for an experiment without circuits. The service stores uploads, rendered figures, pipeline output, SQLite job state and checkpoints in `data/`. It calls the bundled `smart_pipeline/pipeline.py` with that pipeline's prepared interpreter and the YOLO26m V5.0 A and Orientation V3 weights listed in [model_paths.py](smart_pipeline/model_paths.py).

## Run on Windows

Open PowerShell in `D:\smart_learning\backend`. The Python environment is prepared in this workspace. For a fresh checkout use Python 3.12:

```powershell
$env:UV_CACHE_DIR = "$PWD\data\uv-cache"
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

Choose Gemini or Groq on the website before upload or retry. The API accepts `?provider=gemini` (default for new uploads) or `?provider=groq`. Configure keys only in the backend .env. Gemini uses `GEMINI_API_KEY` or the existing `GOOGLE_API_KEY` and defaults to `gemini-3.1-flash-lite`. Groq uses `GROQ_API_KEY` and defaults to `openai/gpt-oss-120b`. Override the models with `GEMINI_MODEL` and `GROQ_MODEL`. Only the selected provider receives lesson evidence. Circuit tracing stays local.

```powershell
.\.venv\Scripts\python.exe -B -m uvicorn main:app --host 127.0.0.1 --port 8015
```

Open **http://127.0.0.1:8015/docs** to upload and inspect results. For PowerShell 7:

```powershell
$api = "http://127.0.0.1:8015"
$job = Invoke-RestMethod -Method Post -Uri "$api/jobs" -Form @{ file = Get-Item "$env:USERPROFILE\Downloads\Expt_1.pdf" }
do {
    $state = Invoke-RestMethod ($api + $job.status_url)
    $state | Select-Object job_id,status,stage,completed,total
    if ($state.status -in 'queued','running') { Start-Sleep -Seconds 2 }
} while ($state.status -in 'queued','running')
if ($state.status -eq 'succeeded') {
    Invoke-RestMethod ($api + $job.result_url) | ConvertTo-Json -Depth 100
} else {
    $state.error
}
```

## API and recovery

| Request | Response |
| --- | --- |
| POST /jobs | Multipart field `file`. Returns 202 with a durable job ID and polling URLs. |
| POST /image-jobs | Multipart field `file` for one PNG or JPEG. Each image gets a separate job on the same serial worker as PDFs. |
| GET /image-jobs | Lists image jobs in upload order. Use the job status, result and retry endpoints below. |
| GET /image-jobs/{id}/source | Original image for preview and manual review. |
| DELETE /jobs/{id} | Removes a queued or finished upload and its extraction data. Running jobs return 409. Saved circuits remain. |
| PATCH or DELETE /jobs/{id}/experiments/{index} | Rename or remove a zero-based experiment in a completed manual. Pass `revision` from `lesson_revision` (default 0) and `name` for rename. Delete the manual to remove its last entry. |
| GET /jobs/{id} | Status, stage, completed and total counts for the current stage, and error if failed. Counts can be null. |
| GET /jobs/{id}/result | 202 while queued or running, 200 with the result, 409 for a failed job, 404 for an unknown ID. |
| GET /jobs/{id}/artifacts/{artifact_id} | PNG for a crop or overlay listed in a successful result. |

The worker resumes interrupted jobs on startup under their original IDs. It checkpoints extraction, each circuit trace and each completed lesson in SQLite. A call interrupted before its checkpoint can run again, including a provider request that already reached the provider. A terminal failure remains visible through the status endpoint. Use **Retry processing** or POST `/jobs/{job}/retry` after correcting the cause. Failed jobs reuse matching checkpoints. The first retry of an older job refreshes its traces and lessons. After tracing, GET `/jobs/{job}/figures` provides the source figures and circuit data even if lesson generation fails.

The result includes the experiment text and page numbers, figure bounds in PDF points, netlists, review reasons, artifact URLs, observation source, controls and lesson fields. The lesson ends with the prediction question followed by the application in `where_its_used`. An ambiguous crossing preserves the candidate netlist and shifts the observation to the PDF graph or figure. Page grouping and figure classification use text headings, captions and layout. Image-only PDFs need a searchable text layer.

## Verification

```powershell
uv pip install --python .venv/Scripts/python.exe httpx==0.28.1
.\.venv\Scripts\python.exe -B verify.py "$env:USERPROFILE\Downloads\Expt_1.pdf"
```

This check uses the real PDF and tracing models, interrupts a worker after tracing, starts a replacement, retrieves the final JSON and PNGs, exercises a provider failure, and compares sibling file paths, sizes and modification times before and after. It substitutes a local Groq response and checks that the lesson context contains no web sources. Use the upload API with credentials for a live provider check.

## Upload a circuit image

Use **POST /circuits/netlist** in Swagger, choose a PNG or JPEG in the `file` field, and click **Execute**. The response body contains the simulator netlist as soon as tracing finishes. An uncertain trace returns `status: needs_review` with a reason and a candidate netlist when available. This endpoint runs locally without API keys.

```powershell
curl.exe -F "file=@D:/smart_learning/backend/smart_pipeline/examples/vd/vd.png" http://127.0.0.1:8015/circuits/netlist
```

## Confidence and manual review

Edit `MIN_CONFIDENCE` in [confidence.py](smart_pipeline/confidence.py) to tune individual detector labels. All 29 start at 0.65. These are confidence cutoffs, not measured per-class accuracies. The detector proposes boxes at 0.25. A retained proposal below its cutoff triggers one additional 1280-pixel pass for the whole diagram. A retry can clear a warning only for a matching label with at least 50% box overlap (IoU) and sufficient confidence. A missed symbol has no score to check.

For images and PDF figures, `needs_review` can include `review_items` with source polygons, scores, and the retry outcome. Compare the highlighted crops, edit the diagram or JSON and submit to simulate and save. Without a complete candidate, supply corrected JSON or rebuild manually.

An adjustable RPS maps to V with zero drive and an editable DC bias. The lower printed range limit sets the initial bias, falling back to 0 V. Round DC sources and batteries also use V. AC sources and function generators use a sine source pending confirmation. A two-terminal variable resistor requires confirmation of its fixed setting. A CRO uses a voltage probe. Inductors, current sources, switches and two-terminal rheostats have editable settings. JFET detection defaults to an N-channel model and asks for channel and pin confirmation. The simulator also offers a P-channel model. The UJT is a simplified emitter junction and switched interbase divider. The differential amplifier uses ideal gain without rail limits. Unmarked sources start at 0 V pending confirmation.

## Visual review and MCP

Use `POST /circuits/netlist?review=true` to include source coordinates, pins, electrical groups and paths. The default endpoint still returns simulator JSON. PDF processing excludes figures with zero detected circuit components.

The local stdio MCP server uses the FastAPI process at http://127.0.0.1:8015. Start the API first. A client launches the server with the command and arguments in [mcp.example.json](mcp.example.json). For a new installation, run `uv venv .mcp-venv --python 3.12` then `uv pip install --python .mcp-venv/Scripts/python.exe mcp==1.30.0` in the backend directory.

- `trace_circuit` accepts base64 PNG or JPEG content and returns a netlist or review warning.
- `submit_lab` accepts a base64 PDF and an explicit provider. This sends extracted evidence to that provider.
- `lab_job` accepts a job UUID and a section of status, figures or result.

## Saved circuits

The save API needs Node.js on PATH and the dependencies installed by `npm ci` in the sibling frontend folder. PUT `/circuits/saved/{id}?revision=0` takes a simulator JSON document. For edits, send the last saved revision. Each request compiles the document using the simulator and runs a transient analysis through ngspice. Only completed simulations with valid samples are committed to the local SQLite database. A simulation failure returns 422 and a stale revision returns 409. The check establishes that the circuit runs, not whether it matches the intended experiment.

GET `/circuits/saved` returns the latest version of each circuit. GET `/circuits/saved/{id}/netlist` downloads the current JSON. Add `?revision=1` to retrieve an earlier version. Image records use the original file digest. PDF records use the job and figure identifiers. The original trace remains available in the job checkpoints.

## Diagram lessons and deletion

New uploads generate one lesson per detected circuit. Where an experiment has several diagrams, graphs are assigned to the nearest diagram by page and vertical position. Older combined lessons remain as an overview. POST `/jobs/{job}/lessons/{index}?provider=gemini` or use `groq` to regenerate one zero-based entry using the latest saved circuit when available. Delete the same path without the query to clear that lesson. DELETE `/jobs/{job}/lessons` clears all generated lessons for a PDF while preserving its source and diagrams. DELETE `/circuits/saved/{id}?revision={latest}` removes all saved versions of that circuit.
