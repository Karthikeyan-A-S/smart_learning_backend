# Circuit diagram pipeline

Run from `D:\smart_learning\backend` in PowerShell. The prepared CPU environment uses Python 3.12 and the installed component and orientation models.

```powershell
& .\smart_pipeline\.venv\Scripts\python.exe .\smart_pipeline\pipeline.py ".\smart_pipeline\examples\vd\vd.png" --out .\smart_pipeline\examples\vd-check
```

Use one raster image per invocation. Supply an exported page or diagram crop for PDF input. Give each input its own output directory. Reusing a directory replaces its generated files. Add `--ocr rapidocr` to select the PP-OCRv4 comparison engine. Both engines run locally after setup. LangGraph orchestrates LangChain Core RunnableLambda stages. The graph uses deterministic CPU inference and image processing without an LLM.

## Set up another checkout

The default paths in `model_paths.py` are relative to the parent of the backend folder.

- YOLO26m V5.0 A uses `phase2/visual_v5_0/experiment_a/results/yolo26m_v50_a/weights/best.pt`.
- Orientation V3 uses `phase2/orientation_v3/download/orientation_v3/best.pt` and the accompanying `network.py`.

Use `--detector PATH --orientation PATH` for compatible checkpoints with matching class lists.

With Python 3.12, Git, uv and network access for initial setup, run the following in a fresh checkout. The prepared environment in this workspace reuses Torch, torchvision, timm and the scientific stack from the sibling model-testing environment via a local .pth file. The dependency manifest lists the versions used. A fresh full install requires downloading those packages again.

```powershell
uv venv --python 3.12 smart_pipeline/.venv
uv pip install --python smart_pipeline/.venv/Scripts/python.exe -r smart_pipeline/requirements.txt
& .\smart_pipeline\setup_ocr.ps1
```

The setup script verifies the PARSeq source revision and SHA-256 hashes of both default OCR checkpoints. RapidOCR installs its ONNX weights with its wheel. The default engine uses EasyOCR's CRAFT implementation and the original authors' PARSeq base recognition code and weights. [CRAFT implementation](https://github.com/JaidedAI/EasyOCR/blob/master/easyocr/detection.py) · [PARSeq implementation and checkpoints](https://github.com/baudm/parseq)

## Inference and outputs

1. Copy the original file byte for byte. Compute a working grayscale image, conditionally stretch low contrast, remove isolated speckles and correct consistent near-horizontal or near-vertical skew using a padded affine rotation. Save the original-to-working transform.
2. LangGraph starts OCR and the 29-class YOLO26m detector in parallel on the same working grayscale image. The detector uses 960-pixel inference at confidence .25. In the OCR branch, detect four-corner word boxes with CRAFT, rectify each crop, normalize RGB channels and resize to 32 × 128. Decode PARSeq probabilities with its tokenizer. Try both reading directions for tall crops. The implementation uses a 32-pixel page border and 2560-pixel CRAFT canvas. For pages below 1500 pixels on the longer edge, magnification is 1.5 and text/link/low thresholds are .55/.25/.30. Larger scans use 1.0 and .70/.40/.40. These thresholds and border choices are implementation settings. The draft specifies the model pair, polygon rectification, crop size and decoding.
3. The OCR branch proposes an ink-removal mask. After both branches finish, suppress component boxes whose ink is explained by OCR. Preserve text enclosed by symbol ink as component markings and remove external labels. Check for independent glyphs, preserve crossing line support and retain ambiguous connected ink where possible. OCR records contain text, recognition score, an uncertainty flag, quadrilateral and axis-aligned bounding box. They have no component association.
4. When the mask removes ink, refine the boxes on the cleaned image. Retain original-view components with confirmed interior markings. Orientation V3 uses a square RGB crop spanning 1.55 times the longer box dimension, resized to 224 � 224. The class ID selects valid joint states. Each applicable field reports its label from the winning state and its marginal probability. Two-pin resistor, capacitor and inductor records also report the observed terminal axis in original pixels, measured clockwise from positive x modulo 180 degrees.
5. Find foreground runs that continue across a detected body's boundary before cutting the body. Each measured contact gets a component ID and pin ID. Preserve curved-crossing symbols for tracing. Skeletonize and trace branches, endpoints, islands and loops. Collapse short chains within a junction's stroke width before counting arms.
6. Estimate junction-dot thickness from pre-removal ink, compare arm tangents, and use detector evidence for curved crossovers. A plain four-way crossing defaults to opposite-arm continuity with uncertainty. A substantial dot favors a junction. T-junctions join their arms. A curved-crossing detection can also support a virtual connection across a visible gap between facing endpoints. Every pin group uses the same path-pair decisions as the crossing records.

| File | Contents |
|---|---|
| `original.<ext>` | Byte-exact input copy |
| `gray.png`, `clean.png`, `text_mask.png` | Working image, OCR-cleaned image and removal mask |
| `wires.png`, `skeleton.png` | Working-coordinate binary images, foreground 255 and background 0 |
| `result.json` | Model outputs, source geometry, pin IDs, traced paths, crossing evidence and electrical groups |

All JSON geometry uses original-image pixel coordinates with x rightward and y downward. Each path has an ID, two node IDs and a polyline. A shared geometric node can carry two electrically separate paths. Use `pin_groups` for connectivity. A group may contain a wire with no detected pins. An unattached contact gets a singleton group and `attached: false`. A bridge's inferred gap is recorded separately from observed ink.

## Verification

```powershell
& .\smart_pipeline\.venv\Scripts\python.exe .\smart_pipeline\test_topology.py
& .\smart_pipeline\.venv\Scripts\python.exe .\smart_pipeline\verify_examples.py
```

The seven focused tests cover plain and dotted crossings, a closed loop, a bridged gap, pins on opposite sides of a symbol, a wire inside an OCR region and deskew coordinate recovery. The example audit checks the original-file bytes, binary polarity, group membership, joined-path consistency, the printed filter's expected connectivity and HCD annotations. The HCD audit pairs boxes one to one at intersection-over-union ≥ 0.5 and requires case-sensitive exact text.

| Input | CRAFT + PARSeq | RapidOCR |
|---|---|---|
| Printed low-pass filter | 6/6 labels, 8 components, 13 pins in 4 verified groups | Same |
| Digitize-HCD test scan 122, 9 annotated labels | 9 outputs, 7/9 localized, 3/9 exact, 15/15 component boxes matched | 8 outputs, 7/9 localized, 0/9 exact, 15/15 component boxes matched |
| Synthetic stroke-drawn R1 | R1 and its polygon, no residual wire paths | Same |

The default engine also reproduced the seven printed strings in the original diagram embedded in Fig. 4.1a of the supplied draft, reported in section 4.7.2. The scan comparison used `phase1-data/prepared/detection/images/test/hcd_circuit_122.png`; the R1 fixture is `smart_pipeline/examples/stroke-r1.png`. Full outputs for the default engine are under `examples/reference-*`; the matching PP-OCRv4 outputs are under `examples/lowpass`, `examples/handdrawn` and `examples/r1`.

## Limits observed

Handwriting remains the largest transcription error source. On the HCD scan the default engine read both 5V labels and one 2kHz label exactly, but read 5A as SA. Recognition scores can be high on incorrect text. The R1 fixture demonstrates stroke-style recognition only. These examples do not establish an overall handwriting accuracy rate.

Pins are observed boundary contacts. Loose, truncated or overlapping boxes, short leads, leftover text and merged ink can create false contacts or split a net. The HCD scan produced 34 contacts and 31 groups including pinless fragments. Its two visible curved crossovers were both classified as pass-through and flagged uncertain. The complete handwritten netlist has not been independently validated. The pipeline does not assign semantic terminal names or infer hidden connections between separated ground symbols. Geometry, masks, scores and uncertainty are retained for inspection.


## Simulator export

The final graph node returns `netlist`. The CLI prints that object and saves it to `netlist.json`. Open it with the JSON import in circuit-simulator. The companion `overlay.png` shows the traced nets that reach pins, bounding boxes, pin locations, and orientations. The exported terminal and source-label mapping and assumed values are in `result.json` under `simulator_export`. A diagram with an unsupported component or unresolved pin assignment produces a `needs_review` object with the reason.

For the voltage-divider bias diagram, run from the backend folder:

```powershell
& .\smart_pipeline\.venv\Scripts\python.exe .\smart_pipeline\pipeline.py .\smart_pipeline\examples\vd\vd.png --out .\smart_pipeline\examples\vd\output
```

The drawing specifies topology but omits electrical values. Its Vcc port is represented by a 5 V DC source with a ground return. Rc and RE use the simulator IDs R3 and R4. The export uses 1 kΩ for each resistor and a generic NPN with gain 100. The selected probe is Q1.c. For labeled resistors and DC supplies, the export matches explicit resistance and voltage readings to nearby components one to one. A secondary PP-OCRv4 pass reads unit glyphs such as Ω. Each match records its text, source box and numeric value in result.json. Unlabeled parts retain the documented defaults. A single supply in a floating circuit receives a simulator ground at its negative terminal.



## PDF experiment lessons

The lesson runner uses the sibling backend's PyMuPDF and Groq service. In `smart-learning-backend/.env`, fill in `GROQ_API_KEY` for lesson generation and `TAVILY_API_KEY` for web search. `GROQ_MODEL` defaults to `openai/gpt-oss-120b`. Search results are supporting evidence for the explanation and application. When search is unavailable, the JSON records that status and generation uses the PDF.

Run from the backend folder:

```powershell
.\smart_pipeline\.venv\Scripts\python.exe .\smart_pipeline\run_lab.py "$env:USERPROFILE\Downloads\Expt_1.pdf" --out ".\smart_pipeline\examples\pdf_lesson"
```

For another PDF, change the arguments or edit `INPUT_PATH` and `OUTPUT_PATH` in `run_lab.py`. The runner writes `lessons.json` with one entry per experiment, the source pages, figure IDs, source coordinates in PDF points, labelled figure crops and a netlist per circuit. Each lesson includes its observation source, the simulator controls provided to Groq and web references. Use a separate output folder for each PDF. Add `--evidence-only` to exercise PDF extraction and the real tracing models without an API key. This writes `evidence.json` with empty lesson fields.

The extractor uses numbered experiment headings or a new Aim section on a subsequent page. Circuit/graph classification uses nearby captions and geometry, so unusual layouts need inspection. Image-only manuals need a searchable text layer. Open the rendered figure when checking recognition. A review result directs the lesson to the PDF graph or figure.

For uploading from the application, see the PDF lesson setup in the backend README.
