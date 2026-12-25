# AgriGuard

AgriGuard is a crop-leaf analysis application with a mobile-friendly field workflow and a wider desktop interface. It compares two local image classifiers and presents their results, uncertainty, and photo-quality checks. A report can be generated, downloaded as a PDF, and shared with an agricultural expert.

**The output is a guide, not a confirmed diagnosis.** Model scores are not calibrated probabilities. The app cannot reliably identify a non-leaf image or an unsupported crop; ask a local agriculture expert before taking treatment decisions.

## What it does

- Accepts one JPG, PNG, or WebP photo, up to an 8 MB request limit.
- Runs a ConvNeXtV2 CNN and a YOLO11 classifier locally, compares their leading labels, and shows each score and the CNN’s top three predictions.
- Flags uncertain results and basic blur or brightness issues. The confidence and margin thresholds are placeholders pending validation on representative field images.
- Uses class-specific local guidance marked **Not yet verified**. It does not supply unverified pesticide names or doses.
- Optionally asks Groq to write a report from model results and photo-quality flags. If unavailable, a basic local report is provided.
- Creates a multi-page PDF in the browser. If the device supports file sharing, its share sheet can send the PDF; otherwise, download it and attach it in WhatsApp.

## Architecture

```mermaid
flowchart TD
    U[Grower or advisor] --> UI[Responsive browser UI<br/>HTML · CSS · JavaScript]
    UI -->|Leaf photo: POST /predict| API[Flask API]
    API --> Q[Image quality checks<br/>blur and brightness]
    API --> CNN[ConvNeXtV2 CNN<br/>best CNN checkpoint]
    API --> YOLO[YOLO11 classifier<br/>best YOLO checkpoint]
    CNN --> C[Compare leading classes<br/>and uncertainty rules]
    YOLO --> C
    Q --> C
    C -->|Predictions and quality flags| UI
    UI --> G[Local class guidance<br/>unverified]
    UI -->|Optional: result text only<br/>POST /report| API
    API -->|Optional HTTPS request| GROQ[Groq report generation]
    API -->|Generated or local fallback summary| UI
    UI --> PDF[Browser-generated PDF]
    PDF --> SHARE[Download or device share sheet<br/>WhatsApp attachment]
```

The leaf photo is processed locally in memory and is **not** sent to Groq. Preparing a Groq report sends the two leading model labels and confidence scores, agreement/uncertainty, and photo-quality flags. The app does not save new prediction logs. Sharing a PDF through another service is initiated by the user.

## Training deliverables

The [deliverables folder](deliverables/) contains the provided training logs, metrics chart, confusion matrices, and an inference configuration for reference. The archive and model weights are not included. The archived checkpoints have different file hashes from those used by the current app, so the relationship between these metrics and the deployed models has not been verified. The archived inference configuration is not loaded by the app.

## Local setup

### Requirements

- Windows, macOS, or Linux with Python and sufficient memory for both models. The included dependency configuration targets CPU execution.
- The two compatible trained checkpoints and the included `class_to_idx.json` mapping. Checkpoints are not included in this repository.
- Optional: a Groq API key and outbound HTTPS access to `api.groq.com` for generated reports.

### Install and run on Windows

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r agriguard-backend\requirements.txt
```

Place your trained files at these paths:

```text
AgriGuard/
├── best(CNN).pt
├── best(YOLO).pt
├── class_to_idx.json
└── agriguard-backend/
    └── app.py
```

The app checks that YOLO class names match the 136-class mapping and loads the CNN using that mapping. Use compatible checkpoints; the general ImageNet `yolo11m-cls.pt` is not used for disease analysis. The model files are excluded from Git. Obtain them from the project owner; do not download untrusted checkpoints.

Optionally copy the example configuration and set your own key:

```powershell
Copy-Item agriguard-backend\.env.example agriguard-backend\.env
# Edit agriguard-backend\.env and add your own GROQ_API_KEY.
```

Keep the key private. The `.env` file is ignored by Git. You can also set `GROQ_API_KEY` as an environment variable; `GROQ_MODEL` optionally overrides the configured model.

Start the app:

```powershell
cd agriguard-backend
..\.venv\Scripts\python.exe app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Flask’s development server is for local use; a deployment needs a production WSGI server and appropriate access control, request limits, and HTTPS.

`CNN_MODEL_PATH` and `YOLO_MODEL_PATH` can override checkpoint locations. `MODEL_DEVICE=cpu` explicitly selects CPU. The model class mapping remains in the repository root.

## API

- `GET /` — landing page and analysis interface; `/analyze` serves the same interface.
- `GET /health` — model availability, class count, and device.
- `POST /predict` — multipart form data with `image`. Returns both models’ top predictions, agreement, uncertainty, image-quality flags, and guidance. Invalid inputs return an error response.
- `POST /report` — JSON containing the two models’ leading labels and scores, uncertainty, and quality flags. Returns `report` and `source` (`groq` or `local`).

## Project layout

```text
agriguard-backend/
├── app.py                 # Flask routes and model inference
├── leaf_guidance.json     # Per-class guidance; unverified
├── requirements.txt
├── static/                # Browser CSS and JavaScript
├── templates/             # Flask HTML template
└── test_combined_api.py   # Focused API tests
class_to_idx.json          # Ordered crop/disease classes
```

## Tests

After installing dependencies, run:

```powershell
cd agriguard-backend
..\.venv\Scripts\python.exe -m unittest test_combined_api
```

The focused tests cover agreement, disagreement, invalid uploads, model unavailability, and report-service behavior. Full field accuracy and real-world disease guidance require independent validation.
