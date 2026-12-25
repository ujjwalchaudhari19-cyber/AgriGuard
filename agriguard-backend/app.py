"""AgriGuard local API serving only the supplied CNN and YOLO checkpoints."""

import json
import logging
import os
import requests
import time
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torchvision.transforms as transforms
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
PIL_OPEN = Image.open  # Preserve Pillow validation before Ultralytics patches it.
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": ["http://127.0.0.1:5000", "http://localhost:5000"]}})
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
CNN_MODEL_PATH = Path(os.getenv("CNN_MODEL_PATH", PROJECT_DIR / "best(CNN).pt"))
YOLO_MODEL_PATH = Path(os.getenv("YOLO_MODEL_PATH", PROJECT_DIR / "best(YOLO).pt"))
CLASS_MAP_PATH = PROJECT_DIR / "class_to_idx.json"
# Placeholder thresholds: calibrate with representative validation data.
CONFIDENCE_CONFIG = {"high": 0.85, "medium": 0.75, "margin": 0.20}
MODEL_DEVICE = torch.device(os.getenv("MODEL_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))

cnn_model = None
yolo_model = None
class_names = []
models_loaded = False

transform = transforms.Compose([
    transforms.Resize(288),
    transforms.CenterCrop(256),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def format_friendly_name(raw_label: str) -> str:
    clean = raw_label.replace("_Leaf", "").replace("_leaf", "").replace("_", " ").strip()
    return clean


def load_models():
    """Load exactly best(CNN).pt and best(YOLO).pt."""
    global cnn_model, yolo_model, class_names, models_loaded

    for model_path in (CNN_MODEL_PATH, YOLO_MODEL_PATH):
        if not model_path.exists():
            raise RuntimeError(f"Model checkpoint not found at {model_path}")

    yolo = YOLO(str(YOLO_MODEL_PATH))
    yolo.to(MODEL_DEVICE)
    yolo.model.eval()
    with CLASS_MAP_PATH.open(encoding="utf-8") as file:
        mapping = json.load(file)
    class_names = [name for name, index in sorted(mapping.items(), key=lambda item: item[1])]
    if [yolo.names[index] for index in sorted(yolo.names)] != class_names:
        raise RuntimeError("Crop YOLO labels do not match the CNN class mapping")

    checkpoint = torch.load(CNN_MODEL_PATH, map_location="cpu", weights_only=True)
    cnn = timm.create_model("convnextv2_tiny.fcmae", pretrained=False, num_classes=len(class_names))
    cnn.load_state_dict(checkpoint)
    cnn.to(MODEL_DEVICE)
    cnn.eval()

    cnn_model = cnn
    yolo_model = yolo
    models_loaded = True
    logger.info("Loaded best(CNN).pt and best(YOLO).pt with %d classes on %s", len(class_names), MODEL_DEVICE)


def assess_image_quality(image_pil):
    image = image_pil
    if max(image.size) > 1024:
        scale = 1024 / max(image.size)
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    grayscale = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(grayscale, cv2.CV_64F).var())
    brightness = float(grayscale.mean())
    return {
        "blur_score": blur_score,
        "brightness": brightness,
        "too_blurry": blur_score < 100,
        "too_dark": brightness < 40,
        "too_bright": brightness > 220,
    }


def predict(image_pil, selected_model):
    if not models_loaded:
        raise RuntimeError("Models are not loaded")

    start = time.perf_counter()
    if selected_model == "yolo":
        model = yolo_model
        if model is None:
            raise RuntimeError("Selected model is unavailable")
        result = model.predict(source=image_pil, verbose=False, device=str(MODEL_DEVICE))[0]
        indices = result.probs.top5[:3]
        probabilities = result.probs.top5conf[:3]
        model_name = "best(YOLO).pt"
        architecture = "YOLO11-M classification"
    else:
        tensor = transform(image_pil).unsqueeze(0).to(MODEL_DEVICE)
        with torch.inference_mode():
            probabilities, indices = torch.topk(torch.softmax(cnn_model(tensor), dim=1)[0], 3)
        model_name = "best(CNN).pt"
        architecture = "ConvNeXtV2-Tiny classification"

    predictions = []
    for probability, index in zip(probabilities, indices):
        index_value = int(index.item() if hasattr(index, "item") else index)
        confidence = float(probability.item() if hasattr(probability, "item") else probability)
        raw_label = model.names[index_value] if selected_model == "yolo" else class_names[index_value]
        predictions.append({
            "label": raw_label,
            "display_name": format_friendly_name(raw_label),
            "confidence": round(confidence, 4),
        })
    return predictions, model_name, architecture, round((time.perf_counter() - start) * 1000, 2)


@app.errorhandler(413)
def request_entity_too_large(_error):
    return jsonify({"error": "Image file exceeds the 8 MB limit"}), 413


@app.route("/")
def index():
    with CLASS_MAP_PATH.open(encoding="utf-8") as file:
        labels = list(json.load(file))
    with (BASE_DIR / "leaf_guidance.json").open(encoding="utf-8") as file:
        guidance = json.load(file)
    return render_template("index.html", labels=labels, guidance=guidance, thresholds=CONFIDENCE_CONFIG)


@app.route("/analyze")
def analyze_page():
    return index()


@app.route("/health")
def health():
    return jsonify({
        "status": "ok" if models_loaded else "unavailable",
        "models_loaded": models_loaded,
        "models": ["best(CNN).pt", "best(YOLO).pt"],
        "num_classes": len(class_names),
        "device": str(MODEL_DEVICE),
    }), 200 if models_loaded else 503


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    try:
        if "image" not in request.files or request.files["image"].filename == "":
            return jsonify({"error": "An image file is required"}), 400
        if not models_loaded:
            return jsonify({"error": "Analysis is temporarily unavailable. Please try again later."}), 503
        image_file = request.files["image"]
        original = PIL_OPEN(BytesIO(image_file.read()), formats=["JPEG", "PNG", "WEBP"])
        if original.format not in {"JPEG", "PNG", "WEBP"}:
            return jsonify({"error": "Please upload a JPG, PNG or WEBP image."}), 400
        image_pil = ImageOps.exif_transpose(original).convert("RGB")
        quality = assess_image_quality(image_pil)
        results = []
        for selected_model in ("cnn", "yolo"):
            predictions, model_name, architecture, latency_ms = predict(image_pil, selected_model)
            results.append({"model": selected_model, "model_name": model_name,
                            "architecture": architecture, "predictions": predictions,
                            "inference_time_ms": latency_ms})
        agreed = results[0]["predictions"][0]["label"] == results[1]["predictions"][0]["label"]
        top = results[0]["predictions"][0]
        quality_issues = [message for key, message in (
            ("too_blurry", "The photo appears blurry."),
            ("too_dark", "The photo appears too dark."),
            ("too_bright", "The photo appears too bright."),
        ) if quality[key]]
        uncertain = bool(quality_issues) or any(
            result["predictions"][0]["confidence"] < CONFIDENCE_CONFIG["medium"] or
            result["predictions"][0]["confidence"] - result["predictions"][1]["confidence"] < CONFIDENCE_CONFIG["margin"]
            for result in results
        )
        advice = ("Inspect nearby leaves and note changes over time. Avoid applying treatments based on this result alone; ask a local agriculture expert to confirm the cause." if agreed else "Inspect nearby leaves and consult a local agriculture expert. Capture another sharp, well-lit photo of a single affected leaf.")
        return jsonify({"agreed": agreed, "diagnosis": top if agreed else None,
                        "models": results, "uncertain": uncertain, "image_quality": quality,
                        "quality_issues": quality_issues, "advice": advice,
                        "disclaimer": "Automated suggestion. Not a substitute for an agriculture expert."})
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        logger.warning("Invalid image upload: %s", error)
        return jsonify({"error": "Invalid image file"}), 400
    except Exception:
        logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed"}), 500


def groq_key():
    key = os.getenv("GROQ_API_KEY", "")
    if key:
        return key
    path = BASE_DIR / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("GROQ_API_KEY="):
                return line.partition("=")[2].strip().strip('"\'')
    return ""


@app.route("/report", methods=["POST"])
def report_endpoint():
    data = request.get_json(silent=True) or {}
    models = data.get("models")
    if not isinstance(models, list) or len(models) != 2:
        return jsonify({"error": "Analysis results are required."}), 400
    with CLASS_MAP_PATH.open(encoding="utf-8") as file:
        allowed = set(json.load(file))
    facts = []
    try:
        for item in models:
            name, label, score = item["model"], item["label"], float(item["confidence"])
            if name not in ("cnn", "yolo") or label not in allowed or not 0 <= score <= 1:
                raise ValueError("Invalid result")
            facts.append({"model": name, "label": label, "confidence": round(score, 4)})
        if {item["model"] for item in facts} != {"cnn", "yolo"}:
            raise ValueError("Both models required")
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Invalid analysis results."}), 400
    key = groq_key()
    agreed = facts[0]["label"] == facts[1]["label"]
    uncertain = data.get("uncertain") is not False
    quality = [x for x in data.get("quality_issues", []) if x in ("The photo appears blurry.", "The photo appears too dark.", "The photo appears too bright.")]
    fallback = ("The two models " + ("agree on a possible match" if agreed else "disagree") +
                ". Their scores are uncalibrated and do not confirm a diagnosis. " +
                (" ".join(quality) + " " if quality else "") +
                "Retake a clear photo if needed. Inspect nearby leaves and ask a local agriculture expert before applying treatment.")
    if not key:
        return jsonify({"report": fallback, "source": "local"})
    try:
        response = requests.post("https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": "Bearer " + key}, timeout=20,
            json={"model": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), "temperature": 0.2, "max_completion_tokens": 1200,
                  "messages": [{"role": "system", "content": "Write a detailed but readable crop-photo analysis report with short sections: Model findings, What the result means, Photo quality, and Recommended next steps. Describe each supplied model result and confidence; explain agreement or disagreement and uncertainty, and clarify that confidence scores are uncalibrated and cannot confirm a diagnosis. Use only supplied facts. Never assert a disease if models disagree or uncertain. Do not speculate about the causes of uncertainty or infer features observed in the photo. Never list or invent symptoms, observations, pesticides, doses, or disease-specific treatments. When photo-quality flags are absent, say automated checks did not flag blur or brightness, not that photo quality is guaranteed. Suggest practical, non-chemical observation and consulting a local agriculture expert. No markdown, 180 to 250 words."},
                               {"role": "user", "content": json.dumps({"results": facts, "models_agree": agreed, "uncertain": uncertain, "photo_quality_issues": quality})}]})
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"].strip()
        if not text:
            raise ValueError("Empty report")
        return jsonify({"report": text[:5000], "source": "groq"})
    except requests.HTTPError as error:
        status = error.response.status_code if error.response is not None else "unknown"
        logger.warning("Groq report request failed (HTTP %s)", status)
    except requests.Timeout:
        logger.warning("Groq report request timed out")
    except requests.ConnectionError:
        logger.warning("Cannot connect to Groq; check outbound HTTPS access")
    except (requests.RequestException, KeyError, IndexError, ValueError, TypeError):
        logger.warning("Groq report response could not be processed")
    return jsonify({"report": fallback, "source": "local"})


if __name__ == "__main__":
    logger.info("Loading the two configured checkpoints")
    load_models()
    logger.info("Starting server at http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)
