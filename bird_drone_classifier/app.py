import csv
import io
import time
from pathlib import Path
from typing import Optional

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
MOBILENET_PATH = APP_DIR / "fine_tuned_aerial_model.pth"
YOLO_PATH = APP_DIR / "yolov8n.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_ICONS = {
    "Bird": "🦅",
    "Drone": "🛸",
}

AERIAL_PRIORITY_CLASSES = {"bird", "airplane", "kite"}


st.set_page_config(
    page_title="Bird vs. Drone Classifier",
    page_icon="🦅",
    layout="wide",
)


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    return checkpoint


@st.cache_resource
def load_models():
    """Load MobileNetV3-Large classifier and YOLOv8n object detector."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mobilenet = models.mobilenet_v3_large(weights=None)
    mobilenet.classifier[3] = nn.Linear(mobilenet.classifier[3].in_features, 2)
    try:
        ckpt = torch.load(str(MOBILENET_PATH), map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(str(MOBILENET_PATH), map_location=device)
    mobilenet.load_state_dict(_extract_state_dict(ckpt), strict=True)
    mobilenet.to(device)
    mobilenet.eval()

    yolo = YOLO(str(YOLO_PATH))

    return mobilenet, yolo, device


def build_transform(preprocess_mode: str) -> transforms.Compose:
    """Create the image preprocessing pipeline for MobileNetV3-Large."""
    if preprocess_mode == "Direct Resize (224×224)":
        resize_ops = [transforms.Resize((224, 224))]
    else:
        resize_ops = [transforms.Resize(256), transforms.CenterCrop(224)]

    return transforms.Compose(
        [
            *resize_ops,
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def crop_with_padding(image: Image.Image, xyxy: list[float], pad_ratio: float = 0.15) -> Image.Image:
    """Crop a bounding box with relative padding clamped to image bounds."""
    w, h = image.size
    x1, y1, x2, y2 = xyxy
    bw = x2 - x1
    bh = y2 - y1
    px = bw * pad_ratio
    py = bh * pad_ratio
    cx1 = max(0, int(x1 - px))
    cy1 = max(0, int(y1 - py))
    cx2 = min(w, int(x2 + px))
    cy2 = min(h, int(y2 + py))
    if cx2 <= cx1 or cy2 <= cy1:
        return image
    return image.crop((cx1, cy1, cx2, cy2))


def map_yolo_label(raw_label: str, map_aircraft_to_drone: bool) -> Optional[str]:
    """Map COCO detection label to Bird/Drone if applicable."""
    name = raw_label.lower()
    if name == "bird":
        return "Bird"
    if map_aircraft_to_drone and name in {"airplane", "kite"}:
        return "Drone"
    return None


def predict_pipeline(
    image: Image.Image,
    mobilenet: nn.Module,
    yolo: YOLO,
    device: torch.device,
    transform: transforms.Compose,
    class_names: list[str],
    yolo_conf: float,
    use_yolo_crop: bool,
    map_aircraft_to_drone: bool,
) -> dict:
    """Run YOLOv8n detection + MobileNetV3-Large classification and combine results."""
    rgb_image = image.convert("RGB")

    # 1. Run YOLOv8n detection
    t_yolo_start = time.perf_counter()
    yolo_res = yolo.predict(rgb_image, conf=yolo_conf, verbose=False)[0]
    yolo_ms = (time.perf_counter() - t_yolo_start) * 1000.0

    detections = []
    if yolo_res.boxes is not None and len(yolo_res.boxes) > 0:
        for box in yolo_res.boxes:
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            raw_name = yolo_res.names.get(cls_id, str(cls_id))
            xyxy = [float(v) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "raw_label": raw_name,
                    "mapped_label": map_yolo_label(raw_name, map_aircraft_to_drone),
                    "confidence": conf,
                    "xyxy": xyxy,
                }
            )
        detections.sort(
            key=lambda d: (1 if d["raw_label"].lower() in AERIAL_PRIORITY_CLASSES else 0, d["confidence"]),
            reverse=True,
        )

    # Render annotated image (BGR -> RGB)
    annotated_bgr = yolo_res.plot()
    annotated_image = Image.fromarray(annotated_bgr[:, :, ::-1])

    # 2. Prepare input for MobileNetV3-Large (crop primary detection if enabled)
    cropped_used = False
    cls_input_image = rgb_image
    if use_yolo_crop and detections:
        cls_input_image = crop_with_padding(rgb_image, detections[0]["xyxy"])
        cropped_used = True

    tensor = transform(cls_input_image).unsqueeze(0).to(device)
    t_mn_start = time.perf_counter()
    with torch.no_grad():
        logits = mobilenet(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
    mn_ms = (time.perf_counter() - t_mn_start) * 1000.0

    pred_idx = 0 if probs[0] >= probs[1] else 1
    mn_label = class_names[pred_idx]
    mn_conf = probs[pred_idx]
    mn_probs = {class_names[0]: probs[0], class_names[1]: probs[1]}

    # 3. Combine YOLOv8n signal (if any Bird/Drone-mapped detection) with MobileNetV3-Large
    mapped_detections = [d for d in detections if d["mapped_label"] is not None]
    primary_yolo = mapped_detections[0] if mapped_detections else None

    if primary_yolo is not None:
        yolo_label = primary_yolo["mapped_label"]
        yolo_det_conf = primary_yolo["confidence"]
        if yolo_label == mn_label:
            final_label = mn_label
            final_conf = (mn_conf + yolo_det_conf) / 2.0
            resolution = "Agreed (YOLOv8n + MobileNetV3)"
        elif yolo_det_conf > mn_conf:
            final_label = yolo_label
            final_conf = yolo_det_conf
            resolution = f"Clash → YOLOv8n ({primary_yolo['raw_label']})"
        else:
            final_label = mn_label
            final_conf = mn_conf
            resolution = "Clash → MobileNetV3-Large"
    else:
        final_label = mn_label
        final_conf = mn_conf
        resolution = "MobileNetV3-Large (no YOLO Bird/Drone box)"

    return {
        "final_label": final_label,
        "final_confidence": final_conf,
        "resolution": resolution,
        "total_latency_ms": yolo_ms + mn_ms,
        "annotated_image": annotated_image,
        "crop_image": cls_input_image if cropped_used else None,
        "detections": detections,
        "primary_yolo": primary_yolo,
        "yolo_ms": yolo_ms,
        "mobilenet": {
            "label": mn_label,
            "confidence": mn_conf,
            "probabilities": mn_probs,
            "latency_ms": mn_ms,
        },
    }


def render_results(res: dict, threshold: float):
    """Render combined prediction, MobileNetV3 probabilities, and YOLOv8n detections."""
    label = res["final_label"]
    conf = res["final_confidence"]
    icon = CLASS_ICONS.get(label, "🔎")

    if conf < threshold:
        st.warning(
            f"### {icon} Uncertain: **{label}** ({conf:.1%})\n\n"
            f"Decision: **{res['resolution']}** (below {threshold:.0%} threshold)"
        )
    elif label == "Bird":
        st.success(f"### {icon} Final Prediction: **{label}** ({conf:.1%})\n\nDecision: **{res['resolution']}**")
    else:
        st.info(f"### {icon} Final Prediction: **{label}** ({conf:.1%})\n\nDecision: **{res['resolution']}**")

    m1, m2, m3 = st.columns(3)
    m1.metric("Final Confidence", f"{conf:.2%}")
    m2.metric("YOLO Detections", len(res["detections"]))
    m3.metric("Total Latency", f"{res['total_latency_ms']:.1f} ms")

    st.divider()
    c1, c2 = st.columns(2, gap="medium")

    with c1:
        mn = res["mobilenet"]
        mn_icon = CLASS_ICONS.get(mn["label"], "")
        st.markdown("#### MobileNetV3-Large")
        st.write(f"**Prediction:** {mn_icon} {mn['label']} (`{mn['confidence']:.2%}`) • `{mn['latency_ms']:.1f} ms`")
        for cls_name in ("Bird", "Drone"):
            p = mn["probabilities"][cls_name]
            st.caption(f"{CLASS_ICONS.get(cls_name, '')} {cls_name}: {p:.2%}")
            st.progress(min(max(float(p), 0.0), 1.0))
        if res["crop_image"] is not None:
            st.image(res["crop_image"], caption="YOLO crop fed to MobileNetV3", width=180)

    with c2:
        st.markdown("#### YOLOv8n Detector")
        st.write(f"**Inference:** `{res['yolo_ms']:.1f} ms`")
        if res["detections"]:
            for det in res["detections"][:5]:
                mapped = f" → **{det['mapped_label']}**" if det["mapped_label"] else ""
                st.write(f"- `{det['raw_label']}` ({det['confidence']:.1%}){mapped}")
        else:
            st.caption("No objects detected above the YOLO confidence threshold.")


def build_csv_bytes(rows: list[dict]) -> bytes:
    """Serialize batch prediction results to UTF-8 CSV bytes."""
    buf = io.StringIO()
    fieldnames = [
        "filename",
        "final_prediction",
        "final_confidence",
        "decision_source",
        "mobilenet_pred",
        "mobilenet_conf",
        "yolo_top_detection",
        "yolo_top_conf",
        "total_latency_ms",
    ]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Model Settings")

    mapping_choice = st.radio(
        "MobileNetV3 Class Mapping",
        options=[
            "0: Bird, 1: Drone (alphabetical)",
            "0: Drone, 1: Bird (swapped)",
        ],
        index=0,
        help="PyTorch ImageFolder assigns indices alphabetically (Bird=0, Drone=1). Swap if your training labels were reversed.",
    )
    class_names = ["Bird", "Drone"] if mapping_choice.startswith("0: Bird") else ["Drone", "Bird"]

    preprocess_mode = st.selectbox(
        "MobileNetV3 Preprocessing",
        options=[
            "Resize 256 + CenterCrop 224 (Standard)",
            "Direct Resize (224×224)",
        ],
        index=0,
    )

    use_yolo_crop = st.toggle(
        "Crop YOLO detection for MobileNetV3",
        value=True,
        help="When YOLOv8n finds an object, crop around it before running MobileNetV3-Large.",
    )

    map_aircraft_to_drone = st.toggle(
        "Map COCO airplane/kite → Drone",
        value=True,
        help="YOLOv8n (COCO) has a 'bird' class but no 'drone' class; drones are often detected as 'airplane' or 'kite'.",
    )

    yolo_conf = st.slider(
        "YOLOv8n Confidence Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
    )

    confidence_threshold = st.slider(
        "Final Confidence Threshold",
        min_value=0.50,
        max_value=0.99,
        value=0.60,
        step=0.01,
    )

    st.divider()
    st.subheader("📦 Loaded Models")
    for label_name, path in [
        ("MobileNetV3-Large", MOBILENET_PATH),
        ("YOLOv8n", YOLO_PATH),
    ]:
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            st.caption(f"**{label_name}:** `{path.name}` ({size_mb:.1f} MB)")
        else:
            st.error(f"Missing `{path.name}`")
    st.caption(f"**Compute Device:** {'CUDA GPU' if torch.cuda.is_available() else 'CPU'}")


# --- Main UI ---
st.title("🦅 Bird vs. Drone Classifier 🛸")
st.markdown(
    "Powered by **YOLOv8n** (`yolov8n.pt`) for object localization/detection and "
    "**MobileNetV3-Large** (`fine_tuned_aerial_model.pth`) for Bird vs. Drone classification."
)

if not MOBILENET_PATH.exists() or not YOLO_PATH.exists():
    st.stop()

mobilenet, yolo, device = load_models()
transform = build_transform(preprocess_mode)

tab_single, tab_batch = st.tabs(["📷 Single Image", "🗂️ Batch Classification"])

with tab_single:
    input_col, result_col = st.columns([1, 1.3], gap="large")

    with input_col:
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="single_uploader",
        )
        use_camera = st.toggle("Use webcam instead", value=False)
        camera_photo = st.camera_input("Take a photo") if use_camera else None

        active_file = camera_photo if use_camera else uploaded_file
        if active_file is not None:
            image = Image.open(active_file)
            result = predict_pipeline(
                image,
                mobilenet,
                yolo,
                device,
                transform,
                class_names,
                yolo_conf,
                use_yolo_crop,
                map_aircraft_to_drone,
            )
            st.image(
                result["annotated_image"],
                caption=f"YOLOv8n Detections — {getattr(active_file, 'name', 'Captured Image')}",
                use_container_width=True,
            )

    with result_col:
        if active_file is not None:
            render_results(result, confidence_threshold)
        else:
            st.info("Upload an image on the left to run YOLOv8n + MobileNetV3-Large.")

with tab_batch:
    batch_files = st.file_uploader(
        "Upload multiple images",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if batch_files:
        csv_rows = []
        results_list = []

        progress = st.progress(0, text="Running YOLOv8n + MobileNetV3-Large...")
        for idx, f in enumerate(batch_files):
            img = Image.open(f)
            res = predict_pipeline(
                img,
                mobilenet,
                yolo,
                device,
                transform,
                class_names,
                yolo_conf,
                use_yolo_crop,
                map_aircraft_to_drone,
            )
            results_list.append((f.name, res))
            top_det = res["detections"][0] if res["detections"] else None
            mn = res["mobilenet"]
            csv_rows.append(
                {
                    "filename": f.name,
                    "final_prediction": res["final_label"],
                    "final_confidence": f"{res['final_confidence']:.4f}",
                    "decision_source": res["resolution"],
                    "mobilenet_pred": mn["label"],
                    "mobilenet_conf": f"{mn['confidence']:.4f}",
                    "yolo_top_detection": top_det["raw_label"] if top_det else "none",
                    "yolo_top_conf": f"{top_det['confidence']:.4f}" if top_det else "0.0000",
                    "total_latency_ms": f"{res['total_latency_ms']:.2f}",
                }
            )
            progress.progress((idx + 1) / len(batch_files), text=f"Processed {idx + 1}/{len(batch_files)}")
        progress.empty()

        bird_count = sum(1 for _, r in results_list if r["final_label"] == "Bird")
        drone_count = len(results_list) - bird_count
        yolo_hits = sum(1 for _, r in results_list if r["detections"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Images", len(results_list))
        m2.metric("🦅 Birds", bird_count)
        m3.metric("🛸 Drones", drone_count)
        m4.metric("🎯 YOLO Detections", yolo_hits)

        st.download_button(
            label="⬇️ Download Results (CSV)",
            data=build_csv_bytes(csv_rows),
            file_name="bird_drone_yolo_mobilenet_predictions.csv",
            mime="text/csv",
        )

        st.divider()
        cols = st.columns(3)
        for idx, (fname, res) in enumerate(results_list):
            with cols[idx % 3]:
                st.image(res["annotated_image"], use_container_width=True)
                icon = CLASS_ICONS.get(res["final_label"], "")
                st.markdown(
                    f"**{fname}**  \n"
                    f"{icon} **{res['final_label']}** ({res['final_confidence']:.1%})  \n"
                    f"<small>{res['resolution']}</small>",
                    unsafe_allow_html=True,
                )
    else:
        st.info("Upload two or more images to classify them and export a CSV.")
