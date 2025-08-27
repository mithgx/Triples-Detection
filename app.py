import os
import cv2
import numpy as np
import streamlit as st
from pathlib import Path
from ultralytics import YOLO
import tempfile


# ------------------------
# Configuration
# ------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results" / "triples_notebook"
EXPORT_DIR = RESULTS_DIR / "exported_model"

DEFAULT_WEIGHTS = "yolov8n.pt"
SAVED_WEIGHTS = EXPORT_DIR / "model.pt"

PERSON_CLASS_NAME = "person"
PERSON_CLASS_ID = 0
TWO_WHEELER_CLASSES = {"motorcycle", "bicycle"}

CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5


# ------------------------
# Utilities
# ------------------------
def load_model() -> YOLO:
    weights_path = str(SAVED_WEIGHTS) if SAVED_WEIGHTS.exists() else DEFAULT_WEIGHTS
    model = YOLO(weights_path)
    return model


def box_contains_point(box_xyxy, cx, cy) -> bool:
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    return (cx >= x1) and (cx <= x2) and (cy >= y1) and (cy <= y2)


def analyze_frame(model: YOLO, frame_bgr: np.ndarray):
    results = model.predict(source=frame_bgr, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD, imgsz=640, verbose=False)
    det = results[0]
    names = det.names

    vehicles = []  # {id, cls_name, box}
    persons = []   # {id, box}

    if det.boxes is not None and det.boxes.cls is not None:
        xyxy = det.boxes.xyxy.cpu().numpy()
        cls_ids = det.boxes.cls.cpu().numpy().astype(int)
        confs = det.boxes.conf.cpu().numpy()
        for i, (box, cls_id, conf) in enumerate(zip(xyxy, cls_ids, confs)):
            cls_name = names.get(int(cls_id), "")
            if cls_name == PERSON_CLASS_NAME or int(cls_id) == PERSON_CLASS_ID:
                persons.append({"id": i, "box": box, "conf": float(conf)})
            elif cls_name in TWO_WHEELER_CLASSES:
                vehicles.append({"id": i, "cls_name": cls_name, "box": box, "conf": float(conf)})

    # Assign persons to vehicles by center-in-vehicle rule
    vehicle_to_people = {v["id"]: [] for v in vehicles}
    for person in persons:
        x1, y1, x2, y2 = person["box"].astype(int)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        assigned = None
        for v in vehicles:
            if box_contains_point(v["box"], cx, cy):
                assigned = v["id"]
                break
        if assigned is not None:
            vehicle_to_people[assigned].append(person)

    # Annotate frame
    annotated = frame_bgr.copy()
    summary = []
    for v in vehicles:
        x1, y1, x2, y2 = v["box"].astype(int)
        people_count = len(vehicle_to_people.get(v["id"], []))
        status = "valid" if people_count <= 2 else "invalid"
        color = (0, 200, 0) if status == "valid" else (0, 0, 255)
        label = f"{v['cls_name']} people:{people_count} {status}"
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        for person in vehicle_to_people.get(v["id"], []):
            px1, py1, px2, py2 = person["box"].astype(int)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (255, 215, 0), 2)

        summary.append({
            "vehicle_class": v["cls_name"],
            "people_count": int(people_count),
            "status": status,
        })

    return annotated, summary


# ------------------------
# Streamlit App
# ------------------------
st.set_page_config(page_title="2-Wheeler Triples Check", layout="wide")
st.title("2-Wheeler Triples Checker")
st.caption("Detect people on two-wheelers (motorcycle, bicycle) and flag valid (≤2) or invalid.")

@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()

model = get_model()

tab_img, tab_vid = st.tabs(["Image", "Video"])

with tab_img:
    st.subheader("Image Upload")
    img_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="img_upl")
    if img_file is not None:
        file_bytes = np.frombuffer(img_file.read(), np.uint8)
        frame_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if frame_bgr is None:
            st.error("Failed to read the uploaded image.")
        else:
            annotated_bgr, summary = analyze_frame(model, frame_bgr)
            col1, col2 = st.columns(2)
            with col1:
                st.image(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), caption="Original", use_column_width=True)
            with col2:
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), caption="Annotated", use_column_width=True)

            st.write("Detections:")
            if summary:
                st.table(summary)
            else:
                st.info("No two-wheelers detected.")

with tab_vid:
    st.subheader("Video Upload")
    vid_file = st.file_uploader("Upload video", type=["mp4", "mov", "avi", "mkv"], key="vid_upl")
    if vid_file is not None:
        # Save to temp file
        tdir = tempfile.mkdtemp()
        in_path = os.path.join(tdir, vid_file.name)
        with open(in_path, "wb") as f:
            f.write(vid_file.read())

        cap = cv2.VideoCapture(in_path)
        if not cap.isOpened():
            st.error("Failed to open the uploaded video.")
        else:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_path = os.path.join(tdir, "annotated.mp4")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

            progress = st.progress(0)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                annotated_bgr, _ = analyze_frame(model, frame)
                writer.write(annotated_bgr)
                frame_idx += 1
                if frame_idx % 5 == 0:
                    progress.progress(min(frame_idx / max(total, 1), 1.0))

            cap.release()
            writer.release()

            st.video(out_path)
            with open(out_path, "rb") as f:
                st.download_button("Download annotated video", f, file_name="annotated.mp4", mime="video/mp4")


