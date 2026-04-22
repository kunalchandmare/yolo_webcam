import time

import streamlit as st

from inference import SELECTED_CLASS_NAMES, load_model, open_webcam, run_inference

st.set_page_config(page_title="YOLO26 Webcam Detection", layout="wide")
st.title("YOLO26 Webcam Object Detection")
st.write("Detecting only: " + ", ".join(SELECTED_CLASS_NAMES))

@st.cache_resource
def get_model():
    return load_model()

model = get_model()[0]

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05)
    iou = st.slider("IoU threshold", 0.10, 0.90, 0.45, 0.05)
    camera_index = st.number_input("Camera index", min_value=0, max_value=10, value=0, step=1)
    start = st.button("Start webcam")
    stop = st.button("Stop")

if "run" not in st.session_state:
    st.session_state.run = False

if start:
    st.session_state.run = True
if stop:
    st.session_state.run = False

frame_placeholder = st.empty()
info_placeholder = st.empty()
detail_placeholder = st.empty()

if st.session_state.run:
    cap = open_webcam(int(camera_index))

    if not cap.isOpened():
        st.error("Could not open webcam. Try another camera index.")
        st.session_state.run = False
    else:
        while st.session_state.run:
            ret, frame = cap.read()
            if not ret:
                st.warning("Failed to read a frame from webcam.")
                break

            annotated_frame, detections = run_inference(model, frame, conf=conf, iou=iou)
            frame_placeholder.image(annotated_frame, channels="BGR", use_container_width=True)

            if detections:
                names = sorted({det["class_name"] for det in detections})
                info_placeholder.info("Detected: " + ", ".join(names))
                detail_placeholder.dataframe(
                    [
                        {
                            "class": det["class_name"],
                            "confidence": round(det["confidence"], 3),
                            "x1": det["bbox"]["x1"],
                            "y1": det["bbox"]["y1"],
                            "x2": det["bbox"]["x2"],
                            "y2": det["bbox"]["y2"],
                        }
                        for det in detections
                    ],
                    use_container_width=True,
                )
            else:
                info_placeholder.info("Detected: none")
                detail_placeholder.empty()

            time.sleep(0.01)

        cap.release()
else:
    st.info("Click 'Start webcam' to begin live YOLO26 inference.")

st.markdown(
    """
    ### Run
    - Keep `app.py` and `inference.py` in the same folder
    - Run: `streamlit run app.py`
    """
)