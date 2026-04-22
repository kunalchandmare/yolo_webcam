import cv2
import torch
from ultralytics import YOLO

# Default pretrained YOLO model.
# You can replace this with your own trained weights later, e.g. "best.pt".
MODEL_NAME = "yolo26n.pt"

# We only want to detect a subset of COCO classes for this project.
# COCO class IDs used here:
# 0  -> person
# 41 -> cup
# 47 -> apple
# 56 -> chair
# 63 -> laptop
# 67 -> cell phone
# 73 -> book
SELECTED_CLASS_IDS = [0, 41, 47, 56, 63, 67, 73]
SELECTED_CLASS_NAMES = ["person", "cup", "apple", "chair", "laptop", "cell phone", "book"]


def get_available_devices():
    """
    Return the list of devices that the app can use for inference.

    We always include CPU.
    If CUDA is available, we also add each visible GPU as cuda:0, cuda:1, ...

    Example return values:
    - ["cpu"]
    - ["cpu", "cuda:0"]
    - ["cpu", "cuda:0", "cuda:1"]
    """
    devices = ["cpu"]
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            devices.append(f"cuda:{idx}")
    return devices


def get_default_device():
    """
    Choose the default inference device.

    If a CUDA GPU is available, use the first GPU.
    Otherwise, fall back to CPU.
    """
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def get_device_info():
    """
    Return useful device information for the UI or debugging.

    This can be shown in Streamlit so you know whether the app is using CPU
    or GPU, and which GPU names are available.
    """
    info = {
        "default_device": get_default_device(),
        "available_devices": get_available_devices(),
        "cuda_available": torch.cuda.is_available(),
        "gpu_names": [],
    }

    if torch.cuda.is_available():
        info["gpu_names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]

    return info


def load_model(model_name: str = MODEL_NAME, device: str | None = None):
    """
    Load the YOLO model and move it to the selected device.

    Parameters
    ----------
    model_name : str
        Model weights file, for example "yolo26n.pt".
    device : str | None
        Target device, e.g. "cpu" or "cuda:0".
        If None, the function automatically uses the default device.

    Returns
    -------
    tuple
        (model, selected_device)
    """
    selected_device = device or get_default_device()
    model = YOLO(model_name)

    # Move model weights to CPU or GPU.
    # This is where the heavy neural network computation will run.
    model.to(selected_device)

    return model, selected_device


def run_inference(model, frame, conf: float = 0.25, iou: float = 0.45, device: str | None = None):
    """
    Run YOLO inference on one video frame and return:
    1. the annotated frame (boxes + labels already drawn by YOLO), and
    2. a Python list of structured detection dictionaries.

    Parameters
    ----------
    model : YOLO
        Loaded Ultralytics YOLO model.
    frame : np.ndarray
        One OpenCV frame in BGR format.
    conf : float
        Confidence threshold. Lower values keep more detections.
    iou : float
        IoU threshold used in suppression / duplicate filtering.
    device : str | None
        Inference device. If None, reuse the model's current device.
    """

    # If the caller does not provide a device, reuse the device selected when
    # the model was loaded. This keeps inference consistent.
    # We keep an explicit fallback to CPU in case model.device is not available
    # as an attribute in some future version or wrapper.
    selected_device = device or getattr(model, "device", "cpu")
    selected_device = str(selected_device)

    # Run prediction on the frame.
    # Important: this is the part that uses GPU when selected_device is cuda:0.
    results = model.predict(
        source=frame,
        conf=conf,
        iou=iou,
        classes=SELECTED_CLASS_IDS,
        device=selected_device,
        verbose=False,
    )

    # We passed a single frame, so Ultralytics returns one Results object.
    result = results[0]

    # result.plot() returns a frame with boxes and labels already drawn.
    # This is convenient for quick display in Streamlit.
    annotated_frame = result.plot()

    # We will build a clean Python structure so the Streamlit app can display
    # a table, export data later, or apply extra logic.
    detections = []

    # Some tasks/models may not produce result.boxes, so we guard against None.
    if result.boxes is not None and len(result.boxes) > 0:
        # These three tensors come from the YOLO result object:
        # - xyxy: bounding boxes as [x1, y1, x2, y2]
        # - conf: confidence score for each detection
        # - cls : class id for each detection
        #
        # Why .cpu() is still needed even when we use GPU inference:
        # ---------------------------------------------------------
        # The model may run on GPU, and the output tensors may also live on GPU.
        # Python lists, JSON export, pandas tables, and many OpenCV-style
        # post-processing steps are CPU-side operations.
        #
        # .cpu()   -> move tensor data from GPU memory to CPU memory
        # .tolist() -> convert PyTorch tensor into a normal Python list
        #
        # So GPU is used for the heavy math, and CPU is used for lightweight
        # post-processing / display logic.
        boxes_xyxy = result.boxes.xyxy.cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()
        class_ids = result.boxes.cls.cpu().tolist()

        # Zip the parallel lists together so each loop iteration handles one box.
        for box, score, class_id in zip(boxes_xyxy, confidences, class_ids):
            class_id = int(class_id)

            detections.append(
                {
                    # Numeric class id, e.g. 0 for person.
                    "class_id": class_id,

                    # Human-readable class name from the model's name mapping.
                    "class_name": model.names[class_id],

                    # Confidence score as a normal Python float.
                    "confidence": float(score),

                    # Bounding box corners.
                    # x1, y1 = top-left corner
                    # x2, y2 = bottom-right corner
                    "bbox": {
                        "x1": int(box[0]),
                        "y1": int(box[1]),
                        "x2": int(box[2]),
                        "y2": int(box[3]),
                    },
                }
            )

    return annotated_frame, detections


def open_webcam(camera_index: int = 0):
    """
    Open the webcam using OpenCV.

    camera_index=0 usually means the default webcam.
    If you have multiple cameras, try 1, 2, ...
    """
    return cv2.VideoCapture(camera_index)