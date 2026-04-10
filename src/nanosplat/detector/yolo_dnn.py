"""
NanoSplat :: YOLOv8n detector via OpenCV DNN (no ultralytics).

One-time ONNX export (run on any machine with ultralytics installed):
    python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=320, simplify=True)"
    mv yolov8n.onnx models/yolov8n.onnx
"""
import cv2
import numpy as np
from typing import Optional, Tuple

# Matches ultralytics self._detector.names order exactly
COCO_NAMES = [
    "person","bicycle","car","motorcycle","airplane","bus","train","truck",
    "boat","traffic light","fire hydrant","stop sign","parking meter","bench",
    "bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe",
    "backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard",
    "sports ball","kite","baseball bat","baseball glove","skateboard","surfboard",
    "tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl",
    "banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza",
    "donut","cake","chair","couch","potted plant","bed","dining table","toilet",
    "tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven",
    "toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear",
    "hair drier","toothbrush",
]
NAME_TO_ID = {name: idx for idx, name in enumerate(COCO_NAMES)}


class YOLOv8nDNN:
    def __init__(self, model_path: str, conf_thresh: float = 0.35, input_size: int = 320):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.conf = conf_thresh
        self.sz = input_size
        # Expose .names dict so _detect() code needs zero changes
        self.names = {idx: name for idx, name in enumerate(COCO_NAMES)}

    def __call__(self, frame_bgr: np.ndarray, classes=None, conf=0.35,
                 verbose=False, imgsz=320) -> list:
        """
        Mimics ultralytics YOLO(frame, classes=[cid], conf=...) return shape.
        Returns a list with one FakeResult object containing .boxes.
        """
        h, w = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            frame_bgr, 1/255.0, (self.sz, self.sz), swapRB=True, crop=False
        )
        self.net.setInput(blob)
        raw = self.net.forward()[0]   # (84, 8400) or (1, 84, 8400)
        if raw.ndim == 3:
            raw = raw[0]
        preds = raw.T                 # → (8400, 84): [cx, cy, w, h, cls0..cls79]

        cls_scores = preds[:, 4:]
        best_cls = cls_scores.argmax(axis=1)
        best_conf = cls_scores[np.arange(len(preds)), best_cls]

        # Filter by class whitelist and confidence
        mask = best_conf > conf
        if classes:
            cls_mask = np.zeros(len(preds), dtype=bool)
            for cid in classes:
                cls_mask |= (best_cls == cid)
            mask &= cls_mask

        boxes = []
        sx, sy = w / self.sz, h / self.sz
        for i in np.where(mask)[0]:
            cx, cy, bw, bh = preds[i, :4]
            x1 = (cx - bw/2) * sx
            y1 = (cy - bh/2) * sy
            x2 = (cx + bw/2) * sx
            y2 = (cy + bh/2) * sy
            boxes.append(_FakeBox(
                xyxy=[x1, y1, x2, y2],
                conf=best_conf[i]
            ))

        return [_FakeResult(boxes)]


class _FakeBox:
    """Matches ultralytics box interface used in ObjectExtractor._detect()."""
    def __init__(self, xyxy, conf):
        self.xyxy = [xyxy]           # .xyxy[0] → [x1,y1,x2,y2]
        self.conf = [conf]           # .conf[0] → float

    def cpu(self): return self
    def numpy(self): return np.array(self.xyxy[0])


class _FakeResult:
    def __init__(self, boxes): self.boxes = boxes