from pathlib import Path

from ..config import INFERENCE_SETTINGS, ROOT

CLASS_NAMES = {0: 'motorbike', 1: 'car', 2: 'bus', 3: 'truck'}
PCU_WEIGHTS = {0: 0.25, 1: 1.0, 2: 2.0, 3: 2.5}
DEFAULT_COCO_TO_ITS = {3: 0, 2: 1, 5: 2, 7: 3}
ITS_NAME_ALIASES = {
    'motorbike': 0, 'motorcycle': 0, 'motorbike/motorcycle': 0,
    'car': 1, 'bus': 2, 'truck': 3,
}


class VehicleDetector:
    """Open-source Ultralytics YOLO/RT-DETR wrapper supporting 4-class ITS or COCO weights."""

    def __init__(self, weights=None, conf=None, iou=None, imgsz=None):
        cfg = INFERENCE_SETTINGS.get('detector', {})
        raw_weights = weights or cfg.get('weights', 'yolo11n.pt')
        w_path = Path(raw_weights)
        if not w_path.is_absolute() and (ROOT / w_path).exists():
            raw_weights = str(ROOT / w_path)
        self.weights = str(raw_weights)
        self.conf = float(conf if conf is not None else cfg.get('conf', 0.25))
        self.iou = float(iou if iou is not None else cfg.get('iou', 0.45))
        self.imgsz = int(imgsz if imgsz is not None else cfg.get('imgsz', 640))
        if not 0.0 < self.conf <= 1.0:
            raise ValueError('conf must be in (0, 1]')
        raw_map = cfg.get('coco_to_its', DEFAULT_COCO_TO_ITS)
        self.coco_to_its = {int(k): int(v) for k, v in raw_map.items()}
        from ultralytics import YOLO
        self.is_onnx = str(self.weights).lower().endswith('.onnx')
        self.model = YOLO(self.weights, task='detect') if self.is_onnx else YOLO(self.weights)
        self.class_map = None

    def _class_mapping(self, names):
        if len(names) != 4:
            return self.coco_to_its
        pairs = names.items() if isinstance(names, dict) else enumerate(names)
        mapped = {}
        for raw_id, name in pairs:
            key = str(name).strip().lower()
            if key not in ITS_NAME_ALIASES:
                raise ValueError(f'unknown ITS detector class: {name}')
            mapped[int(raw_id)] = ITS_NAME_ALIASES[key]
        if set(mapped.values()) != set(CLASS_NAMES):
            raise ValueError('ITS detector must contain exactly one of each vehicle class')
        return mapped

    def _parse_result(self, result):
        detections = []
        if self.class_map is None:
            self.class_map = self._class_mapping(result.names)
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return detections
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        xywhn = boxes.xywhn.tolist()
        xyxy = boxes.xyxy.tolist()
        confs = boxes.conf.tolist()
        clss = boxes.cls.int().tolist()
        for raw_cls, conf, norm_box, pix_box, track_id in zip(clss, confs, xywhn, xyxy, ids):
            its_cls = self.class_map.get(int(raw_cls))
            if its_cls is None:
                continue
            xc, yc, w, h = (float(v) for v in norm_box)
            x1, y1, x2, y2 = (float(v) for v in pix_box)
            detections.append({
                'class_id': its_cls,
                'class_name': CLASS_NAMES[its_cls],
                'x_center': xc,
                'y_center': yc,
                'width': w,
                'height': h,
                'x1': x1,
                'y1': y1,
                'x2': x2,
                'y2': y2,
                'confidence': float(conf),
                'track_id': int(track_id) if track_id is not None else None,
            })
        return detections

    def detect(self, image_or_frame):
        result = self.model.predict(
            image_or_frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            verbose=False,
        )[0]
        return self._parse_result(result)

    def track(self, frame, tracker='bytetrack.yaml', persist=True):
        result = self.model.track(
            frame,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            tracker=tracker,
            persist=persist,
            verbose=False,
        )[0]
        return self._parse_result(result)
