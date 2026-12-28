"""Evaluation-only caution from the current dashboard RGB image."""
import cv2


# Single-encounter segment risk from the archived seed 84610 recording.
VAN_CAUTION_M = 0.6504603566814319
VAN_CONFIDENCE = 0.25
VAN_CLASS = 564
DASHBOARD_SIZE = (640, 320)


def van_memory_input(van_score, traffic):
    """Give the live pedestrian conflict priority, as persistent memory does."""
    return VAN_CAUTION_M if van_score >= VAN_CONFIDENCE and not traffic.pedestrian_id else 0.0


class VanDetector:
    """Read the Van score from the 601-class Open Images V7 YOLOv8 export."""
    def __init__(self, model_path):
        self.net = cv2.dnn.readNetFromONNX(str(model_path))

    def score(self, rgb):
        width, height = DASHBOARD_SIZE
        if rgb.shape != (height, width, 3):
            raise ValueError(f"Expected a {width} × {height} RGB dashboard frame")
        pad = (width - height) // 2
        square = cv2.copyMakeBorder(rgb, pad, pad, 0, 0, cv2.BORDER_CONSTANT,
                                   value=(114, 114, 114))
        self.net.setInput(cv2.dnn.blobFromImage(square, scalefactor=1 / 255))
        predictions = self.net.forward()
        if predictions.ndim != 3 or predictions.shape[:2] != (1, 605):
            raise ValueError(f"Unexpected detector output shape {predictions.shape}")
        return float(predictions[0, 4 + VAN_CLASS].max())
