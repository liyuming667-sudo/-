import math
from typing import Any, Dict, List, Tuple


class VehicleTracker:
    def __init__(
        self,
        fps: float = 30.0,
        max_history: int = 10,
        img_w: int = 640,
        img_h: int = 640,
        alpha: float = 0.10,
        compact_output: bool = True,
    ):
        """
        Track objects detected by a fine-tuned traffic model.

        Expected class ids follow the project dataset:
            0: car
            1: truck_bus
            2: non_motor
            3: pedestrian
            4: lane_line
            5: zebra_crossing
        """
        self.fps = fps
        self.max_history = max_history
        self.img_w = img_w
        self.img_h = img_h
        self.alpha = alpha
        self.compact_output = compact_output

        self.prev_centers: Dict[int, Tuple[float, float]] = {}
        self.history: Dict[int, List[Tuple[float, float]]] = {}

        self.project_class_names = {
            0: "car",
            1: "truck_bus",
            2: "non_motor",
            3: "pedestrian",
            4: "lane_line",
            5: "zebra_crossing",
        }

    def reset(self):
        """Clear cached centers and track histories."""
        self.prev_centers.clear()
        self.history.clear()

    def _xyxyn_to_xyxy_640(
        self,
        x1n: float,
        y1n: float,
        x2n: float,
        y2n: float,
    ) -> Tuple[float, float, float, float]:
        """Convert normalized coordinates into the configured image space."""
        x1 = x1n * self.img_w
        y1 = y1n * self.img_h
        x2 = x2n * self.img_w
        y2 = y2n * self.img_h
        return x1, y1, x2, y2

    @staticmethod
    def _xyxy_to_xywh(x1: float, y1: float, x2: float, y2: float) -> List[float]:
        w = x2 - x1
        h = y2 - y1
        return [x1, y1, w, h]

    @staticmethod
    def _compute_center(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        return cx, cy

    def _correct_pixel_velocity(
        self,
        vx: float,
        vy: float,
        cx: float,
        cy: float,
    ) -> Tuple[float, float, float]:
        """
        Apply a position-aware correction to pixel velocity.

        Objects closer to image borders receive a stronger correction.
        """
        cx0 = self.img_w / 2.0
        cy0 = self.img_h / 2.0

        rx = (cx - cx0) / (self.img_w / 2.0)
        ry = (cy - cy0) / (self.img_h / 2.0)
        r2 = rx * rx + ry * ry

        k = 1.0 + self.alpha * r2

        vx_corr = vx * k
        vy_corr = vy * k
        speed_corr = math.sqrt(vx_corr ** 2 + vy_corr ** 2)

        return vx_corr, vy_corr, speed_corr

    def _update_history(self, track_id: int, center: Tuple[float, float]):
        if track_id not in self.history:
            self.history[track_id] = []

        self.history[track_id].append(center)

        if len(self.history[track_id]) > self.max_history:
            self.history[track_id] = self.history[track_id][-self.max_history:]

    def _map_model_cls(self, model_cls_id: int) -> int | None:
        """Return the class id directly for a fine-tuned project model."""
        if model_cls_id in self.project_class_names:
            return model_cls_id
        return None

    def get_tracks(self, boxes) -> Dict[int, Dict[str, Any]]:
        """Convert detector outputs into per-track dictionaries."""
        track_dict: Dict[int, Dict[str, Any]] = {}

        if boxes is None:
            return track_dict

        if getattr(boxes, "id", None) is None:
            return track_dict

        xyxyn_list = boxes.xyxyn.cpu().tolist()
        cls_list = boxes.cls.cpu().tolist()
        conf_list = boxes.conf.cpu().tolist()
        id_list = boxes.id.int().cpu().tolist()

        current_centers: Dict[int, Tuple[float, float]] = {}

        for i in range(len(id_list)):
            track_id = int(id_list[i])
            raw_cls_id = int(cls_list[i])
            conf = float(conf_list[i])

            mapped_cls_id = self._map_model_cls(raw_cls_id)
            if mapped_cls_id is None:
                continue

            x1n, y1n, x2n, y2n = xyxyn_list[i]
            x1, y1, x2, y2 = self._xyxyn_to_xyxy_640(x1n, y1n, x2n, y2n)
            box_xywh = self._xyxy_to_xywh(x1, y1, x2, y2)
            cx, cy = self._compute_center(x1, y1, x2, y2)

            vx, vy = 0.0, 0.0
            if track_id in self.prev_centers:
                prev_cx, prev_cy = self.prev_centers[track_id]
                vx = (cx - prev_cx) * self.fps
                vy = (cy - prev_cy) * self.fps

            speed = math.sqrt(vx ** 2 + vy ** 2)
            vx_corr, vy_corr, speed_corr = self._correct_pixel_velocity(vx, vy, cx, cy)

            current_center = (cx, cy)
            self._update_history(track_id, current_center)

            if self.compact_output:
                track_dict[track_id] = {
                    "box": box_xywh,
                    "cls": mapped_cls_id,
                    "speed": speed_corr,
                }
            else:
                class_name = self.project_class_names.get(
                    mapped_cls_id, f"class_{mapped_cls_id}"
                )
                track_dict[track_id] = {
                    "box": box_xywh,
                    "cls": mapped_cls_id,
                    "class_name": class_name,
                    "raw_cls": raw_cls_id,
                    "raw_class_name": class_name,
                    "conf": conf,
                    "center": [cx, cy],
                    "velocity": [vx, vy],
                    "speed": speed,
                    "velocity_corrected": [vx_corr, vy_corr],
                    "speed_corrected": speed_corr,
                    "history": [[p[0], p[1]] for p in self.history[track_id]],
                }

            current_centers[track_id] = current_center

        self.prev_centers = current_centers
        return track_dict
