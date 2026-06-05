# modules/analysis.py
import math


class BehaviorAnalyzer:
    def __init__(self):
        # ===== 可调参数 =====
        self.lane_warning_dist = 20
        self.reverse_min_move = 8
        self.overspeed_threshold = 120
        self.collision_distance = 80
        self.collision_speed_sum = 80

        # 历史轨迹
        self.history = {}  # track_id -> [(cx, cy), ...]

        # 默认主方向
        self.main_direction = "up"

        # 类别映射，可按你们项目改
        self.cls_map = {
            0: "car",
            1: "truck_bus",
            2: "non_motor",
            3: "pedestrian",
            8: "car"
        }

    def analyze(self, lanes, vehicles):
        """
        lanes: dict
        vehicles: list[dict] 或 dict

        返回:
            alerts: list[dict]
        """
        alerts = []

        # 1. 统一 vehicles 格式
        normalized_vehicles = self._normalize_vehicles(vehicles)

        # 2. 更新轨迹历史
        for v in normalized_vehicles:
            tid = v.get("id")
            center = v.get("center")
            if tid is None or center is None:
                continue

            if tid not in self.history:
                self.history[tid] = []

            self.history[tid].append(center)

            if len(self.history[tid]) > 15:
                self.history[tid] = self.history[tid][-15:]

        # 3. 单目标规则
        for v in normalized_vehicles:
            alerts.extend(self._check_single_vehicle_rules(v, lanes))

        # 4. 双目标规则
        alerts.extend(self._check_collision_risk(normalized_vehicles))

        return alerts

    # =========================
    # 数据规范化
    # =========================
    def _normalize_vehicles(self, vehicles):
        """
        支持：
        1) list[dict]
        2) dict[id] = info
        """
        normalized = []

        if vehicles is None:
            return normalized

        # 情况1：vehicles 是 list
        if isinstance(vehicles, list):
            for item in vehicles:
                if not isinstance(item, dict):
                    continue
                normalized_item = self._normalize_vehicle_item(item)
                if normalized_item is not None:
                    normalized.append(normalized_item)

        # 情况2：vehicles 是 dict
        elif isinstance(vehicles, dict):
            for track_id, info in vehicles.items():
                if not isinstance(info, dict):
                    continue
                temp = dict(info)
                if "id" not in temp:
                    temp["id"] = track_id
                normalized_item = self._normalize_vehicle_item(temp)
                if normalized_item is not None:
                    normalized.append(normalized_item)

        return normalized

    def _normalize_vehicle_item(self, item):
        tid = item.get("id")
        box = item.get("box")
        center = item.get("center")
        speed = item.get("speed", 0)
        cls_name = item.get("cls_name")
        cls_id = item.get("cls")

        # 兼容字符串数字
        try:
            if tid is not None:
                tid = int(tid)
        except:
            pass

        # 处理 speed
        try:
            speed = float(speed)
        except:
            speed = 0.0

        # 有些日志里 speed 可能是负值，通常代表方向，不代表“慢”
        # 做风险判断时一般取绝对值更合理
        speed = abs(speed)

        # 处理类别
        if cls_name is None:
            if cls_id is not None:
                try:
                    cls_id = int(cls_id)
                    cls_name = self.cls_map.get(cls_id, f"class_{cls_id}")
                except:
                    cls_name = "unknown"
            else:
                cls_name = "unknown"

        # 处理 center
        if center is None and box is not None:
            center = self._get_center_from_box(box)

        if center is not None:
            center = (float(center[0]), float(center[1]))

        return {
            "id": tid,
            "box": box,
            "center": center,
            "speed": speed,
            "cls_name": cls_name
        }

    def _get_center_from_box(self, box):
        """
        默认按 [x, y, w, h] 处理
        如果你们后续确认是 [x1, y1, x2, y2]，再改这里即可
        """
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            return None

        x, y, w, h = box
        try:
            x, y, w, h = float(x), float(y), float(w), float(h)
        except:
            return None

        cx = x + w / 2
        cy = y + h / 2
        return (cx, cy)

    # =========================
    # 单目标规则
    # =========================
    def _check_single_vehicle_rules(self, vehicle, lanes):
        alerts = []

        tid = vehicle.get("id")
        cls_name = vehicle.get("cls_name", "unknown")
        center = vehicle.get("center")
        speed = vehicle.get("speed", 0)

        if center is None:
            return alerts

        lane_lines = lanes.get("lane_lines", []) if isinstance(lanes, dict) else []
        zebra_polygons = lanes.get("zebra_crossings", []) if isinstance(lanes, dict) else []

        # A. 压线 / 越线
        min_dist = self._min_distance_to_lines(center, lane_lines)
        if min_dist is not None and min_dist < self.lane_warning_dist:
            alerts.append({
                "type": "lane_violation",
                "track_id": tid,
                "message": f"目标 {tid} 疑似压线/越线",
                "level": "medium"
            })

        # B. 机动车占用斑马线
        if cls_name in ["car", "truck_bus"]:
            if self._point_in_any_polygon(center, zebra_polygons):
                alerts.append({
                    "type": "zebra_occupation",
                    "track_id": tid,
                    "message": f"机动车 {tid} 进入斑马线区域",
                    "level": "high"
                })

        # C. 非机动车进入敏感区域
        if cls_name == "non_motor":
            if self._point_in_any_polygon(center, zebra_polygons):
                alerts.append({
                    "type": "non_motor_abnormal",
                    "track_id": tid,
                    "message": f"非机动车 {tid} 进入敏感区域",
                    "level": "medium"
                })

        # D. 逆行
        if self._is_reverse(vehicle):
            alerts.append({
                "type": "reverse_driving",
                "track_id": tid,
                "message": f"目标 {tid} 疑似逆行",
                "level": "high"
            })

        # E. 超速/高速风险
        if speed > self.overspeed_threshold:
            alerts.append({
                "type": "overspeed_risk",
                "track_id": tid,
                "message": f"目标 {tid} 相对速度偏高 ({speed:.2f})",
                "level": "medium"
            })

        return alerts

    # =========================
    # 双目标规则
    # =========================
    def _check_collision_risk(self, vehicles):
        alerts = []
        n = len(vehicles)

        for i in range(n):
            for j in range(i + 1, n):
                v1 = vehicles[i]
                v2 = vehicles[j]

                c1 = v1.get("center")
                c2 = v2.get("center")
                if c1 is None or c2 is None:
                    continue

                d = self._distance(c1, c2)
                if d > self.collision_distance:
                    continue

                s1 = v1.get("speed", 0) or 0
                s2 = v2.get("speed", 0) or 0
                approaching = self._is_approaching(v1.get("id"), v2.get("id"))

                if approaching and (s1 + s2) > self.collision_speed_sum:
                    level = "high" if d < self.collision_distance * 0.6 else "medium"
                    alerts.append({
                        "type": "collision_risk",
                        "track_id": [v1.get("id"), v2.get("id")],
                        "message": f"目标 {v1.get('id')} 与 {v2.get('id')} 存在碰撞风险",
                        "level": level
                    })

        return alerts

    # =========================
    # 逆行判断
    # =========================
    def _is_reverse(self, vehicle):
        tid = vehicle.get("id")
        if tid not in self.history or len(self.history[tid]) < 2:
            return False

        p1 = self.history[tid][-2]
        p2 = self.history[tid][-1]

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        if math.hypot(dx, dy) < self.reverse_min_move:
            return False

        if self.main_direction == "up":
            return dy > 0
        elif self.main_direction == "down":
            return dy < 0
        elif self.main_direction == "left":
            return dx > 0
        elif self.main_direction == "right":
            return dx < 0

        return False

    # =========================
    # 是否接近
    # =========================
    def _is_approaching(self, id1, id2):
        if id1 not in self.history or id2 not in self.history:
            return False
        if len(self.history[id1]) < 2 or len(self.history[id2]) < 2:
            return False

        p1_prev, p1_now = self.history[id1][-2], self.history[id1][-1]
        p2_prev, p2_now = self.history[id2][-2], self.history[id2][-1]

        d_prev = self._distance(p1_prev, p2_prev)
        d_now = self._distance(p1_now, p2_now)

        return d_now < d_prev

    # =========================
    # 几何工具
    # =========================
    def _distance(self, p1, p2):
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _min_distance_to_lines(self, point, lines):
        if not lines:
            return None

        min_dist = float("inf")
        for line in lines:
            if len(line) < 2:
                continue
            for i in range(len(line) - 1):
                d = self._point_to_segment_distance(point, line[i], line[i + 1])
                min_dist = min(min_dist, d)

        return min_dist if min_dist != float("inf") else None

    def _point_to_segment_distance(self, p, a, b):
        px, py = p
        ax, ay = a
        bx, by = b

        abx = bx - ax
        aby = by - ay
        apx = px - ax
        apy = py - ay

        ab_len2 = abx * abx + aby * aby
        if ab_len2 == 0:
            return self._distance(p, a)

        t = (apx * abx + apy * aby) / ab_len2
        t = max(0, min(1, t))

        closest = (ax + t * abx, ay + t * aby)
        return self._distance(p, closest)

    def _point_in_any_polygon(self, point, polygons):
        for poly in polygons:
            if self._point_in_polygon(point, poly):
                return True
        return False

    def _point_in_polygon(self, point, polygon):
        x, y = point
        inside = False
        n = len(polygon)
        if n < 3:
            return False

        for i in range(n):
            x1, y1 = polygon[i]
            x2, y2 = polygon[(i + 1) % n]

            if (y1 > y) != (y2 > y):
                xinters = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-6) + x1
                if x < xinters:
                    inside = not inside

        return inside
    

if __name__ == "__main__":
    lanes = {
        "lane_lines": [
            [(300, 100), (300, 500)],
            [(500, 100), (500, 500)]
        ],
        "zebra_crossings": [
            [(320, 220), (480, 220), (480, 300), (320, 300)]
        ]
    }

    vehicles_frame_1 = [
        {"id": 1, "cls_name": "car", "center": (350, 250), "speed": 130},
        {"id": 2, "cls_name": "car", "center": (360, 330), "speed": 60},
        {"id": 3, "cls_name": "non_motor", "center": (450, 260), "speed": 30},
    ]

    analyzer = BehaviorAnalyzer()
    alerts = analyzer.analyze(lanes, vehicles_frame_1)

    print("=== analysis.py self test ===")
    for a in alerts:
        print(a)


def summarize_alerts(alerts):
    """
    对预警结果进行统计汇总

    输入:
        alerts: [
            {
                "type": "zebra_occupation",
                "track_id": 1,
                "message": "机动车 1 进入斑马线区域",
                "level": "high"
            },
            ...
        ]

    输出:
        {
            "total": 3,
            "high": 1,
            "medium": 2,
            "low": 0,
            "by_type": {
                "zebra_occupation": 1,
                "overspeed_risk": 1,
                "non_motor_abnormal": 1
            }
        }
    """
    summary = {
        "total": 0,
        "high": 0,
        "medium": 0,
        "low": 0,
        "by_type": {}
    }

    if not isinstance(alerts, list):
        return summary

    summary["total"] = len(alerts)

    for alert in alerts:
        if not isinstance(alert, dict):
            continue

        level = alert.get("level", "low")
        alert_type = alert.get("type", "unknown")

        if level in ["high", "medium", "low"]:
            summary[level] += 1
        else:
            summary["low"] += 1

        if alert_type not in summary["by_type"]:
            summary["by_type"][alert_type] = 0
        summary["by_type"][alert_type] += 1

    return summary

def summarize_alerts(alerts):
    """
    对单帧预警结果进行统计汇总
    """
    summary = {
        "total": 0,
        "high": 0,
        "medium": 0,
        "low": 0,
        "by_type": {}
    }

    if not isinstance(alerts, list):
        return summary

    summary["total"] = len(alerts)

    for alert in alerts:
        if not isinstance(alert, dict):
            continue

        level = alert.get("level", "low")
        alert_type = alert.get("type", "unknown")

        if level in ["high", "medium", "low"]:
            summary[level] += 1
        else:
            summary["low"] += 1

        if alert_type not in summary["by_type"]:
            summary["by_type"][alert_type] = 0
        summary["by_type"][alert_type] += 1

    return summary


def merge_summaries(summary_list):
    """
    将多帧 summary 合并成总统计
    """
    merged = {
        "total": 0,
        "high": 0,
        "medium": 0,
        "low": 0,
        "by_type": {}
    }

    if not isinstance(summary_list, list):
        return merged

    for summary in summary_list:
        if not isinstance(summary, dict):
            continue

        merged["total"] += summary.get("total", 0)
        merged["high"] += summary.get("high", 0)
        merged["medium"] += summary.get("medium", 0)
        merged["low"] += summary.get("low", 0)

        by_type = summary.get("by_type", {})
        if isinstance(by_type, dict):
            for k, v in by_type.items():
                if k not in merged["by_type"]:
                    merged["by_type"][k] = 0
                merged["by_type"][k] += v

    return merged


def print_alert_summary(summary, title="预警统计结果"):
    """
    格式化打印 summary
    """
    print(f"\n===== {title} =====")
    print(f"总预警数: {summary.get('total', 0)}")
    print(f"高风险:   {summary.get('high', 0)}")
    print(f"中风险:   {summary.get('medium', 0)}")
    print(f"低风险:   {summary.get('low', 0)}")

    print("各类型统计:")
    by_type = summary.get("by_type", {})
    if not by_type:
        print("  (无)")
    else:
        for k, v in by_type.items():
            print(f"  - {k}: {v}")