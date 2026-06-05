# modules/adapter.py
# print(">>> adapter.py loaded")

def adapt_perception_output(perception_result):
    """
    将 perception 模块输出适配为 analysis 模块需要的 lanes 格式
    支持字段：
    - lane_coords -> lane_lines
    - zebra_zones -> zebra_crossings
    """
    if not isinstance(perception_result, dict):
        return {
            "lane_lines": [],
            "zebra_crossings": []
        }

    lane_coords = perception_result.get("lane_coords", [])
    zebra_zones = perception_result.get("zebra_zones", [])

    lane_lines = [_to_tuple_points(line) for line in lane_coords]
    zebra_crossings = [_to_tuple_points(poly) for poly in zebra_zones]

    return {
        "lane_lines": lane_lines,
        "zebra_crossings": zebra_crossings
    }


def adapt_tracking_output(tracking_result):
    """
    将 tracking 模块输出适配为 analysis 模块需要的 vehicles 格式
    """
    cls_map = {
        0: "car",
        1: "truck_bus",
        2: "non_motor",
        3: "pedestrian",
        8: "car"
    }

    vehicles = []

    if isinstance(tracking_result, list):
        items = tracking_result
    elif isinstance(tracking_result, dict):
        items = []
        for track_id, info in tracking_result.items():
            if isinstance(info, dict):
                temp = dict(info)
                if "id" not in temp:
                    temp["id"] = track_id
                items.append(temp)
    else:
        return vehicles

    for item in items:
        if not isinstance(item, dict):
            continue

        tid = item.get("id")
        cls_id = item.get("cls", item.get("class_id"))
        cls_name = item.get("cls_name")
        box = item.get("box")
        speed = item.get("speed", 0)
        center = item.get("center")

        try:
            tid = int(tid) if tid is not None else None
        except:
            pass

        try:
            cls_id = int(cls_id) if cls_id is not None else None
        except:
            cls_id = None

        if cls_name is None and cls_id is not None:
            cls_name = cls_map.get(cls_id, f"class_{cls_id}")

        try:
            speed = abs(float(speed))
        except:
            speed = 0.0

        if center is None and box is not None:
            center = _center_from_xywh(box)

        vehicles.append({
            "id": tid,
            "cls": cls_id,
            "cls_name": cls_name if cls_name is not None else "unknown",
            "box": box,
            "center": center,
            "speed": speed
        })

    return vehicles


def _to_tuple_points(points):
    result = []
    if not isinstance(points, list):
        return result

    for p in points:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            result.append((float(p[0]), float(p[1])))
    return result


def _center_from_xywh(box):
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None

    try:
        x, y, w, h = map(float, box)
    except:
        return None

    return (x + w / 2, y + h / 2)