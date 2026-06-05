import cv2
import numpy as np

class LaneDetector:
    def __init__(self):
        self.lane_class_id = 4
        self.zebra_class_id = 5

    def process(self, masks, boxes):
        lane_coords = []
        zebra_zones = []

        if masks is None or boxes is None:
            return {'lane_coords': lane_coords, 'zebra_zones': zebra_zones}

        for i in range(len(masks)):
            cls_id = int(boxes.cls[i].item())

            mask = masks.data[i].cpu().numpy().squeeze()
            mask = (mask > 0.5).astype(np.uint8)

            contours, _ = cv2.findContours(#提取轮廓
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE  #精简点，直线压缩、曲线完整
            )

            if not contours:
                continue

            # ✅ 只保留最大轮廓（足够过滤噪点，一条车道线（一组掩码）对应一组点）
            cnt = max(contours, key=cv2.contourArea)

            # 转坐标
            points = cnt.reshape(-1, 2).astype(np.int32)

            points = points.tolist()

            # 分类
            if cls_id == self.lane_class_id:
                lane_coords.append(points)
            elif cls_id == self.zebra_class_id:
                zebra_zones.append(points)

        return {
            'lane_coords': lane_coords,
            'zebra_zones': zebra_zones
        }