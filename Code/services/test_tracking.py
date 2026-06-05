import cv2
import os
import numpy as np
import traceback
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# 导入底层感知与追踪模块
from services.perception import LaneDetector
from services.tracking import VehicleTracker

# 导入你的分析和适配模块
from modules.adapter import adapt_perception_output, adapt_tracking_output
from modules.analysis import BehaviorAnalyzer

BASE_DIR = r"C:\Users\19508\Desktop\Competition"
LANE_MODEL_PATH = os.path.join(BASE_DIR, "trainning", "runs", "segment", "lane_final_overnight_run", "weights",
                               "best.pt")
VEHICLE_MODEL_PATH = os.path.join(BASE_DIR, "weights", "best1.pt")
OUTPUT_VIDEO = os.path.join(BASE_DIR, "demo_presentation.mp4")


def cv2_put_text_chinese(img, text, position, text_color=(0, 255, 0), font_size=30):
    """用 PIL 在 OpenCV 图像上绘制中文，解决 cv2.putText 中文乱码 (????) 的问题"""
    # 将 OpenCV 的 BGR 格式转为 PIL 需要的 RGB 格式
    cv2_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(cv2_img)
    draw = ImageDraw.Draw(pil_img)

    try:
        # 尝试加载 Windows 自带的黑体，字体大小可调
        font = ImageFont.truetype("simhei.ttf", font_size, encoding="utf-8")
    except IOError:
        print("⚠️ 警告: 找不到中文字体 simhei.ttf，将使用默认字体")
        font = ImageFont.load_default()

    # PIL 中颜色也是 RGB 格式
    draw.text(position, text, fill=text_color, font=font)

    # 画完后，再转回 OpenCV 的 BGR 格式
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def render_real_pipeline():
    # 自动搜索视频
    files = os.listdir(BASE_DIR)
    video_files = [f for f in files if f.lower().endswith(('.mp4', '.mov', '.avi')) and 'demo' not in f.lower()]
    if not video_files:
        print(f"❌ 在 {BASE_DIR} 下没找到任何视频文件！")
        return
    INPUT_VIDEO = os.path.join(BASE_DIR, video_files[0])

    print("🚀 [1/3] 正在加载双专家模型...")
    m_lane = YOLO(LANE_MODEL_PATH)
    m_veh = YOLO(VEHICLE_MODEL_PATH)

    print("⚙️ [2/3] 正在初始化感知、追踪与行为分析引擎...")
    lane_detector = LaneDetector()
    behavior_analyzer = BehaviorAnalyzer()

    cap = cv2.VideoCapture(INPUT_VIDEO)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0: fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker = VehicleTracker(fps=fps, max_history=10, img_w=width, img_h=height, compact_output=True)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, int(fps), (width, height))

    print(f"🎬 [3/3] 开始生成态势感知报警视频 (共 {total_frames} 帧)...")
    frame_idx = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            # ---------------------------------------------------------
            # 模块 A：车道线感知 (Perception)
            # ---------------------------------------------------------
            res_lane = m_lane.predict(frame, conf=0.3, verbose=False)[0]

            # 【修复点】：去掉 im=frame，直接 plot！
            # 把它赋值给 display_frame，专门用来显示，确保原图 frame 依然干净
            display_frame = res_lane.plot(labels=False, boxes=False)

            # 逻辑层处理：增加 None 判断，防止解包崩溃
            if res_lane.masks is not None:
                lane_info = lane_detector.process(res_lane.masks, res_lane.boxes)
            else:
                lane_info = {'lane_coords': [], 'zebra_zones': []}

            # ---------------------------------------------------------
            # 模块 B：车辆追踪与测速 (Tracking)
            # ---------------------------------------------------------
            # 注意：这里依然用干净的 frame 喂给模型，避免模型把车道线当成什么奇怪的障碍物
            res_veh = m_veh.track(frame, conf=0.25, classes=[0, 1, 2, 3], persist=True, verbose=False)[0]
            track_dict = tracker.get_tracks(res_veh.boxes)

            if track_dict:
                for track_id, info in track_dict.items():
                    x1, y1, w, h = info["box"]
                    x2, y2 = int(x1 + w), int(y1 + h)
                    x1, y1 = int(x1), int(y1)
                    speed = info.get("speed", 0.0)

                    # 【重要】：所有的画框操作，现在都画在 display_frame 上！
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                    label = f"ID:{track_id} | {speed:.1f}km/h"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(display_frame, (x1, y1 - th - 5), (x1 + tw, y1), (255, 0, 0), -1)
                    cv2.putText(display_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            # ---------------------------------------------------------
            # 模块 C：事件智能研判 (Behavior Analysis)
            # ---------------------------------------------------------
            adapted_lanes = adapt_perception_output(lane_info)
            adapted_vehicles = adapt_tracking_output(track_dict)
            alerts = behavior_analyzer.analyze(adapted_lanes, adapted_vehicles)

            # 3. 将报警信息实时画在视频左上角
            if alerts:
                # 画一个半透明的黑色警告框背景
                overlay = display_frame.copy()
                cv2.rectangle(overlay, (10, 10), (500, 40 + len(alerts) * 35), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)

                # 使用 PIL 绘制中文标题
                display_frame = cv2_put_text_chinese(display_frame, "⚠️ 系统违章报警:", (20, 15),
                                                     text_color=(255, 0, 0), font_size=24)

                for i, alert in enumerate(alerts):
                    msg = alert["message"]
                    # PIL 中颜色为 RGB: 高危红色 (255,0,0)，中危橙色 (255,165,0)
                    color = (255, 0, 0) if alert["level"] == "high" else (255, 165, 0)
                    # 使用 PIL 绘制中文报警条目
                    display_frame = cv2_put_text_chinese(display_frame, msg, (20, 50 + i * 35), text_color=color,
                                                         font_size=20)

            # 最后写入视频的是画好车道线、框和文字的 display_frame
            out.write(display_frame)
            frame_idx += 1
            if frame_idx % 20 == 0:
                print(f"✅ 渲染进度: {frame_idx}/{total_frames}")

    except Exception as e:
        import traceback
        print(f"⚠️ 渲染中断: {e}")
        traceback.print_exc()  # 把具体的报错行数打印出来，方便排雷
    finally:
        cap.release()
        out.release()
        print(f"\n✨ 大功告成！不仅有线有框，还有违法报警！去看看 {OUTPUT_VIDEO} 吧！")

if __name__ == "__main__":
    render_real_pipeline()