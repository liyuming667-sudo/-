import os
import cv2
import numpy as np  # 新增：用于图像数组转换
from PIL import Image, ImageDraw, ImageFont  # 新增：用于绘制中文
import gradio as gr
from pathlib import Path
from ultralytics import YOLO

# 自动定位根目录
BASE_DIR = Path(__file__).resolve().parent

# 导入组员编写的模块
from services.perception import LaneDetector
from services.tracking import VehicleTracker
from modules.adapter import adapt_perception_output, adapt_tracking_output
from modules.analysis import BehaviorAnalyzer
from llm_reporter import generate_kimi_traffic_report  # 确保文件名已改为 llm_reporter.py


# ==========================================
# 辅助函数：使用 PIL 在 OpenCV 图像上绘制中文
# ==========================================
def cv2_put_text_chinese(img, text, position, text_color=(0, 255, 0), font_size=30):
    """用 PIL 在 OpenCV 图像上绘制中文，解决 cv2.putText 中文乱码问题"""
    cv2_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(cv2_img)
    draw = ImageDraw.Draw(pil_img)

    try:
        # 尝试加载 Windows 自带的黑体
        font = ImageFont.truetype("simhei.ttf", font_size, encoding="utf-8")
    except IOError:
        font = ImageFont.load_default()

    draw.text(position, text, fill=text_color, font=font)
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def process_video_real(video_input):
    if not video_input:
        return None, "❌ 未上传视频", "等待分析..."

    # 1. 初始化引擎
    m_lane = YOLO(str(BASE_DIR / "trainning/runs/segment/lane_final_overnight_run/weights/best.pt"))
    m_veh = YOLO(str(BASE_DIR / "weights/best1.pt"))
    lane_detector = LaneDetector()
    tracker = VehicleTracker()
    analyzer = BehaviorAnalyzer()

    cap = cv2.VideoCapture(video_input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(3)), int(cap.get(4))

    # 修复编码器报错：退回 mp4v，Gradio 会自动接管兼容性
    output_path = str(BASE_DIR / "analysis_output.webm")
    fourcc = cv2.VideoWriter_fourcc(*'VP80')
    out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    # 统计数据准备
    all_alerts_log = []
    total_cars_set = set()
    speeding_count = 0
    violation_count = 0
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        # 1. 视觉感知流
        res_lane = m_lane.predict(frame, verbose=False)[0]
        # 画出车道线和斑马线的底层掩码
        display_frame = res_lane.plot(labels=False, boxes=False)

        lane_info = lane_detector.process(res_lane.masks, res_lane.boxes)
        res_veh = m_veh.track(frame, persist=True, verbose=False)[0]
        track_dict = tracker.get_tracks(res_veh.boxes)

        # 2. 行为研判
        adapted_lanes = adapt_perception_output(lane_info)
        adapted_vehicles = adapt_tracking_output(track_dict)
        alerts = analyzer.analyze(adapted_lanes, adapted_vehicles)

        # ==========================================
        # 3. 车辆画框和测速
        # ==========================================
        if track_dict:
            for track_id, info in track_dict.items():
                x1, y1, w, h = info["box"]
                x2, y2 = int(x1 + w), int(y1 + h)
                x1, y1 = int(x1), int(y1)
                speed = info.get("speed", 0.0)

                # 画蓝色的车辆边界框
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                # 拼接速度和 ID 文本
                label = f"ID:{track_id} | {speed:.1f}km/h"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                # 画文本背景底色
                cv2.rectangle(display_frame, (x1, y1 - th - 5), (x1 + tw, y1), (255, 0, 0), -1)
                # 写上白色的文字
                cv2.putText(display_frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # ==========================================
        # 4. 中文报警弹窗渲染 (画面左上角)
        # ==========================================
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
                display_frame = cv2_put_text_chinese(display_frame, msg, (20, 50 + i * 35),
                                                     text_color=color, font_size=20)

        # 数据汇总
        for tid in track_dict.keys():
            total_cars_set.add(tid)

        for a in alerts:
            msg = f"帧 {frame_idx}: {a['message']}"
            if msg not in all_alerts_log:
                all_alerts_log.append(msg)
            if a['type'] == 'overspeed_risk':
                speeding_count += 1
            else:
                violation_count += 1

        # 写入画好线、框和弹窗的最终画面
        out.write(display_frame)
        frame_idx += 1

    cap.release()
    out.release()

    # 4. 呼叫 Kimi 专家大脑
    kimi_summary = generate_kimi_traffic_report(
        total_cars=len(total_cars_set),
        speeding_count=speeding_count,
        crossing_lines_count=violation_count
    )

    raw_logs = "\n".join(all_alerts_log[-12:]) if all_alerts_log else "✅ 监控时段内交通秩序良好。"

    return output_path, raw_logs, kimi_summary


# ==========================================
# 🚀 UI 重新设计：科技感双翼布局
# ==========================================
with gr.Blocks() as demo:
    gr.HTML("""
        <div style="text-align: center; padding: 20px;">
            <h1 style="color: #2D5AFE; font-size: 2.5em; margin-bottom: 5px;">🛸 航拍交通态势智能分析系统</h1>
            <p style="color: #666;">感知层 (YOLOv8-Seg) | 逻辑层 (Behavior Analysis) | 决策层 (Kimi LLM)</p>
        </div>
    """)

    with gr.Row():
        # 左侧列：输入与日志
        with gr.Column(scale=2):
            with gr.Group():
                gr.Markdown("### 📥 原始视频输入")
                video_input = gr.Video(label="航拍原片", sources=["upload"])
                submit_btn = gr.Button("🚀 启动全链路研判", variant="primary")

            gr.Markdown("### 📋 实时抓拍违章日志")
            raw_log_output = gr.Textbox(
                label="检测流实时输出",
                lines=10,
                max_lines=15,
                placeholder="等待分析流开启...",
                interactive=False
            )

        # 右侧列：结果视频与 AI 报告
        with gr.Column(scale=3):
            with gr.Group():
                gr.Markdown("### 📺 感知渲染结果")
                video_output = gr.Video(label="AI 视觉增强画面 (H.264)", interactive=False)

            with gr.Accordion("🧠 Kimi 交警大脑智能报告", open=True):
                kimi_output = gr.Markdown("等待视觉数据汇总后生成专家建议...")

    # 绑定逻辑
    submit_btn.click(
        fn=process_video_real,
        inputs=video_input,
        outputs=[video_output, raw_log_output, kimi_output]
    )

if __name__ == "__main__":
    # 强制忽略代理，防止 502 报错
    import os

    os.environ['NO_PROXY'] = '127.0.0.1,localhost'
    demo.launch(
        theme=gr.themes.Default(primary_hue="blue", secondary_hue="slate"),
        server_name="127.0.0.1",
        server_port=7860
    )