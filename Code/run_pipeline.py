import json
import os
from pathlib import Path
from ultralytics import YOLO

# 自动根据文件位置定位根目录
BASE_DIR = Path(__file__).resolve().parent

# 导入本地服务与模块
from services.perception import LaneDetector
from services.tracking import VehicleTracker
from modules.adapter import adapt_perception_output, adapt_tracking_output
from modules.analysis import BehaviorAnalyzer
from llm_reporter import generate_kimi_traffic_report


def main():
    # --- 1. 路径自动配置 ---
    # 视频帧所在的目录
    source_dir = BASE_DIR / "data" / "speed_frames" / "uav0000305_00000_v"
    # 模型路径
    det_model_path = BASE_DIR / "weights" / "best1.pt"
    seg_model_path = BASE_DIR / "trainning" / "runs" / "segment" / "lane_final_overnight_run" / "weights" / "best.pt"
    output_json = BASE_DIR / "analysis_results.json"

    # --- 2. 初始化引擎 ---
    det_model = YOLO(str(det_model_path))
    seg_model = YOLO(str(seg_model_path))

    lane_detector = LaneDetector()
    tracker = VehicleTracker(fps=30.0, compact_output=True)
    analyzer = BehaviorAnalyzer()

    tracker.reset()
    all_results = []

    # 统计数据（用于最后发给 Kimi）
    total_detected_ids = set()
    overspeed_count = 0
    violation_count = 0

    # --- 3. 执行推理流 ---
    # 使用 stream=True 节省内存
    track_results = det_model.track(source=str(source_dir), persist=True, stream=True, verbose=False)

    print("🚀 开始全链路自动化处理...")
    for frame_idx, track_result in enumerate(track_results):
        frame_name = Path(track_result.path).name

        # A. 追踪模块
        track_dict = tracker.get_tracks(track_result.boxes)

        # B. 感知模块 (车道线)
        seg_res = seg_model.predict(track_result.path, verbose=False)[0]
        lane_result = lane_detector.process(seg_res.masks, seg_res.boxes)

        # C. 行为分析适配
        adapted_lanes = adapt_perception_output(lane_result)
        adapted_vehicles = adapt_tracking_output(track_dict)
        alerts = analyzer.analyze(adapted_lanes, adapted_vehicles)

        # 统计逻辑
        for tid in track_dict.keys(): total_detected_ids.add(tid)
        for a in alerts:
            if a['type'] == 'overspeed_risk':
                overspeed_count += 1
            else:
                violation_count += 1

        all_results.append({
            "frame": frame_name,
            "alerts": alerts
        })

    # --- 4. 保存结果并呼叫 LLM ---
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print("⏳ 正在请求 Kimi 生成态势总结报告...")
    report = generate_kimi_traffic_report(
        len(total_detected_ids),
        overspeed_count,
        violation_count
    )

    print(f"\n==================== 最终报告 ====================\n{report}")


if __name__ == "__main__":
    main()