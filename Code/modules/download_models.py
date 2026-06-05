
from ultralytics import YOLO
import os

def setup_yolo26():
    print("正在初始化 YOLO26 项目环境...")
    
    # 1. 下载并加载检测模型 (用于机动车/非机动车/行人)
    # n 代表 Nano 版本，适合实时追踪和初步调试
    model_det = YOLO('yolo26n.pt') 
    
    # 2. 下载并加载分割模型 (用于车道线/斑马线分析)
    model_seg = YOLO('yolo26n-seg.pt')
    
    print("\n[成功] YOLO26 模型已就绪！")
    print(f"检测模型路径: {os.path.abspath('yolo26n.pt')}")
    print(f"分割模型路径: {os.path.abspath('yolo26n-seg.pt')}")

    # 3. 简单的推理测试（可选，用一张自带的图片验证）
    # results = model_det('https://ultralytics.com/images/bus.jpg')
    # print("测试推理完成。")

if __name__ == "__main__":
    setup_yolo26()