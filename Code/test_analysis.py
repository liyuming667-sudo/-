from modules.analysis import BehaviorAnalyzer
from modules.adapter import adapt_perception_output, adapt_tracking_output


def test_pipeline_logic():
    # 模拟感知输出
    mock_perception = {
        "lane_coords": [[(300, 100), (300, 500)], [(500, 100), (500, 500)]],
        "zebra_zones": [[(320, 220), (480, 220), (480, 300), (320, 300)]]
    }

    # 模拟追踪输出
    mock_tracking = {
        1: {"box": [340, 240, 20, 20], "speed": 130, "cls": 0},
        2: {"box": [440, 250, 15, 15], "speed": 25, "cls": 2}
    }

    analyzer = BehaviorAnalyzer()

    # 测试适配器逻辑
    lanes = adapt_perception_output(mock_perception)
    vehicles = adapt_tracking_output(mock_tracking)

    print("===== 开始逻辑测试 =====")
    alerts = analyzer.analyze(lanes, vehicles)

    for a in alerts:
        print(f"触发警报: [{a['level']}] {a['type']} - {a['message']}")


if __name__ == "__main__":
    test_pipeline_logic()