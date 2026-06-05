import os
from pathlib import Path
from openai import OpenAI

# 自动定位根目录
BASE_DIR = Path(__file__).resolve().parent

def generate_kimi_traffic_report(total_cars, speeding_count, crossing_lines_count):
    """
    生成交通态势分析报告
    """
    # 建议生产环境下将 API_KEY 存入环境变量
    KIMI_API_KEY = os.getenv("KIMI_API_KEY", "sk-sJB6nhYUlIt7JneFfNShXnZjbAzEKgcch9wGdwuqYo3LGRmq")

    client = OpenAI(
        api_key=KIMI_API_KEY,
        base_url="https://api.moonshot.cn/v1",
    )

    prompt = f"""
    你现在是一个专业的城市交通智能分析系统大脑。
    请根据以下今日监控数据，生成一段150字左右的交通态势分析报告，语言要专业、客观，并给出一条针对性的交通疏导建议。

    【今日路况监测数据】
    - 监控总车流量：{total_cars} 辆
    - 涉嫌超速车辆：{speeding_count} 起
    - 压线/违规变道：{crossing_lines_count} 起
    """

    try:
        response = client.chat.completions.create(
            model="moonshot-v1-8k",
            messages=[
                {"role": "system", "content": "你是一个资深的智能交警辅助大脑。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"❌ 报告生成失败: {e}"

if __name__ == '__main__':
    # 测试代码
    print(generate_kimi_traffic_report(100, 5, 10))