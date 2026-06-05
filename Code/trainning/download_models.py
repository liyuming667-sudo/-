from ultralytics import YOLO

print("⏳ 正在向 Ultralytics 服务器请求 yolo26x-seg.pt...")
# 这行代码会自动检测当前目录下有没有该文件，如果没有，会自动通过官方渠道高速下载
model_x = YOLO('yolo26x-seg.pt')
print("✅ 超大杯 (x-seg) 就位！")

print("⏳ 正在向 Ultralytics 服务器请求 yolo26m-seg.pt...")
model_m = YOLO('yolo26m-seg.pt')
print("✅ 中杯 (m-seg) 就位！")

print("🎉 所有顶级专家大脑已成功下载到当前目录！")