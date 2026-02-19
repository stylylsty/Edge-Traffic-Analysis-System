from ultralytics import YOLO

# 自动下载 yolov8n.pt 并加载
model = YOLO("yolov8m.pt") 

# 导出为 ONNX
# 重点：opset=12 兼容性最好
print("开始导出...")
success = model.export(format="onnx", dynamic=False, opset=12)
print("导出完成！")
