from ultralytics import YOLO

# 加载模型
model = YOLO("D:/桌面/Python/flask/newfire.pt")

# 查看模型的所有类别名称
print("模型可识别的类别：")
for idx, name in model.names.items():
    print(f"{idx}: {name}")

# 查看类别总数
print(f"\n总共可识别 {len(model.names)} 类目标")