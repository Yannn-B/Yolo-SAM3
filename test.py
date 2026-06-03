from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os

# 1. 加载模型
model = YOLO("D:/桌面/Python/flask/factory.pt")

# 2. 定义要检测的图片路径（你指定的路径）
image_path = r"D:\桌面\0001TP_008580.png"

# 检查路径是否为文件，若为文件夹则检测所有图片
if os.path.isdir(image_path):
    # 遍历文件夹内所有图片（支持常见格式）
    image_files = [f for f in os.listdir(image_path) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    images = [os.path.join(image_path, f) for f in image_files]
else:
    # 若为单个文件，直接使用
    images = [image_path]


# 3. 配置字体（解决中文显示问题）
def get_font():
    # Windows系统字体路径
    font_path = "C:/Windows/Fonts/simhei.ttf"
    if os.path.exists(font_path):
        try:
            return ImageFont.truetype(font_path, 25)  # 字体大小25
        except:
            pass
    # 其他系统默认字体
    return ImageFont.load_default()


font = get_font()

# 4. 检测并可视化
for img_path in images:
    # 执行检测
    results = model(img_path, imgsz=640, conf=0.5)  # conf=0.5为置信度阈值

    # 读取原始图片（两种方式兼容）
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)

    # 解析检测结果并绘制
    for r in results:
        for box in r.boxes:
            # 获取检测框坐标（左上角x1,y1，右下角x2,y2）
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # 获取类别名称和置信度
            cls_id = int(box.cls[0])
            cls_name = model.names[cls_id]
            conf = float(box.conf[0])
            label = f"{cls_name} {conf:.2f}"  # 标签：类别 置信度

            # 绘制红色检测框（线宽3）
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)

            # 绘制标签背景（红色填充）
            text_bbox = draw.textbbox((x1, y1 - 30), label, font=font)
            draw.rectangle(text_bbox, fill="red")

            # 绘制白色标签文字
            draw.text((x1, y1 - 30), label, font=font, fill="white")

    # 5. 显示和保存结果
    # 转换为OpenCV格式用于显示
    result_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # 显示结果（按ESC键关闭窗口）
    cv2.imshow(f"检测结果 - {os.path.basename(img_path)}", result_img)

    # 保存结果（保存在原图片同级目录，后缀加_result）
    save_path = os.path.splitext(img_path)[0] + "_result.jpg"
    cv2.imwrite(save_path, result_img)
    print(f"✅ 结果已保存至: {save_path}")

# 等待按键关闭窗口
cv2.waitKey(0)
cv2.destroyAllWindows()
