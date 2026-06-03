# YOLO + SAM3 火焰实时检测系统

基于 YOLO 目标检测和 SAM2 (Segment Anything Model 2) 图像分割的火焰/烟雾实时检测 Web 应用。

## 功能特性

### 图片检测
- 上传图片进行目标检测，返回检测框和置信度
- 支持批量图片上传和切换浏览
- 支持拖拽上传

### SAM3 分割检测
- 集成 SAM2 大模型，提供像素级精确分割
- YOLO + SAM 联合检测：YOLO 提供类别名称，SAM 提供精确分割边界
- 彩色半透明掩码可视化，不同目标用不同颜色区分

### 文字搜索检测
- 输入文字描述（如"火焰"、"烟雾"）搜索图片中的目标
- YOLO 检测 → 文字过滤 → SAM 精确分割

### 视频流实时检测
- 上传视频文件进行逐帧实时检测
- 支持暂停/恢复/停止控制
- 支持 0.5x / 1x / 2x / 3x 倍速播放
- 通过 MJPEG 流实时推送到前端

### 其他功能
- 多模型切换：火焰检测模型、YOLOv8n、YOLOv11n、SAM3分割模型
- 置信度阈值动态调节（0.1 ~ 0.9）
- 检测历史记录，支持查看和删除
- 深色/浅色主题切换
- 响应式 Bootstrap 5 UI，支持移动端

## 技术栈

| 层级 | 技术 |
|------|------|
| 后端框架 | Flask + Flask-SocketIO |
| 目标检测 | Ultralytics YOLO (v8/v11) |
| 图像分割 | SAM2 (Segment Anything Model 2) |
| 图像处理 | OpenCV, Pillow, NumPy |
| 实时通信 | Socket.IO (WebSocket) |
| 视频流 | MJPEG over HTTP |
| 前端 | HTML/CSS/JS, Bootstrap 5 |
| 数据存储 | JSON 文件 |

## 项目结构

```
flask/
├── app.py                    # Flask 主应用（入口）
├── factory.pt                # 火焰检测 YOLO 模型
├── newfire.pt                # 火焰检测 YOLO 模型
├── yolov8n.pt                # YOLOv8n 预训练模型
├── yolo11n.pt                # YOLOv11n 预训练模型
├── sam2_l.pt                 # SAM2 Large 分割模型
├── test.py                   # 单机版检测测试脚本
├── class_yolo.py             # 模型类别查看工具
├── download_sam_model.py     # SAM 模型下载脚本
├── 源/
│   ├── app.py                # 主应用代码
│   ├── templates/
│   │   └── index.html        # 前端页面（Bootstrap 5）
│   └── history.json          # 检测历史记录
└── README.md
```

## 快速开始

### 环境要求

- Python 3.8+
- CUDA（推荐，用于 GPU 加速）

### 安装依赖

```bash
pip install flask flask-cors flask-socketio
pip install ultralytics opencv-python pillow numpy
pip install torch torchvision
```

### 启动应用

```bash
cd 源
python app.py
```

浏览器访问：`http://127.0.0.1:5000`

## 使用说明

### 图片检测
1. 在"图片检测"区域点击或拖拽上传图片
2. 检测结果自动显示在右侧

### SAM3 分割检测
1. 顶部下拉菜单选择"SAM3分割模型"
2. 上传图片，查看彩色掩码分割结果

### 文字搜索
1. 在"SAM3 文字搜索"区域输入搜索文字（如"火焰"）
2. 上传图片，只显示匹配搜索文字的目标

### 视频流检测
1. 在"视频流检测"区域上传视频文件
2. 点击"开始播放"，实时查看检测结果
3. 使用倍速按钮调整播放速度

### 置信度调节
- 拖动滑块或点击预设按钮调整检测置信度阈值
- 阈值越高，只显示高置信度结果；阈值越低，显示更多检测结果

## 模型说明

| 模型 | 类型 | 用途 |
|------|------|------|
| factory.pt | YOLO | 火焰/烟雾检测（自训练） |
| newfire.pt | YOLO | 火焰检测（自训练） |
| yolov8n.pt | YOLO | 通用目标检测（预训练） |
| yolo11n.pt | YOLO | 通用目标检测（预训练） |
| sam2_l.pt | SAM2 | 图像分割（Meta 预训练） |

## API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 主页 |
| `/predict` | POST | 图片检测 |
| `/text_search_predict` | POST | 文字搜索检测 |
| `/start_video_stream` | POST | 启动视频流 |
| `/video_stream/<id>` | GET | MJPEG 视频流 |
| `/pause_video_stream/<id>` | POST | 暂停/恢复视频流 |
| `/stop_video_stream/<id>` | POST | 停止视频流 |
| `/set_playback_speed/<id>` | POST | 设置播放倍速 |
| `/set_confidence` | POST | 设置置信度阈值 |
| `/switch_model` | POST | 切换模型 |
| `/delete_history` | POST | 删除历史记录 |

## License

MIT
