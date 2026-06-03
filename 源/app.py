from flask import Flask, render_template, request, jsonify, Response
from flask_cors import CORS
from ultralytics import YOLO, SAM
from PIL import Image, ImageDraw, ImageFont
import io
import base64
import numpy as np
import cv2
import os
import json
import threading
import time
import tempfile
from datetime import datetime
from flask_socketio import SocketIO, emit
import uuid
import signal

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # 强化跨域配置
app.config['SECRET_KEY'] = 'yolo_detection_secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# ======== 模型配置 ========
MODELS = {
    "火焰检测模型": (r"D:\桌面\Python\flask\factory.pt", "YOLO"),
    "YOLOv8n": ("yolov8n.pt", "YOLO"),
    "YOLOv11n": ("yolo11n.pt", "YOLO"),
    "SAM3分割模型": (r"D:\桌面\Python\flask\sam2_l.pt", "SAM"),
}
current_model_name = "火焰检测模型"
current_model_type = "YOLO"
model = YOLO(MODELS[current_model_name][0])
yolo_model_for_sam = YOLO(MODELS["火焰检测模型"][0])  # SAM 模式下提供类别名

# ======== 历史记录 ========
HISTORY_FILE = 'history.json'
history = []
if os.path.exists(HISTORY_FILE):
    with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
        history = json.load(f)

# ======== 视频流核心变量 ========
video_streams = {}  # 存储视频流信息
stream_lock = threading.Lock()  # 线程锁
stream_threads = {}  # 存储线程对象
stream_event = {}  # 存储线程事件（用于强制停止）
video_temp_files = {}  # 临时文件存储

# ======== 新增：置信度和倍速全局变量 ========
confidence_threshold = 0.5  # 默认置信度阈值


# ======== 异步文件清理 ========
def async_cleanup_file(file_path):
    """异步清理文件"""
    time.sleep(0.5)  # 确保没有进程在使用
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            print(f"✅ 已删除临时文件: {file_path}")
    except Exception as e:
        print(f"⚠️ 删除临时文件失败 {file_path}: {str(e)}")


# ======== 全局清理函数 ========
def cleanup_all_streams():
    """清理所有视频流（用于程序退出或重启时）"""
    with stream_lock:
        # 停止所有视频流
        for video_id in list(stream_event.keys()):
            try:
                if 'stop' in stream_event[video_id]:
                    stream_event[video_id]['stop'].set()
                print(f"🛑 发送停止信号到: {video_id}")
            except:
                pass

        # 等待所有线程结束
        time.sleep(1)

        # 清理所有状态
        stream_event.clear()
        stream_threads.clear()
        video_streams.clear()

        # 清理临时文件
        for video_id, temp_file in list(video_temp_files.items()):
            if os.path.exists(temp_file):
                try:
                    os.remove(temp_file)
                    print(f"🧹 清理视频临时文件: {temp_file}")
                except:
                    pass
        video_temp_files.clear()

        # 清理临时目录
        temp_dir = tempfile.gettempdir()
        for file in os.listdir(temp_dir):
            if file.endswith('.mp4') and file.startswith('tmp'):
                try:
                    os.remove(os.path.join(temp_dir, file))
                    print(f"🧹 清理临时文件: {file}")
                except:
                    pass

        print("✅ 所有视频流已清理")


# ======== IoU 计算 ========
def calculate_iou(box1, box2):
    """计算两个框的 IoU"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0


# ======== 图片检测 ========
def draw_sam_results(image, predictions):
    """在图片上绘制 SAM 分割掩码（半透明）和检测框"""
    colors = [
        (66, 133, 244),   # 蓝
        (219, 68, 55),    # 红
        (244, 180, 0),    # 黄
        (15, 157, 88),    # 绿
        (171, 71, 188),   # 紫
        (255, 112, 67),   # 橙
        (0, 172, 193),    # 青
        (233, 30, 99),    # 粉
    ]

    img_array = np.array(image)
    h, w = img_array.shape[:2]

    # 一次性构建所有掩码的 RGBA 覆盖层
    overlay = np.zeros((h, w, 4), dtype=np.uint8)
    for idx, p in enumerate(predictions):
        mask = p.get("mask")
        if mask is None:
            continue
        color = colors[idx % len(colors)]
        mask_resized = np.array(mask)
        # 确保掩码尺寸与图片一致
        if mask_resized.shape != (h, w):
            from PIL import Image as _PILImage
            mask_pil = _PILImage.fromarray((mask_resized * 255).astype(np.uint8))
            mask_pil = mask_pil.resize((w, h), _PILImage.NEAREST)
            mask_resized = np.array(mask_pil) / 255.0
        binary = mask_resized > 0.5
        overlay[binary, 0] = color[0]
        overlay[binary, 1] = color[1]
        overlay[binary, 2] = color[2]
        overlay[binary, 3] = 110  # 约 43% 不透明度

    # 合成掩码层
    image_rgba = image.convert('RGBA')
    overlay_img = Image.fromarray(overlay, 'RGBA')
    image_rgba = Image.alpha_composite(image_rgba, overlay_img)

    # 绘制检测框和标签
    draw = ImageDraw.Draw(image_rgba)
    font = ImageFont.load_default()
    font_path = "C:/Windows/Fonts/simhei.ttf" if os.name == 'nt' else ""
    if os.path.exists(font_path):
        try:
            font = ImageFont.truetype(font_path, 20)
        except:
            pass

    for idx, p in enumerate(predictions):
        color = colors[idx % len(colors)]
        x1, y1, x2, y2 = [int(v) for v in p["box"]]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        label = f"{p['name']} {p['confidence']:.2f}"
        text_bbox = draw.textbbox((x1, y1 - 25), label, font=font)
        draw.rectangle(text_bbox, fill=color)
        draw.text((x1, y1 - 25), label, font=font, fill="white")

    return image_rgba.convert('RGB')


def predict_coords(image_bytes):
    """根据当前模型类型进行检测"""
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    predictions = []

    if current_model_type == "SAM":
        # SAM 模式：YOLO 检测类别 + SAM 精确分割 + IoU 匹配
        # Step 1: YOLO 获取类别和检测框
        yolo_results = yolo_model_for_sam(image, imgsz=640, conf=confidence_threshold)
        yolo_detections = []
        for r in yolo_results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                cls_name = yolo_model_for_sam.names[cls_id]
                conf = float(box.conf[0])
                yolo_detections.append({
                    "name": cls_name,
                    "confidence": conf,
                    "box": [x1, y1, x2, y2]
                })

        # Step 2: SAM 获取精确分割边界和掩码
        sam_results = model(image, imgsz=640)
        sam_boxes = []
        sam_masks = []
        for r in sam_results:
            if hasattr(r, 'boxes') and r.boxes is not None:
                for box in r.boxes:
                    sx1, sy1, sx2, sy2 = box.xyxy[0].tolist()
                    sam_boxes.append([sx1, sy1, sx2, sy2])
            if hasattr(r, 'masks') and r.masks is not None:
                for mask in r.masks.data:
                    sam_masks.append(mask.cpu().numpy())

        # Step 3: IoU 匹配（阈值 0.3）
        matched_sam = set()
        for yolo_det in yolo_detections:
            best_iou = 0
            best_sam_idx = -1
            for i, sam_box in enumerate(sam_boxes):
                if i in matched_sam:
                    continue
                iou = calculate_iou(yolo_det["box"], sam_box)
                if iou > best_iou:
                    best_iou = iou
                    best_sam_idx = i
            if best_iou > 0.3 and best_sam_idx >= 0:
                matched_sam.add(best_sam_idx)
                pred = {
                    "name": yolo_det["name"],
                    "confidence": yolo_det["confidence"],
                    "box": sam_boxes[best_sam_idx]
                }
                if best_sam_idx < len(sam_masks):
                    pred["mask"] = sam_masks[best_sam_idx]
                predictions.append(pred)
            else:
                predictions.append(yolo_det)

        # 不显示未匹配的 SAM 分割（避免干扰，只保留 YOLO 确认的目标）
    else:
        # 标准 YOLO 检测
        results = model(image, imgsz=640, conf=confidence_threshold)
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                cls_name = model.names[cls_id]
                conf = float(box.conf[0])
                predictions.append({
                    "name": cls_name,
                    "confidence": conf,
                    "box": [x1, y1, x2, y2]
                })

    return predictions


@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': '未上传文件'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '未选择文件'}), 400

        # 新增：接收前端传递的置信度参数（优先级更高）
        global confidence_threshold
        req_conf = request.form.get('confidence')
        if req_conf:
            try:
                current_conf = float(req_conf)
                # 限制范围
                if 0.1 <= current_conf <= 0.9:
                    confidence_threshold = current_conf
            except:
                pass

        image_bytes = file.read()
        preds = predict_coords(image_bytes)
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        detected_classes = list(set([p["name"] for p in preds]))

        # SAM 模式：在后端绘制掩码和检测框，返回绘制后的图片
        if current_model_type == "SAM":
            image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            drawn_image = draw_sam_results(image, preds)
            buf = io.BytesIO()
            drawn_image.save(buf, format='JPEG', quality=90)
            img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')
        else:
            img_base64 = base64.b64encode(image_bytes).decode('utf-8')

        # 移除 predictions 中不可序列化的 mask 字段
        serializable_preds = [
            {k: v for k, v in p.items() if k != "mask"} for p in preds
        ]
        history.append({
            "image": img_base64,
            "predictions": serializable_preds,
            "filename": file.filename,
            "time": current_time,
            "detected_classes": detected_classes,
            "model": current_model_name
        })
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False)

        return jsonify({
            "image": img_base64,
            "predictions": serializable_preds
        })
    except Exception as e:
        return jsonify({'error': f'图片检测失败: {str(e)}'}), 500


# ======== 新增：设置置信度阈值接口 ========
@app.route('/set_confidence', methods=['POST'])
def set_confidence():
    try:
        data = request.get_json()
        global confidence_threshold
        new_conf = float(data.get('threshold', 0.5))
        # 限制阈值范围（0.1-0.9）
        confidence_threshold = max(0.1, min(0.9, new_conf))
        print(f"🔧 全局置信度阈值已更新为: {confidence_threshold}")
        return jsonify({
            'success': True,
            'threshold': confidence_threshold
        })
    except Exception as e:
        print(f"💥 设置置信度失败: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


# ======== SAM3 文字搜索检测 ========
@app.route('/text_search_predict', methods=['POST'])
def text_search_predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': '未上传文件'}), 400
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': '未选择文件'}), 400

        search_text = request.form.get('search_text', '').strip()
        if not search_text:
            return jsonify({'error': '请输入搜索文字'}), 400

        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

        # Step 1: YOLO 检测所有目标
        yolo_results = yolo_model_for_sam(image, imgsz=640, conf=confidence_threshold)
        all_detections = []
        for r in yolo_results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cls_id = int(box.cls[0])
                cls_name = yolo_model_for_sam.names[cls_id]
                conf = float(box.conf[0])
                all_detections.append({
                    "name": cls_name,
                    "confidence": conf,
                    "box": [x1, y1, x2, y2]
                })

        # Step 2: 根据搜索文字过滤（类名包含搜索文字，忽略大小写）
        search_lower = search_text.lower()
        matched_detections = [
            d for d in all_detections
            if search_lower in d["name"].lower()
        ]

        # Step 3: 对匹配的目标用 SAM 获取精确分割边界和掩码
        predictions = []
        if matched_detections:
            sam_results = model(image, imgsz=640)
            sam_boxes = []
            sam_masks = []
            for r in sam_results:
                if hasattr(r, 'boxes') and r.boxes is not None:
                    for box in r.boxes:
                        sx1, sy1, sx2, sy2 = box.xyxy[0].tolist()
                        sam_boxes.append([sx1, sy1, sx2, sy2])
                if hasattr(r, 'masks') and r.masks is not None:
                    for mask in r.masks.data:
                        sam_masks.append(mask.cpu().numpy())

            matched_sam = set()
            for det in matched_detections:
                best_iou = 0
                best_sam_idx = -1
                for i, sam_box in enumerate(sam_boxes):
                    if i in matched_sam:
                        continue
                    iou = calculate_iou(det["box"], sam_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_sam_idx = i
                if best_iou > 0.3 and best_sam_idx >= 0:
                    matched_sam.add(best_sam_idx)
                    pred = {
                        "name": det["name"],
                        "confidence": det["confidence"],
                        "box": sam_boxes[best_sam_idx]
                    }
                    if best_sam_idx < len(sam_masks):
                        pred["mask"] = sam_masks[best_sam_idx]
                    predictions.append(pred)
                else:
                    predictions.append(det)
        else:
            predictions = matched_detections

        # 绘制 SAM 掩码和检测框
        drawn_image = draw_sam_results(image, predictions)

        # 编码返回
        buf = io.BytesIO()
        drawn_image.save(buf, format='JPEG', quality=90)
        img_base64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        # 保存历史
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        detected_classes = list(set([p["name"] for p in predictions]))
        # 移除不可序列化的 mask 字段
        serializable_preds = [
            {k: v for k, v in p.items() if k != "mask"} for p in predictions
        ]
        history.append({
            "image": img_base64,
            "predictions": serializable_preds,
            "filename": file.filename,
            "time": current_time,
            "detected_classes": detected_classes,
            "model": f"SAM3搜索:{search_text}"
        })
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False)

        return jsonify({
            "image": img_base64,
            "predictions": serializable_preds,
            "search_text": search_text
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'文字搜索检测失败: {str(e)}'}), 500


# ======== 启动视频流（直播功能） ========
@app.route('/start_video_stream', methods=['POST'])
def start_video_stream():
    try:
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': '未上传视频文件'}), 400

        video_file = request.files['video']
        if video_file.filename == '':
            return jsonify({'success': False, 'error': '未选择视频文件'}), 400

        # 新增：获取前端传递的倍速和置信度参数
        playback_speed = float(request.form.get('speed', 1.0))
        video_confidence = float(request.form.get('confidence', confidence_threshold))

        # 生成唯一视频ID
        video_id = uuid.uuid4().hex[:8]
        print(f"📤 开始处理视频流: {video_id}，文件名: {video_file.filename}")

        # 创建临时文件
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        video_path = temp_file.name
        video_file.save(video_path)
        temp_file.close()
        print(f"💾 视频已保存到临时文件: {video_path}")

        # 初始化视频流状态（强制清空旧状态）
        with stream_lock:
            # 先清理该ID的旧状态（如果存在）
            if video_id in video_streams:
                del video_streams[video_id]
            if video_id in stream_event:
                del stream_event[video_id]
            if video_id in stream_threads:
                del stream_threads[video_id]

            # 初始化新状态（新增：倍速和置信度）
            video_streams[video_id] = {
                'last_frame': b'',
                'last_detections': [],
                'current_frame': 0,
                'current_fps': 0.0,
                'video_path': video_path,
                'filename': video_file.filename,
                'created_at': time.time(),
                'playback_speed': playback_speed,  # 新增：倍速
                'confidence': video_confidence      # 新增：视频流专属置信度
            }

        # 创建线程事件（停止/暂停）
        stream_event[video_id] = {
            'stop': threading.Event(),
            'pause': threading.Event()
        }

        # 启动视频处理线程
        thread = threading.Thread(
            target=video_worker,
            args=(video_id, video_path, stream_event[video_id]['stop'], stream_event[video_id]['pause']),
            daemon=True
        )
        stream_threads[video_id] = thread
        thread.start()
        print(f"✅ 视频线程已启动: {video_id}")

        return jsonify({
            'success': True,
            'video_id': video_id,
            'stream_url': f'/video_stream/{video_id}',
            'video_info': {
                'filename': video_file.filename,
                'size': os.path.getsize(video_path)
            }
        })
    except Exception as e:
        print(f"💥 启动视频流失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': f'启动失败: {str(e)}'}), 500


# ======== 新增：设置视频倍速接口 ========
@app.route('/set_playback_speed/<video_id>', methods=['POST'])
def set_playback_speed(video_id):
    try:
        data = request.get_json()
        speed = float(data.get('speed', 1.0))
        # 限制倍速范围（0.1-5.0）
        speed = max(0.1, min(5.0, speed))

        with stream_lock:
            if video_id in video_streams:
                video_streams[video_id]['playback_speed'] = speed
                print(f"🔧 视频流 {video_id} 倍速已设置为: {speed}x")

        return jsonify({'success': True, 'speed': speed})
    except Exception as e:
        print(f"💥 设置倍速失败 {video_id}: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


# ======== 暂停/恢复视频流 ========
@app.route('/pause_video_stream/<video_id>', methods=['POST'])
def pause_video_stream(video_id):
    try:
        if video_id not in stream_event:
            return jsonify({'success': False, 'error': '视频流不存在'}), 400

        # 切换暂停状态
        if stream_event[video_id]['pause'].is_set():
            stream_event[video_id]['pause'].clear()
            is_paused = False
            print(f"▶️ 恢复视频流: {video_id}")
        else:
            stream_event[video_id]['pause'].set()
            is_paused = True
            print(f"⏸️ 暂停视频流: {video_id}")

        return jsonify({'success': True, 'is_paused': is_paused})
    except Exception as e:
        print(f"💥 暂停/恢复视频流失败 {video_id}: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


# ======== 终止视频流（修复版） ========
@app.route('/stop_video_stream/<video_id>', methods=['POST'])
def stop_video_stream(video_id):
    try:
        print(f"🛑 收到停止视频流请求: {video_id}")

        # 检查视频流是否存在
        if video_id not in stream_event:
            return jsonify({'success': False, 'error': '视频流不存在'}), 400

        # 获取视频路径用于清理
        video_path = ""
        with stream_lock:
            if video_id in video_streams:
                video_path = video_streams.get(video_id, {}).get('video_path', '')

        # 设置停止事件
        stream_event[video_id]['stop'].set()
        print(f"🛑 已设置停止事件: {video_id}")

        # 等待线程结束（最多2秒）
        if video_id in stream_threads:
            stream_threads[video_id].join(timeout=2.0)
            print(f"✅ 视频线程已终止: {video_id}")

        # ========== 核心修复：立即清理状态 ==========
        with stream_lock:
            # 清理所有状态
            if video_id in stream_event:
                del stream_event[video_id]
                print(f"✅ 已清理stream_event: {video_id}")

            if video_id in stream_threads:
                del stream_threads[video_id]
                print(f"✅ 已清理stream_threads: {video_id}")

            if video_id in video_streams:
                del video_streams[video_id]
                print(f"✅ 已清理video_streams: {video_id}")

        # 异步清理临时文件
        if video_path and os.path.exists(video_path):
            threading.Thread(
                target=async_cleanup_file,
                args=(video_path,),
                daemon=True
            ).start()

        return jsonify({'success': True, 'message': '视频流已终止并清理'})
    except Exception as e:
        print(f"💥 终止视频流失败 {video_id}: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


# ======== 视频工作线程（直播功能） ========
def video_worker(video_id, video_path, stop_event, pause_event):
    """视频工作线程（强化帧存储 + 完整异常捕获 + 倍速/置信度支持）"""
    print(f"🚀 启动视频线程: {video_id}，视频路径: {video_path}")

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ 无法打开视频: {video_path}")
            with stream_lock:
                if video_id in video_streams:
                    del video_streams[video_id]
            return

        # 视频基础信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        base_frame_delay = 1.0 / fps if fps > 0 else 0.033  # 修改：基础延迟
        print(f"📹 视频信息 {video_id}: 分辨率 {width}x{height} | 帧率 {fps} | 总帧数 {total_frames}")

        # 字体配置
        font = ImageFont.load_default()
        font_path = "C:/Windows/Fonts/simhei.ttf" if os.name == 'nt' else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        if os.path.exists(font_path):
            try:
                font = ImageFont.truetype(font_path, 20)
                print(f"✅ 加载字体成功: {font_path}")
            except Exception as e:
                print(f"⚠️ 加载字体失败: {str(e)}")

        frame_count = 0
        start_time = time.time()
        last_frame = b''  # 初始化为空bytes，避免None

        try:
            while not stop_event.is_set():
                # 暂停逻辑
                if pause_event.is_set():
                    time.sleep(0.05)
                    continue

                # 读取帧
                ret, frame = cap.read()
                if not ret:
                    print(f"🔄 视频 {video_id} 播放完毕，循环播放")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_count = 0
                    continue

                # 新增：获取当前倍速和置信度
                playback_speed = 1.0
                current_conf = confidence_threshold
                with stream_lock:
                    if video_id in video_streams:
                        playback_speed = video_streams[video_id].get('playback_speed', 1.0)
                        current_conf = video_streams[video_id].get('confidence', confidence_threshold)

                # YOLO检测（修改：应用置信度）
                image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(image_rgb)
                draw = ImageDraw.Draw(pil_img)

                # 修改：检测时应用置信度阈值
                results = model(pil_img, imgsz=640, conf=current_conf)
                detections = []
                for r in results:
                    for box in r.boxes:
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        cls_id = int(box.cls[0])
                        cls_name = model.names[cls_id]
                        conf = float(box.conf[0])

                        detections.append({
                            "name": cls_name,
                            "confidence": round(conf, 2),
                            "box": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
                        })

                        # 绘制检测框
                        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
                        label = f"{cls_name} {conf:.2f}"
                        text_bbox = draw.textbbox((x1, y1 - 25), label, font=font)
                        draw.rectangle(text_bbox, fill="red")
                        draw.text((x1, y1 - 25), label, font=font, fill="white")

                # 编码帧（强制参数 + 兜底）
                frame_processed = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 90, int(cv2.IMWRITE_JPEG_PROGRESSIVE), 1]
                ret, buffer = cv2.imencode('.jpg', frame_processed, encode_param)
                if ret:
                    last_frame = buffer.tobytes()
                    if frame_count % 10 == 0:
                        print(
                            f"🖼️ 视频流 {video_id} 生成帧 {frame_count}，帧大小：{len(last_frame)} 字节 | 检测目标数：{len(detections)}")
                else:
                    print(f"❌ 视频流 {video_id} 帧 {frame_count} 编码失败，使用上一帧")
                    # 编码失败时使用上一帧，避免断流

                # ========== 核心修复：确保last_frame始终是bytes类型 ==========
                with stream_lock:
                    if video_id in video_streams:
                        # 强制兜底：如果last_frame不是bytes，设为空bytes
                        safe_last_frame = last_frame if isinstance(last_frame, bytes) else b''
                        video_streams[video_id]['last_frame'] = safe_last_frame
                        video_streams[video_id]['last_detections'] = detections
                        video_streams[video_id]['current_frame'] = frame_count
                        video_streams[video_id]['current_fps'] = frame_count / max(0.1, time.time() - start_time)

                # 推送更新
                progress = int((frame_count % total_frames) / total_frames * 100)
                socketio.emit(f'video_update_{video_id}', {
                    'progress': progress,
                    'fps': round(video_streams[video_id]['current_fps'], 1),
                    'detections': detections,
                    'frame': frame_count
                })

                frame_count += 1
                # 修改：应用倍速延迟
                time.sleep(base_frame_delay / playback_speed)

        except Exception as e:
            print(f"💥 视频线程错误 {video_id}: {str(e)}")
            import traceback
            traceback.print_exc()
    except Exception as e:
        print(f"💥 视频线程初始化错误 {video_id}: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        # 释放资源
        if 'cap' in locals():
            cap.release()
            print(f"🔌 已释放视频捕获对象: {video_id}")

        # ========== 核心修复：确保清理状态 ==========
        with stream_lock:
            if video_id in video_streams:
                del video_streams[video_id]
            print(f"✅ 视频线程结束时清理video_streams: {video_id}")

        # 异步清理文件
        threading.Thread(
            target=async_cleanup_file,
            args=(video_path,),
            daemon=True
        ).start()
        print(f"📢 视频流 {video_id} 终止，已触发异步清理")


# ======== 视频流接口（直播功能） ========
@app.route('/video_stream/<video_id>')
def video_stream(video_id):
    """视频流接口（修复版：解决资源清理问题）"""
    boundary = "yolo_video_boundary"

    def generate():
        try:
            # 预生成空白帧（加载中）
            blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            blank_frame[:] = (240, 240, 240)
            cv2.putText(blank_frame, "视频加载中...", (200, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            _, blank_buffer = cv2.imencode('.jpg', blank_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            blank_bytes = blank_buffer.tobytes()
            print(f"📦 视频流 {video_id} 空白帧大小: {len(blank_bytes)} 字节")

            frame_send_count = 0
            error_count = 0
            while True:
                try:
                    # ========== 核心修复：双重检查视频流状态 ==========
                    # 1. 检查视频流是否存在
                    stream_exists = False
                    with stream_lock:
                        stream_exists = video_id in video_streams

                    if not stream_exists:
                        error_count += 1
                        print(f"⚠️ 视频流 {video_id} 不存在 (检查次数: {error_count})，返回空白帧")

                        # 如果连续多次检查都不存在，主动结束流
                        if error_count > 10:
                            print(f"🛑 视频流 {video_id} 连续不存在，主动结束")
                            break

                        yield (b'--' + boundary.encode() + b'\r\n'
                                                           b'Content-Type: image/jpeg\r\n'
                                                           b'Content-Length: ' + str(
                            len(blank_bytes)).encode() + b'\r\n'
                                                         b'\r\n' + blank_bytes + b'\r\n\r\n')
                        time.sleep(0.1)
                        continue

                    # 重置错误计数
                    error_count = 0

                    # 2. 检查终止信号
                    stop_signal = False
                    with stream_lock:
                        if video_id in stream_event:
                            stop_signal = stream_event[video_id]['stop'].is_set()

                    if stop_signal:
                        print(f"🛑 视频流 {video_id} 收到终止信号，停止发送帧")
                        break

                    # 3. 安全获取最新帧（双重锁 + 兜底）
                    frame_bytes = blank_bytes
                    try:
                        with stream_lock:
                            if video_id in video_streams and 'last_frame' in video_streams[video_id]:
                                frame_bytes = video_streams[video_id]['last_frame']
                                # 兜底：如果帧为空，使用空白帧
                                if not frame_bytes:
                                    frame_bytes = blank_bytes
                    except Exception as lock_err:
                        print(f"⚠️ 获取帧时锁冲突: {str(lock_err)}")
                        frame_bytes = blank_bytes

                    # 4. 发送MJPEG帧（强制格式正确）
                    yield (b'--' + boundary.encode() + b'\r\n'
                                                       b'Content-Type: image/jpeg\r\n'
                                                       b'Content-Length: ' + str(len(frame_bytes)).encode() + b'\r\n'
                                                                                                              b'\r\n' + frame_bytes + b'\r\n\r\n')
                    frame_send_count += 1
                    if frame_send_count % 50 == 0:
                        print(f"📤 视频流 {video_id} 已发送 {frame_send_count} 帧，当前帧大小: {len(frame_bytes)} 字节")

                    time.sleep(0.01)
                except GeneratorExit:
                    print(f"🔌 视频流 {video_id} 前端断开连接，已发送 {frame_send_count} 帧")
                    break
                except Exception as frame_err:
                    print(f"💥 帧生成错误 {video_id}: {str(frame_err)}")
                    yield (b'--' + boundary.encode() + b'\r\n'
                                                       b'Content-Type: image/jpeg\r\n'
                                                       b'Content-Length: ' + str(len(blank_bytes)).encode() + b'\r\n'
                                                                                                              b'\r\n' + blank_bytes + b'\r\n\r\n')
                    time.sleep(0.1)

        except Exception as gen_err:
            print(f"💥 生成器初始化错误 {video_id}: {str(gen_err)}")
            import traceback
            traceback.print_exc()

    # 强制返回200状态码
    response = Response(
        generate(),
        mimetype=f'multipart/x-mixed-replace; boundary={boundary}',
        status=200,
        headers={
            'Cache-Control': 'no-cache, no-store, must-revalidate',
            'Pragma': 'no-cache',
            'Expires': '0',
            'X-Content-Type-Options': 'nosniff',
            'Access-Control-Allow-Origin': '*',
            'Access-Control-Allow-Methods': 'GET, OPTIONS',
            'Access-Control-Allow-Headers': 'Content-Type'
        }
    )
    return response


# ======== 删除历史记录 ========
@app.route('/delete_history', methods=['POST'])
def delete_history():
    try:
        data = request.get_json()
        index = data.get('index', -1)
        if index < 0 or index >= len(history):
            return jsonify({'success': False, 'error': '无效的索引'}), 400

        del history[index]
        with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False)

        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ======== 切换模型 ========
@app.route('/switch_model', methods=['POST'])
def switch_model():
    global current_model_name, current_model_type, model
    try:
        data = request.get_json()
        model_name = data.get('model', '')
        if model_name not in MODELS:
            return jsonify({'success': False, 'error': '模型不存在'}), 400

        model_path, model_type = MODELS[model_name]
        current_model_name = model_name
        current_model_type = model_type

        if model_type == "SAM":
            model = SAM(model_path)
            print(f"🔄 已切换到 SAM 模型: {model_name}")
        else:
            model = YOLO(model_path)
            print(f"🔄 已切换到 YOLO 模型: {model_name}")

        return jsonify({'success': True, 'current_model': model_name})
    except Exception as e:
        print(f"💥 切换模型失败: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500


# ======== 主页 ========
@app.route('/')
def index():
    return render_template('index.html', history=history, models=list(MODELS.keys()), current_model=current_model_name)


# ======== 创建静态文件夹 ========
if not os.path.exists('static'):
    os.makedirs('static')

# ======== 程序入口 ========
if __name__ == '__main__':
    # 注册信号处理，优雅退出
    def signal_handler(sig, frame):
        print("\n🛑 收到退出信号，正在清理资源...")
        cleanup_all_streams()
        print("✅ 资源清理完成，程序退出")
        exit(0)


    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # 启动时清理残留
    print("🧹 启动时清理残留视频流...")
    cleanup_all_streams()

    print("🚀 YOLO检测系统启动中...")
    print(f"🌐 访问地址: http://127.0.0.1:5000")
    socketio.run(app, host='0.0.0.0', port=5000, debug=True, allow_unsafe_werkzeug=True)