# SAM3 文字搜索检测功能使用说明

## 功能介绍

新增的SAM3文字搜索检测功能允许用户通过输入文字描述来搜索和检测图像中的目标。

## 使用方法

### 方法一：自动下载（推荐）

1. **直接启动应用**
   ```bash
   python app.py
   ```

2. **首次使用时自动下载**
   - 当你第一次使用SAM3文字搜索功能时，系统会自动从网络下载SAM2模型
   - 模型大小约75MB（sam2_b.pt，中等型号）
   - 下载时间取决于网络速度

3. **等待下载完成**
   - 控制台会显示下载进度
   - 下载完成后会显示模型保存路径

### 方法二：手动下载（可选）

如果自动下载失败，可以使用手动下载脚本：

```bash
python download_sam_model.py
```

下载脚本提供多种选项：
- 从Hugging Face下载SAM2官方模型
- 使用Ultralytics自动下载

## SAM2模型说明

| 模型名称 | 大小 | 速度 | 准确度 | 推荐场景 |
|---------|------|------|--------|---------|
| sam2_t.pt | ~40MB | 最快 | 中等 | 实时检测 |
| sam2_s.pt | ~60MB | 快 | 良好 | 平衡选择 |
| sam2_b.pt | ~75MB | 中等 | 高 | **默认推荐** |
| sam2_l.pt | ~150MB | 慢 | 最高 | 生产环境 |

## 前端使用

1. **打开页面**: 访问 `http://127.0.0.1:5000`

2. **找到SAM3区域**: 页面中有蓝色边框的"SAM3 文字搜索检测"区域

3. **输入搜索文字**:
   - 在文本框中输入要检测的目标描述
   - 例如：火焰、烟雾、人、车、动物等

4. **上传图片**:
   - 点击上传区域选择图片
   - 或直接拖拽图片到上传区域

5. **查看结果**:
   - 检测结果会显示在右侧
   - 包含边界框和置信度信息

## API接口

### 请求
```
POST /text_search_predict
Content-Type: multipart/form-data

参数:
- file: 图片文件
- search_text: 搜索文字（必填）
- confidence: 置信度阈值（可选，0.1-0.9）
```

### 响应
```json
{
  "image": "base64编码的图片",
  "predictions": [
    {
      "name": "搜索文字",
      "confidence": 0.85,
      "box": [x1, y1, x2, y2]
    }
  ],
  "search_text": "搜索的文字"
}
```

## 配置说明

### 修改默认模型

编辑 `app.py` 第35-37行：
```python
SAM3_MODELS = {
    "SAM3模型": "sam2_b.pt"  # 可改为: sam2_t.pt, sam2_s.pt, sam2_l.pt
}
```

### 使用本地模型路径

如果模型已下载到本地，直接指定路径：
```python
SAM3_MODELS = {
    "SAM3模型": "D:/models/sam2_b.pt"  # 你的本地路径
}
```

## 依赖要求

确保安装以下依赖：
```bash
pip install ultralytics
pip install torch torchvision
```

对于从Hugging Face下载：
```bash
pip install huggingface_hub
```

## 注意事项

1. **首次使用**: 首次使用时会自动下载模型，需要等待
2. **网络要求**: 需要能访问GitHub或Hugging Face
3. **模型选择**: 生产环境推荐使用 `sam2_l.pt`（最准确）
4. **内存占用**: SAM模型较大，建议至少8GB内存
5. **GPU加速**: 如有GPU，模型运行速度会显著提升

## 常见问题

### Q: 自动下载失败怎么办？
A: 运行 `python download_sam_model.py` 手动下载

### Q: 如何更换模型？
A: 修改 `app.py` 中的 `SAM3_MODELS["SAM3模型"]` 配置

### Q: 模型保存在哪里？
A: 通常在 `~/.cache/torch/hub/checkpoints/` 或 `~/.ultralytics/models/`

### Q: 文字搜索支持中文吗？
A: 支持，但建议使用英文以获得更好效果

## 官方资源

- SAM 2 论文: https://arxiv.org/abs/2408.06662
- SAM 2 GitHub: https://github.com/facebookresearch/segment-anything-2
- Hugging Face: https://huggingface.co/facebook/sam2-hiera
