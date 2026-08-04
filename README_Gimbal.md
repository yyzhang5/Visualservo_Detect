# 两轴云台目标识别定位跟踪系统 - 前端识别定位技术文档

**文档版本**：1.0  
**更新时间**：2026年06月
**适用系统**：Windows + Python 3.8+  

---

## 目录
1. [系统整体架构](#系统整体架构)
2. [从0开始：YOLO11n深度学习基础](#从0开始yolo11n深度学习基础)
3. [模型训练与导出](#模型训练与导出)
4. [目标识别定位流程](#目标识别定位流程)
5. [坐标系统与串口通信](#坐标系统与串口通信)
6. [轨迹记录与可视化](#轨迹记录与可视化)
7. [定位帧率计算](#定位帧率计算)
8. [关键函数API文档](#关键函数api文档)
9. [性能优化与改进建议](#性能优化与改进建议)

---

## 系统整体架构

### 核心流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                     两轴云台目标跟踪系统前端                     │
└─────────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────┴──────────┐
                    ↓                    ↓
           ┌──────────────────┐  ┌──────────────────┐
           │   本地视频文件   │  │   实时相机采集   │
           │ (MP4/AVI/MOV等)  │  │ (海康工业相机)   │
           └──────────────────┘  └──────────────────┘
                    │                    │
                    └─────────┬──────────┘
                              ↓
                    ┌──────────────────────┐
                    │   帧读取 (Frame I/O)  │
                    │   分辨率：640×640    │
                    │   或原始分辨率       │
                    └──────────────────────┘
                              ↓
                    ┌──────────────────────┐
                    │   图像预处理         │
                    │ • 缩放到640×640     │
                    │ • BGR→RGB转换       │
                    │ • 归一化[0,1]       │
                    │ • 转换为CHW格式     │
                    └──────────────────────┘
                              ↓
           ┌──────────────────────────────────────┐
           │   YOLO11n ONNX神经网络推理           │
           │ • 输入：[1, 3, 640, 640]            │
           │ • 输出：[1, 8400, 6]               │
           │ (8400个检测框，每个6维特征)        │
           └──────────────────────────────────────┘
                              ↓
                    ┌──────────────────────┐
                    │   后处理 (Postproc)   │
                    │ • 坐标缩放还原       │
                    │ • 置信度阈值过滤     │
                    │ • NMS去重            │
                    └──────────────────────┘
                              ↓
           ┌──────────────────────────────────────┐
           │   目标坐标输出                       │
           │ (x1,y1,x2,y2,conf,class_id)        │
           │ 中心点：(u, v) = ((x1+x2)/2, ...)  │
           └──────────────────────────────────────┘
                              ↓
                    ┌─────────┬──────────┐
                    ↓         ↓          ↓
            ┌────────────┐ ┌────────┐ ┌──────────┐
            │ 串口发送   │ │轨迹记录 │ │帧率计算  │
            │给单片机   │ │& 绘图   │ │定位帧率  │
            │(COM5)     │ │        │ │          │
            └────────────┘ └────────┘ └──────────┘
```

### 主要模块说明

| 模块 | 文件 | 功能 |
|------|------|------|
| **视频采集** | `track.py` | 支持本地视频/相机实时流，多源输入 |
| **检测器** | `YOLO11n_ONNX_Detector` 类 | 包装ONNX推理引擎，实现预处理→推理→后处理 |
| **坐标跟踪** | `CoordinateTracker` 类 | 记录目标轨迹，生成(u,v)坐标序列 |
| **串口通信** | `SCI_Write.py` | 将坐标数据序列化后发送给单片机 |
| **模型训练** | `train.py` | 使用Ultralytics YOLO11n训练自定义目标检测模型 |
| **模型评估** | `eval.py` | 验证模型性能，进行预测示例 |

---

## 从0开始：YOLO11n深度学习基础

### 1. YOLO是什么？

**YOLO** (You Only Look Once) 是一种**单阶段目标检测算法**，具有以下特点：

- **单次前向传播**：一次性完成目标分类 + 定位（不同于R-CNN等两阶段方法）
- **实时性强**：速度快，适合实时应用（云台跟踪需要低延迟）
- **端到端训练**：整个网络可直接优化目标检测损失函数

**YOLO发展历程**：
```
YOLO v1 (2015)     Faster YOLO (精度↑)
   ↓                    ↓
YOLOv2/v3          YOLOv5-v10
   ↓                    ↓
多尺度检测         优化架构
   ↓                    ↓
YOLO11 (2024, Ultralytics最新版)
```

### 2. YOLO11n模型架构

YOLO11n (nano = 最小版本) 是轻量级模型，特点：

- **模型大小**：~2.6 MB（.pt），极适合嵌入式/云台实时处理
- **推理速度**：GPU上 ~5-10 ms/帧（>100 FPS）
- **精度**：在COCO数据集上 mAP50≈37%（轻量级模型中优秀）
- **输入尺寸**：通常640×640（可自适应调整）

**网络结构简化图**：

```
┌────────────────────────────────────────────────────────┐
│                  YOLO11n网络结构                       │
├────────────────────────────────────────────────────────┤
│                                                        │
│  输入图像                                              │
│  (1, 3, 640, 640)                                     │
│      │                                                 │
│      ↓                                                 │
│  ┌──────────────┐                                     │
│  │ Backbone骨干网络                                   │
│  │ (特征提取)   │                                     │
│  │ • Conv3×3   │                                     │
│  │ • MaxPool   │                                     │
│  │ • Bottleneck│                                     │
│  └──────────────┘                                     │
│      │                                                 │
│      ↓                                                 │
│  ┌──────────────┐                                     │
│  │ Neck (颈部)  │                                     │
│  │ 多尺度融合   │                                     │
│  │ • FPN        │                                     │
│  │ • PAN        │                                     │
│  └──────────────┘                                     │
│      │                                                 │
│      ↓                                                 │
│  ┌──────────────┐                                     │
│  │ Head (检测头)│                                     │
│  │ 预测框和置信度│                                    │
│  │ • 坐标回归   │                                     │
│  │ • 置信度分类 │                                     │
│  └──────────────┘                                     │
│      │                                                 │
│      ↓                                                 │
│  输出张量                                              │
│  (1, 8400, 6)  ← 8400个候选框，每个6维                │
│  [x, y, w, h, conf, class]                           │
│                                                        │
└────────────────────────────────────────────────────────┘
```

### 3. 核心概念解释

#### 3.1 Bounding Box (边界框)

YOLO输出的边界框包含4个坐标：

```
┌─────────────────────────────────┐
│                                 │
│   ┌──────────────────────────┐  │  ← 左上角 (x1, y1)
│   │                          │  │
│   │    ┌────────────────┐    │  │
│   │    │  中心点(cx,cy) │    │  │
│   │    │     ○          │    │  │
│   │    └────────────────┘    │  │
│   │                          │  │
│   └──────────────────────────┘  │  ← 右下角 (x2, y2)
│                                 │
└─────────────────────────────────┘

YOLO输出格式：(cx, cy, w, h) → 中心坐标+宽高
转换为目标坐标：x1 = cx - w/2, y1 = cy - h/2, ...
```

#### 3.2 置信度 (Confidence Score)

- **定义**：模型对检测框内**是否含有目标**的信心度，范围 [0, 1]
- **计算**：置信度 = P(目标存在) × IOU(预测框, 真实框)
- **用途**：
  - 值 > 阈值（如0.25）才保留检测框
  - 用于NMS排序，去除低置信度框

```
置信度阈值示意：
┌──────────────────┬─────────────────┬─────────────────┐
│ 置信度 < 0.2     │ 0.2-0.5         │ 置信度 > 0.5    │
│                  │                 │                 │
│ × 丢弃           │ △ 需要NMS判断   │ ✓ 保留         │
│                  │                 │                 │
└──────────────────┴─────────────────┴─────────────────┘
```

#### 3.3 NMS (Non-Maximum Suppression) 非极大值抑制

**问题**：同一个目标可能被预测多个重叠框

**解决方案**：NMS算法
1. 按置信度从高到低排序所有框
2. 选择置信度最高的框 → **保留**
3. 计算该框与其他框的IOU（交并比）
4. 删除IOU > 阈值（如0.45）的框
5. 重复步骤2-4

```
NMS演示（俯视图）：

输入：3个重叠的检测框
  ┌─────────┐
  │  Conf:0.9│    ← 保留 (IOU最高)
  ├────┬────┤
  │    │Conf│
  │    │0.7 │    ← 删除 (IOU > 0.45)
  └────┼────┘
       │Conf:0.6
       │       ← 保留 (与最高分无重叠)
       └─────┘

输出：2个框
```

#### 3.4 云台坐标系 (u, v)

在本系统中，(u, v) 是**云台控制的输入**：

```
┌─────────────────────────────────┐
│  检测出的图像帧 (分辨率：WxH)   │
│                                 │
│  (0,0)                          │ (W, 0)
│    ╔═════════════════════════╗  │
│    ║                         ║  │
│    ║        ┌────────────┐   ║  │
│    ║        │ 无人机目标 │   ║  │
│    ║        │  中心(u,v) │   ║  │
│    ║        │     ●      │   ║  │
│    ║        └────────────┘   ║  │
│    ║                         ║  │
│    ╚═════════════════════════╝  │
│  (0,H)                    (W, H)│
│                                 │
└─────────────────────────────────┘

其中：
• u = (x1 + x2) / 2  ← 目标中心X坐标（左右轴）
• v = (y1 + y2) / 2  ← 目标中心Y坐标（上下轴）

云台控制逻辑：
• u值大于图像中心 → 云台向右转
• u值小于图像中心 → 云台向左转
• v值大于图像中心 → 云台向下转
• v值小于图像中心 → 云台向上转
```

---

## 模型训练与导出

### 1. 训练流程

#### 1.1 准备数据集

```
数据集结构：
OUT_UAVdataset/
├── images/
│   ├── train/        ← 80% 训练图像 (~800张)
│   └── val/          ← 20% 验证图像 (~200张)
├── labels/
│   ├── train/        ← 对应标注文件 (.txt)
│   └── val/
└── dataset.yaml      ← 数据集配置文件

dataset.yaml 内容示例：
---
path: /path/to/OUT_UAVdataset
train: images/train
val: images/val

nc: 1                # 类别数（仅识别无人机1类）
names: ['UAV']      # 类别名称
```

#### 1.2 标注工具（LabelMe）

```bash
# 1. 安装
pip install labelme

# 2. 启动GUI工具
labelme

# 3. 使用流程
#    打开 sample_images 文件夹 → 逐图标注 → 保存为JSON

# 4. 转换为YOLO格式
python lebelme2YOLOlabel.py
# 生成 OUT_UAVdataset/ 目录
```

#### 1.3 开始训练

**脚本**：[train.py](train.py)

```python
# 关键配置参数
dataset_yaml = "OUT_UAVdataset/dataset.yaml"
model_name = "model/yolo11n.pt"  # 预训练模型（已包含ImageNet预训练权重）
epochs = 200                      # 训练轮数（通常50-200）
imgsz = 640                      # 输入图像尺寸
batch_size = 5                   # 批次大小（GPU显存允许范围）
device = 'cuda'                  # 使用GPU加速
```

**执行训练**：

```bash
python train.py

# 输出示例：
# 加载模型: model/yolo11n.pt
# 开始训练...
# 
# Epoch 1/200  [████████░░] - 15s/epoch - loss: 2.456
# Epoch 2/200  [████████░░] - 14s/epoch - loss: 1.823
# ...
# 
# 训练完成!
# 最佳模型: OUT_UAV_training/OUT_UAV_detection/weights/best.pt
```

**输出结果**：

```
OUT_UAV_training/
└── OUT_UAV_detection/
    ├── weights/
    │   ├── best.pt      ← 精度最高的模型
    │   └── last.pt      ← 最后一轮的模型
    ├── results.csv      ← 训练曲线数据
    └── ...
```

### 2. 模型导出为ONNX

**为什么导出ONNX？**
- `.pt` 格式需要PyTorch环境（大，~100MB依赖）
- `ONNX` 格式与框架无关，推理速度更快
- 便于部署到嵌入式设备

**导出流程**：

```bash
python train.py
# 自动调用 export_model(best_model_path, "onnx")
# 生成：OUT_UAV_training/OUT_UAV_detection/weights/best.onnx (~5-10MB)
```

**或手动导出**：

```python
from ultralytics import YOLO

model = YOLO("OUT_UAV_training/OUT_UAV_detection/weights/best.pt")
export_path = model.export(format="onnx")
print(f"模型已导出至: {export_path}")
```

**验证导出成功**：

```python
import onnxruntime as ort

session = ort.InferenceSession("OUT_UAV_training/OUT_UAV_detection/weights/best.onnx")
print("ONNX模型加载成功！")
print(f"输入: {session.get_inputs()[0].name}, 形状: {session.get_inputs()[0].shape}")
print(f"输出: {session.get_outputs()[0].name}, 形状: {session.get_outputs()[0].shape}")
```

---

## 目标识别定位流程

### 1. 输入源配置

在 `track.py` 的 `main()` 函数中配置：

```python
# ========== 配置区域 ==========

# 方案1：本地视频文件
input_source = r"D:\Bit study\Visual\UVA_Yolo\videos\50mm\clip_01_145s_153s.avi"

# 方案2：电脑默认摄像头（OpenCV）
input_source = 0  # 或 'camera'

# 方案3：海康工业相机SDK实时采集
input_source = 'sdk'  # 或 'camera_sdk'

# 模型路径
model_path = "Out_UAV_training/Out_UAV_detection/weights/best.onnx"

# 输出视频路径（可选，若为None则不保存）
output_path = None  
# output_path = r"D:\results\tracking_output.mp4"

# 置信度阈值（0.0-1.0，越小越敏感，可能误检）
conf_threshold = 0.5

# 最大处理帧数（None=无限制，用于测试时快速验证）
max_frames = None
# max_frames = 500

# ========== 执行 ==========
process_video(
    input_source=input_source,
    model_path=model_path,
    output_path=output_path,
    conf_threshold=conf_threshold,
    max_frames=max_frames
)
```

### 2. 完整推理流程详解

#### 2.1 预处理 (Preprocessing)

**代码位置**：`YOLO11n_ONNX_Detector.preprocess()`

```python
def preprocess(self, image):
    """
    输入：OpenCV图像 (H, W, 3) 格式为BGR
    输出：ONNX推理所需的张量
    """
    
    # 步骤1：缩放到640×640（YOLO标准输入）
    img = cv2.resize(image, (640, 640))
    # 例：输入 (1080, 1920, 3) → 输出 (640, 640, 3)
    
    # 步骤2：颜色空间转换 BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # OpenCV使用BGR，而YOLO期望RGB
    
    # 步骤3：像素值归一化 [0, 255] → [0, 1]
    img = img.astype(np.float32) / 255.0
    # 归一化加快梯度计算，稳定训练
    
    # 步骤4：维度转换 HWC → CHW (通道优先)
    img = img.transpose(2, 0, 1)
    # ONNX期望 (C, H, W) = (3, 640, 640)
    # (H, W, C) → (C, H, W)
    
    # 步骤5：添加批次维度 → NCHW
    img = np.expand_dims(img, axis=0)
    # 单张图像 → 批大小1：(1, 3, 640, 640)
    
    return img  # 形状：(1, 3, 640, 640)
```

**预处理示意图**：

```
原始帧 (OpenCV读取)
(1080, 1920, 3) - BGR
     │
     ↓ cv2.resize
(640, 640, 3) - BGR
     │
     ↓ cv2.cvtColor (BGR→RGB)
(640, 640, 3) - RGB
     │
     ↓ / 255.0 归一化
(640, 640, 3) - [0, 1]范围的float32
     │
     ↓ transpose(2,0,1)
(3, 640, 640) - CHW格式
     │
     ↓ expand_dims(0)
(1, 3, 640, 640) - NCHW格式（批处理）
     │
     → ONNX推理模型输入 ✓
```

#### 2.2 神经网络推理 (Inference)

**代码位置**：`YOLOv8_ONNX_Detector.detect()`

```python
def detect(self, image):
    """
    核心推理调用
    """
    # 步骤1：预处理
    input_tensor = self.preprocess(image)
    
    # 步骤2：ONNX推理 ← 神经网络计算
    outputs = self.session.run(
        [self.output_name],           # 输出节点名
        {self.input_name: input_tensor}  # 输入张量
    )[0]
    
    # 步骤3：后处理
    detections = self.postprocess(outputs, image.shape)
    
    return detections
```

**ONNX推理流程**：

```
输入张量：(1, 3, 640, 640)
    │
    ↓ ┌─────────────────────────────────┐
      │                                 │
      │  YOLO11n神经网络 (GPU/CPU)     │
      │  • 8个卷积层                    │
      │  • 特征融合（FPN+PAN）        │
      │  • 检测头输出                   │
      │                                 │
      └─────────────────────────────────┘
    ↓
输出张量：(1, 8400, 6)
    ├─ 8400：图像上所有候选框（80×80+40×40+20×20网格）
    └─ 6：[cx, cy, w, h, 置信度, 类别_score]
```

#### 2.3 后处理 (Postprocessing)

**代码位置**：`YOLO11n_ONNX_Detector.postprocess()`

**步骤1：解析输出**

```python
predictions = np.squeeze(outputs).T  # (8400, 6)
# squeeze：移除大小为1的维度
# .T：转置，便于逐行处理每个框

# 形状说明：
# - 8400：不同尺度网格的所有候选框
# - 6：[cx, cy, w, h, obj_conf, cls_score]
```

**步骤2：置信度过滤**

```python
confidences = predictions[:, 4]  # 提取置信度列
indices = np.where(confidences > conf_threshold)[0]
# 只保留置信度 > 阈值 的框

# 例如：conf_threshold = 0.25
# 置信度: [0.1, 0.3, 0.8, 0.2, 0.6]
# 保留索引: [1, 2, 4]  （对应 0.3, 0.8, 0.6）
```

**步骤3：坐标缩放还原**

```python
# YOLO输出的坐标是相对于640×640的
# 需要还原到原始图像大小

orig_h, orig_w = original_shape[:2]  # 原始帧高宽
input_h, input_w = 640, 640           # 输入尺寸

for i in indices:
    x, y, w, h = predictions[i, :4]  # 模型输出坐标
    
    # 从中心坐标+宽高 转换为 左上右下坐标
    x1 = (x - w/2) / input_w * orig_w  ← 缩放到原始宽度
    y1 = (y - h/2) / input_h * orig_h  ← 缩放到原始高度
    x2 = (x + w/2) / input_w * orig_w
    y2 = (y + h/2) / input_h * orig_h
    
    # 边界裁剪（防止坐标超出图像范围）
    x1 = max(0, min(orig_w, x1))
    y1 = max(0, min(orig_h, y1))
    x2 = max(0, min(orig_w, x2))
    y2 = max(0, min(orig_h, y2))
```

**步骤4：NMS非极大值抑制**

```python
# 准备NMS输入
boxes_array = np.array(valid_boxes)     # 所有保留的框
scores_array = np.array(valid_confidences)  # 对应置信度

# 调用OpenCV的NMS实现
indices_nms = cv2.dnn.NMSBoxes(
    boxes_array.tolist(),
    scores_array.tolist(),
    conf_threshold,      # 置信度阈值
    iou_threshold=0.45   # IOU阈值：IOU>45% 则视为重复
)

# NMS示例：
# 输入：[框1(conf=0.9), 框2(conf=0.8, IOU=0.6), 框3(conf=0.7)]
# 输出：[0, 2]  ← 保留框1和框3，删除框2（与框1重叠IOU>0.45）
```

**步骤5：最终输出**

```python
detections = []
for idx in indices_nms:
    x1, y1, x2, y2 = valid_boxes[idx]
    confidence = valid_confidences[idx]
    class_id = valid_class_ids[idx]
    
    # 返回格式：(x1, y1, x2, y2, confidence, class_id)
    detections.append((x1, y1, x2, y2, confidence, class_id))

return detections  # 例：[(100, 200, 300, 400, 0.95, 0)]
```

### 3. 帧率性能统计

在推理过程中，系统会统计处理性能：

```python
processing_times = []  # 每帧处理时间(秒)

# 每处理完一帧，记录处理时间
start_time = time.time()
detections = detector.detect(frame)
processing_time = time.time() - start_time
processing_times.append(processing_time)

# 处理完全部视频后
if processing_times:
    avg_time = np.mean(processing_times)
    avg_fps = 1.0 / avg_time
    
    print(f"平均处理时间: {avg_time*1000:.2f}ms")
    print(f"平均推理帧率: {avg_fps:.2f} FPS")
```

---

## 坐标系统与串口通信

### 1. 坐标系统说明

```
┌───────────────────────────────────┐
│  图像坐标系 (u, v)                 │
├───────────────────────────────────┤
│                                   │
│   u轴(左右) →                     │
│   (0,0) ┌────────────────┐        │
│     ↓  │                │(W, 0)  │
│   v轴  │    ┌────────┐  │        │
│  (上下) │    │ UAV目标│  │        │
│     │  │    │ (u,v) │  │        │
│     ↓  │    └────────┘  │        │
│        │                │        │
│        └────────────────┘        │
│       (0,H)         (W, H)       │
│                                   │
│ 其中：                             │
│ • u = 目标中心X坐标 (0~W)        │
│ • v = 目标中心Y坐标 (0~H)        │
│ • W = 图像宽度 (通常640)         │
│ • H = 图像高度 (通常480/640)     │
│                                   │
└───────────────────────────────────┘

云台控制映射：
┌─────────────────┬──────────────────────┐
│ 目标位置        │ 云台控制方向         │
├─────────────────┼──────────────────────┤
│ u < W/2         │ 向左转（减小u）      │
│ u > W/2         │ 向右转（增大u）      │
│ v < H/2         │ 向上转（减小v）      │
│ v > H/2         │ 向下转（增大v）      │
└─────────────────┴──────────────────────┘
```

### 2. 坐标提取

**代码**：`draw_detections()` 函数

```python
def draw_detections(self, image, detections):
    """
    从检测框计算目标中心坐标
    """
    detections_with_coords = []
    
    for x1, y1, x2, y2, confidence, class_id in detections:
        # 计算中心坐标
        center_u = (x1 + x2) // 2  ← u轴（左右）
        center_v = (y1 + y2) // 2  ← v轴（上下）
        
        # 返回扩展信息
        detections_with_coords.append(
            (x1, y1, x2, y2, confidence, class_id, center_u, center_v)
        )
        
        # 在图像上绘制
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 框
        cv2.circle(image, (center_u, center_v), 5, (0, 0, 255), -1)  # 中心点
    
    return image, detections_with_coords
```

### 3. 串口通信协议

**文件**：`SCI_Write.py`

#### 3.1 数据包格式

```
┌──────────────────────────────────────────────────┐
│         SCI串口通信数据包结构                    │
├──────────────────────────────────────────────────┤
│                                                  │
│  包头  |控制|  数据1 (u坐标)  |  数据2 (v坐标)  │包尾
│ AA 55 |Ctrl|Low High 00 00|Low High 00 00| 0D  │
│  2字节 |1B  |     4字节    |     4字节   | 1B  │
│       (256)|               |             |     │
│                                                  │
│ 总长度：12字节                                  │
│                                                  │
├──────────────────────────────────────────────────┤
│ 字段说明：                                      │
│                                                  │
│ • 包头 (AA 55)                                  │
│   固定同步字节，标识数据包开始                 │
│                                                  │
│ • 控制字 (Ctrl, 1字节)                         │
│   范围：0x00-0xFF (0-255)                      │
│   作用：指示云台控制模式或工作状态             │
│                                                  │
│ • 数据1：u坐标 (小端序int16)                   │
│   [3]Low = u & 0xFF        (低字节)            │
│   [4]High = (u >> 8) & 0xFF (高字节)          │
│   [5:6] = 00 00 (填充字节)                    │
│   范围：-32768~32767                           │
│   含义：目标中心左右位置                       │
│                                                  │
│ • 数据2：v坐标 (小端序int16)                   │
│   [7]Low = v & 0xFF                           │
│   [8]High = (v >> 8) & 0xFF                   │
│   [9:10] = 00 00 (填充字节)                   │
│   范围：-32768~32767                           │
│   含义：目标中心上下位置                       │
│                                                  │
│ • 包尾 (0D)                                     │
│   固定字节，标识数据包结束                     │
│                                                  │
└──────────────────────────────────────────────────┘

例子：发送 (u=640, v=480) 的数据包

640 = 0x0280  (小端序：80 02)
480 = 0x01E0  (小端序：E0 01)

包内容：
AA | 55 | 02 | 80 | 02 | 00 | 00 | E0 | 01 | 00 | 00 | 0D
0  | 1  | 2  | 3  | 4  | 5  | 6  | 7  | 8  | 9  | 10 | 11
```

#### 3.2 串口参数配置

**文件**：`Initial_SCi.py`

```python
def initialize_serial_port(port='COM5', baudrate=115200, timeout=1):
    """
    初始化串口连接
    """
    ser = serial.Serial(
        port=port,                    # 串口号 (COM5, COM6等)
        baudrate=115200,              # 波特率 (必须与单片机一致！)
        bytesize=serial.EIGHTBITS,    # 数据位：8
        parity=serial.PARITY_EVEN,    # 校验位：偶校验
        stopbits=serial.STOPBITS_ONE, # 停止位：1
        timeout=1                     # 读取超时：1秒
    )
    return ser
```

**串口参数对应关系**：

| 参数 | 值 | 说明 |
|------|-----|------|
| 端口 | COM5 | 与单片机连接的COM端口 |
| 波特率 | 115200 | **必须与单片机一致** |
| 数据位 | 8 | 标准配置 |
| 校验位 | 偶校验 | 数据完整性检查 |
| 停止位 | 1 | 标准配置 |

#### 3.3 发送坐标

**代码**：`sci_write()` 函数

```python
def sci_write(serial_port, data1, data2, control):
    """
    发送数据包到串口
    
    参数：
    - serial_port: 串口对象
    - data1: 十进制u坐标 (int)
    - data2: 十进制v坐标 (int)
    - control: 控制字 (int, 0-255)
    """
    
    # 转换为int16小端序字节
    d1_bytes = struct.pack('<h', int(data1))  # '<h' = 小端int16
    d2_bytes = struct.pack('<h', int(data2))
    
    # 构建数据包
    send_data = bytearray([
        0xAA,           # 包头[0]
        0x55,           # 包头[1]
        control & 0xFF, # 控制字[2]
        d1_bytes[0],    # u坐标低字节[3]
        d1_bytes[1],    # u坐标高字节[4]
        0x00,           # 填充[5]
        0x00,           # 填充[6]
        d2_bytes[0],    # v坐标低字节[7]
        d2_bytes[1],    # v坐标高字节[8]
        0x00,           # 填充[9]
        0x00,           # 填充[10]
        0x0D            # 包尾[11]
    ])
    
    # 发送
    serial_port.write(send_data)
    print(f"发送数据包: u={data1}, v={data2}")
```

**使用示例**：

```python
# 初始化
serial_port = initialize_serial_port(port='COM5', baudrate=115200)

# 检测到目标，获得坐标
center_u, center_v = 640, 480

# 发送给单片机
sci_write(
    serial_port,
    data1=center_u,      # u坐标（左右）
    data2=center_v,      # v坐标（上下）
    control=0x02         # 控制字
)

# 关闭
serial_port.close()
```

---

## 轨迹记录与可视化

### 1. 坐标跟踪器

**代码**：`CoordinateTracker` 类

```python
class CoordinateTracker:
    """
    记录目标轨迹数据
    """
    def __init__(self, image_width=1920, image_height=1080):
        self.u_coordinates = []  # u坐标序列
        self.v_coordinates = []  # v坐标序列
        self.frame_numbers = []  # 帧号序列
    
    def add_coordinates(self, frame_count, detections):
        """
        添加当前帧的坐标
        
        参数：
        - frame_count: 帧号 (int)
        - detections: 检测结果列表
                     [(x1,y1,x2,y2,conf,class_id,center_u,center_v)]
        """
        if detections:
            # 获取第一个检测目标的中心坐标
            x1, y1, x2, y2, conf, cls_id, center_u, center_v = detections[0]
            
            # 记录
            self.frame_numbers.append(frame_count)
            self.u_coordinates.append(center_u)
            self.v_coordinates.append(center_v)
```

### 2. 轨迹曲线绘图

```python
def plot_coordinates(self, save_path=None):
    """
    绘制(u,v)随时间变化的曲线
    """
    import matplotlib.pyplot as plt
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # 绘制u坐标曲线（左右轴）
    ax1.plot(self.frame_numbers, self.u_coordinates, 'b-', linewidth=2)
    ax1.set_xlabel('Frame Number')
    ax1.set_ylabel('u Coordinate (pixels)')
    ax1.set_title('Target u Coordinate (Left-Right) Over Time')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, self.image_width)
    
    # 绘制v坐标曲线（上下轴）
    ax2.plot(self.frame_numbers, self.v_coordinates, 'r-', linewidth=2)
    ax2.set_xlabel('Frame Number')
    ax2.set_ylabel('v Coordinate (pixels)')
    ax2.set_title('Target v Coordinate (Up-Down) Over Time')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, self.image_height)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"曲线已保存: {save_path}")
    
    plt.show()
```

**输出示例**：

```
曲线图显示：
┌─────────────────────────────────────────┐
│  u坐标随时间变化 (左右轴移动规律)       │
│  u(pixels)                              │
│  800│         ╱╲                        │
│     │        ╱  ╲      ╱╲              │
│  600│───────╱────╲────╱──╲─────        │
│     │      ╱      ╲  ╱    ╲            │
│  400│  ───╱────────╲╱──────╲──        │
│     │                                   │
│     └─────────────────────────────────  │
│     0   100  200  300  400  500帧数    │
│                                        │
├─────────────────────────────────────────┤
│  v坐标随时间变化 (上下轴移动规律)      │
│  v(pixels)                              │
│  600│  ╲╱╲╱                            │
│     │ ╱    ╲  ╱──╲                    │
│  400│ ╱──────╲╱────╲    ╱──           │
│     │                 ╲╱               │
│  200│                                   │
│     │                                   │
│     └─────────────────────────────────  │
│     0   100  200  300  400  500帧数    │
└─────────────────────────────────────────┘

分析：
• u轴：稳定在600±200，说明目标在图像水平中心附近
• v轴：振荡在300~500，说明目标上下移动
```

### 3. 坐标数据文件保存

```python
def save_coordinates_to_file(self, file_path):
    """
    保存坐标数据为CSV文件
    """
    with open(file_path, 'w') as f:
        f.write("frame_number,u_coordinate,v_coordinate\n")
        for frame, u, v in zip(self.frame_numbers, self.u_coordinates, self.v_coordinates):
            f.write(f"{frame},{u},{v}\n")
    print(f"坐标数据已保存: {file_path}")
```

**输出格式**（`coordinates_data.csv`）：

```csv
frame_number,u_coordinate,v_coordinate
1,640,480
2,642,479
3,645,478
4,650,477
5,655,480
...
```

可用Excel或Python pandas进行后续分析：

```python
import pandas as pd

data = pd.read_csv("coordinates_data.csv")
print(f"平均u坐标: {data['u_coordinate'].mean():.1f}")
print(f"u坐标范围: [{data['u_coordinate'].min()}, {data['u_coordinate'].max()}]")
print(f"v坐标标准差: {data['v_coordinate'].std():.2f}")
```

---

## 定位帧率计算

### 1. 帧率定义

```
┌──────────────────────────────────────────┐
│           推理帧率 vs 定位帧率           │
├──────────────────────────────────────────┤
│                                          │
│ • 推理帧率 (Inference FPS)               │
│   定义：神经网络每秒处理的图像帧数      │
│   计算：FPS = 1 / 平均推理时间(秒)     │
│                                          │
│ • 定位帧率 (Localization FPS)           │
│   定义：每秒成功定位到目标的次数        │
│   计算：FPS = 成功定位帧数 / 总时间     │
│   区别：某些帧可能未检测到目标          │
│                                          │
└──────────────────────────────────────────┘
```

### 2. 帧率统计代码

**位置**：`process_video()` 函数结尾

```python
# 记录每帧处理时间
processing_times = []

for frame_count in range(total_frames):
    start_time = time.time()
    
    # 推理
    detections = detector.detect(frame)
    
    # 记录处理时间
    processing_time = time.time() - start_time
    processing_times.append(processing_time)
    
    # 定位帧数统计
    if detections:
        total_detections += len(detections)

# 处理完成后统计
if processing_times:
    avg_processing_time = np.mean(processing_times)
    min_processing_time = np.min(processing_times)
    max_processing_time = np.max(processing_times)
    
    avg_fps = 1.0 / avg_processing_time
    max_fps = 1.0 / min_processing_time
    min_fps = 1.0 / max_processing_time
    
    print(f"\n══════════════════════════════════")
    print(f"  推理帧率统计")
    print(f"══════════════════════════════════")
    print(f"总处理帧数: {len(processing_times)}")
    print(f"总处理时间: {np.sum(processing_times):.2f}s")
    print(f"平均处理时间: {avg_processing_time*1000:.2f}ms")
    print(f"推理帧率范围: {min_fps:.2f} ~ {max_fps:.2f} FPS")
    print(f"平均推理帧率: {avg_fps:.2f} FPS")
    print(f"══════════════════════════════════")
    
    # 定位帧率（仅检测到目标的帧）
    if total_detections > 0:
        localization_fps = total_detections / np.sum(processing_times)
        print(f"\n定位帧率: {localization_fps:.2f} FPS")
        print(f"(检测到 {total_detections} 个目标，共 {len(processing_times)} 帧)")
```

### 3. 性能指标展示

**典型输出**：

```
══════════════════════════════════
  推理帧率统计
══════════════════════════════════
总处理帧数: 1000
总处理时间: 15.32s
平均处理时间: 15.32ms
推理帧率范围: 45.23 ~ 72.46 FPS
平均推理帧率: 65.27 FPS
══════════════════════════════════

定位帧率: 62.51 FPS
(检测到 961 个目标，共 1000 帧)

最终统计 - 已处理帧数: 1000, 平均每帧: 15.32ms, 平均帧率: 65.27 FPS
```

**性能解读**：

| 指标 | 含义 | 目标系统要求 |
|------|------|------------|
| 平均推理帧率 | 推理系统每秒处理帧数 | **≥50 FPS** (实时跟踪需求) |
| 定位帧率 | 实际定位目标帧率 | **≥30 FPS** (视觉流畅) |
| 平均延迟 | 单帧处理耗时 | **≤20ms** (人眼可接受) |

---

## 关键函数API文档

### 1. YOLO11n_ONNX_Detector 类

#### 初始化

```python
detector = YOLO11n_ONNX_Detector(
    model_path="Out_UAV_training/Out_UAV_detection/weights/best.onnx",
    conf_threshold=0.25,  # 置信度阈值
    iou_threshold=0.45,   # NMS的IOU阈值
    debug=False           # 调试模式
)
```

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| model_path | str | - | ONNX模型文件路径 |
| conf_threshold | float | 0.25 | [0, 1]，越小检测越灵敏，易误检 |
| iou_threshold | float | 0.45 | [0, 1]，IOU阈值，控制NMS去重力度 |
| debug | bool | False | 启用后打印中间调试信息 |

#### 方法：detect()

```python
detections = detector.detect(image)

# 输入
image: numpy.ndarray (H, W, 3) 格式为BGR (OpenCV读取)

# 输出
detections: list of tuple
    [(x1, y1, x2, y2, confidence, class_id), ...]
    - x1, y1: 左上角坐标
    - x2, y2: 右下角坐标
    - confidence: 置信度 [0, 1]
    - class_id: 类别ID (本系统为0，单类别)
```

**使用示例**：

```python
import cv2

frame = cv2.imread("test.jpg")
detections = detector.detect(frame)

if detections:
    for x1, y1, x2, y2, conf, cls_id in detections:
        print(f"检测到目标: 置信度={conf:.2f}")
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
else:
    print("未检测到目标")
```

#### 方法：draw_detections()

```python
result_frame, detections_with_coords = detector.draw_detections(
    image=frame,
    detections=detections,
    class_names=None,
    frame_info={'frame_count': 1}
)

# 输入
image: 原始图像
detections: detect()的输出
class_names: 类别名称列表，可选
frame_info: 帧信息字典

# 输出
result_frame: 绘制了框和文字的图像
detections_with_coords: 扩展信息
    [(x1, y1, x2, y2, conf, cls_id, center_u, center_v), ...]
```

### 2. CoordinateTracker 类

#### 初始化

```python
tracker = CoordinateTracker(image_width=1920, image_height=1080)
```

#### 方法：add_coordinates()

```python
tracker.add_coordinates(frame_count=100, detections=detections_with_coords)
```

#### 方法：plot_coordinates()

```python
tracker.plot_coordinates(save_path="trajectory.png")
```

#### 方法：save_coordinates_to_file()

```python
tracker.save_coordinates_to_file("coordinates_data.csv")
```

### 3. 串口通信函数

#### initialize_serial_port()

```python
serial_port = initialize_serial_port(
    port='COM5',
    baudrate=115200,
    timeout=1
)

# 返回
serial.Serial 对象
# 异常
serial.SerialException: 串口打开失败
```

#### sci_write()

```python
sci_write(
    serial_port=serial_port,
    data1=640,      # u坐标
    data2=480,      # v坐标
    control=0x02    # 控制字
)

# 返回
True: 发送成功
False: 发送失败
```

#### close_serial_port()

```python
close_serial_port(serial_port)
```

### 4. 视频处理主函数

#### process_video()

```python
process_video(
    input_source=0,                    # 或 'sdk', 或 视频文件路径
    model_path="model.onnx",
    output_path=None,                  # 可选：保存结果视频
    conf_threshold=0.5,
    debug=False,
    max_frames=None
)
```

| 参数 | 说明 |
|------|------|
| input_source | 0:默认摄像头 / 'camera':同0 / 'sdk':工业相机 / 字符串:视频文件路径 |
| model_path | ONNX模型路径 |
| output_path | 输出视频路径（None=不保存） |
| conf_threshold | 置信度阈值 |
| debug | 调试模式 |
| max_frames | 最大处理帧数（测试用）|

---

## 性能优化与改进建议

### 1. 当前系统瓶颈分析

```
┌─────────────────────────────────────────┐
│       处理流程耗时分析                  │
├─────────────────────────────────────────┤
│                                         │
│ 帧读取:           ~2ms  (10%)          │ ← 相对快
│ 图像预处理:       ~1ms  (5%)           │ ← 快
│ YOLO推理:         ~12ms (60%)          │ ← 最慢！
│ NMS后处理:        ~2ms  (10%)          │ ← 快
│ 绘图+显示:        ~3ms  (15%)          │ ← 中等
│                                         │
│ 总计:             ~20ms (50FPS)        │
│                                         │
└─────────────────────────────────────────┘

主要瓶颈：
1. YOLO推理 (60%)  ← 神经网络计算密集
2. 显示渲染 (15%)  ← OpenCV图像处理
3. 帧读取 (10%)    ← I/O操作
```

### 2. 优化建议

#### 2.1 模型优化

**当前状态**：使用YOLO11n（已是轻量级）

**进一步优化方案**：

| 方案 | 优势 | 劣势 | 实施难度 |
|------|------|------|---------|
| **量化(Quantization)** | 加速2-3倍，模型减小75% | 精度下降2-3% | 中等 |
| **剪枝(Pruning)** | 加速20-30% | 精度下降3-5% | 高 |
| **蒸馏(Distillation)** | 加速显著，精度保持 | 需大量训练数据 | 高 |
| **切换YOLOv8n** | 推理快10%，现有框架兼容 | 精度略低1-2% | 低 |

**建议优先方案**：整数量化 (INT8)

```python
# 量化导出（Ultralytics支持）
from ultralytics import YOLO

model = YOLO("best.pt")
# 导出为INT8量化ONNX
export_path = model.export(format="onnx", int8=True)

# 预期效果
# • 模型大小：2.6MB → 0.7MB
# • 推理速度：12ms → 4-6ms
# • 精度损失：< 1%
```

#### 2.2 推理引擎优化

**当前**：ONNX Runtime (CPU/GPU)

**改进方案**：

```python
# 方案1：强制GPU推理
session = ort.InferenceSession(
    model_path,
    providers=['CUDAExecutionProvider']  # 移除CPU fallback
)

# 方案2：TensorRT加速（需NVIDIA GPU）
# 速度提升：3-4倍
# 安装：pip install tensorrt

import tensorrt as trt
# 将ONNX转换为TensorRT engine
# 预期：12ms → 3-4ms

# 方案3：OpenVINO (Intel优化)
# 安装：pip install openvino
# 预期：12ms → 5-8ms
```

#### 2.3 帧处理管道优化

**当前问题**：串行处理（帧读取→推理→显示）

**改进方案**：多线程管道

```python
# 已部分实现，可进一步优化

# 当前架构
帧读取 → 推理 → 显示
(阻塞)    (阻塞)  (阻塞)
  1s       1s      1s    = 3s

# 优化后（管道化）
帧读取 → 推理 → 显示
   |       |      |
   └→ ────┴─→ ───┘  (并行)
预期加速：3倍 → 完成时间 1s

实施：
1. 增加队列缓冲区大小
2. 动态调整线程优先级
3. 使用GPU异步推理

参考代码：已在 track.py 第700-805行实现
```

#### 2.4 图像预处理优化

**当前**：纯Python (numpy)

**改进**：

```python
# 使用OpenCV的优化实现
def preprocess_fast(image):
    # OpenCV resize比numpy快20%
    img = cv2.resize(image, (640, 640), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 结合归一化与转置
    img = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    img = img.transpose(2, 0, 1)
    img = np.expand_dims(img, axis=0)
    
    return img

# 或使用NVIDIA DALI加速数据处理（GPU预处理）
```

### 3. 实时跟踪精度优化

#### 3.1 提高定位准确度

**问题**：云台快速转向时，坐标抖动

**解决方案**：

```python
# 方案1：Kalman滤波（已在track_V2.py中部分实现）
from filterpy.kalman import KalmanFilter

kf = KalmanFilter(dim_x=2, dim_z=2)
kf.x = np.array([[640.], [480.]])  # 初始坐标
kf.F = np.eye(2)                   # 状态转移矩阵
kf.H = np.eye(2)                   # 观测矩阵

# 每帧更新
kf.predict()
measured_u, measured_v = detect(frame)[:2]
kf.update([measured_u, measured_v])
filtered_u, filtered_v = kf.x

# 预期效果：抖动减少80%，延迟增加~5ms

# 方案2：加权移动平均
alpha = 0.7  # 平滑系数
smoothed_u = alpha * prev_u + (1 - alpha) * curr_u
smoothed_v = alpha * prev_v + (1 - alpha) * curr_v

# 简单有效，无延迟
```

#### 3.2 改进模型训练

**当前数据**：~1000张无人机图像

**优化策略**：

```
数据增强 (Data Augmentation)
├─ 旋转 (±15°)          ← 应对斜向来袭
├─ 缩放 (0.8x~1.2x)     ← 多距离适应
├─ 亮度/对比度调整      ← 不同光照条件
├─ 高斯噪声添加         ← 相机噪声模拟
└─ 镜像翻转             ← 对称性利用

预期改进：
• 检测率提升：+5-10%
• 误检率降低：-3-5%
• 模型鲁棒性：显著增强

实施：Ultralytics内置支持
model.train(augment=True, ...)
```

### 4. 系统稳定性改进

#### 4.1 错误处理

**当前问题**：异常会导致程序崩溃

**改进**：

```python
# 为推理循环添加异常恢复
try:
    detections = detector.detect(frame)
except Exception as e:
    print(f"推理错误: {e}")
    detections = []  # 返回空结果而非崩溃
    continue

# 为串口发送添加重试机制
for retry in range(3):
    try:
        sci_write(serial_port, u, v, control)
        break
    except Exception as e:
        if retry < 2:
            time.sleep(0.1)
            continue
        else:
            print(f"串口发送失败: {e}")
```

#### 4.2 资源管理

**当前问题**：长时间运行可能内存泄漏

**改进**：

```python
# 定期清理内存缓存
import gc

for frame_count in range(total_frames):
    # ... 处理帧 ...
    
    # 每100帧清理一次
    if frame_count % 100 == 0:
        gc.collect()

# 监控内存占用
import psutil
process = psutil.Process()
print(f"内存占用: {process.memory_info().rss / 1024**2:.1f} MB")
```

### 5. 可配置参数调优表

在 `track.py` 中根据场景调整：

```python
# ========== 关键参数 ==========

# 置信度阈值
conf_threshold = 0.5  # 范围 [0.1, 0.9]
# 0.1：灵敏（易误检）  
# 0.5：平衡（推荐）
# 0.9：严格（易漏检）

# NMS IOU阈值
iou_threshold = 0.45  # 范围 [0.3, 0.7]
# 0.3：激进去重（可能删除正确框）
# 0.45：推荐
# 0.7：保守（可能保留重复框）

# 输入分辨率
imgsz = 640  # 640(标准) / 320(快速) / 1280(高精度)

# 帧处理队列大小
frame_queue_maxsize = 4  # 增大→延迟增加，稳定性↑

# 视频写入FPS
writer_fps = 25  # 匹配源视频FPS
```

### 6. 改进优先级建议

根据现有系统的问题，优化优先级如下：

| 优先级 | 改进项 | 预期收益 | 实施难度 | 耗时 |
|--------|--------|---------|---------|------|
| **P0** | 加强异常处理 | 稳定性↑30% | 低 | 2h |
| **P0** | 调整conf阈值 | 精度↑5-10% | 低 | 1h |
| **P1** | 整数量化模型 | 速度↑2-3倍 | 中 | 8h |
| **P1** | Kalman滤波 | 抖动减少80% | 中 | 4h |
| **P2** | GPU并行推理 | 速度↑1.5倍 | 高 | 16h |
| **P2** | TensorRT部署 | 速度↑3-4倍 | 高 | 24h |

---

## 快速开始指南

### 基础运行（5分钟）

```bash
# 1. 安装依赖
pip install opencv-python numpy onnxruntime pyserial matplotlib

# 2. 检查模型
# 确保存在：Out_UAV_training/Out_UAV_detection/weights/best.onnx

# 3. 修改输入源（track.py第932行）
input_source = "videos/test.mp4"  # 改为你的视频路径

# 4. 运行
python track.py
```

### 调试模式（查看中间过程）

```python
# 在 track.py main() 中添加
process_video(
    input_source=input_source,
    model_path=model_path,
    debug=True  # ← 启用调试
)

# 会打印：
# 原始图像形状: (1080, 1920, 3)
# 预处理后图像形状: (1, 3, 640, 640)
# 模型输出形状: (1, 8400, 6)
# ...
```

### 与单片机集成

```python
# 在推理循环中添加（track.py第745行附近）
if detections_with_coords:
    x1, y1, x2, y2, conf, cls_id, center_u, center_v = detections_with_coords[0]
    
    # 发送坐标
    sci_write(serial_port, center_u, center_v, control=0x02)
```

---

## 附录：常见问题解答

### Q1: "找不到模型文件"

**原因**：模型路径不正确  
**解决**：

```python
import os
model_path = "Out_UAV_training/Out_UAV_detection/weights/best.onnx"
if not os.path.exists(model_path):
    print(f"错误：找不到 {model_path}")
    print(f"当前目录：{os.getcwd()}")
    print(f"文件列表：{os.listdir()}")
```

### Q2: "推理速度慢（<30FPS）"

**排查步骤**：

```python
# 检查是否使用GPU
import onnxruntime as ort
providers = ort.get_available_providers()
print(f"可用推理引擎：{providers}")
# 若无CUDAExecutionProvider，说明未配置CUDA

# 检查模型大小
import os
size_mb = os.path.getsize(model_path) / (1024**2)
print(f"模型大小：{size_mb:.1f}MB")
# > 50MB 可能需要量化优化
```

### Q3: "串口发送失败"

**排查步骤**：

```python
import serial
import serial.tools.list_ports

# 列出可用串口
ports = list(serial.tools.list_ports.comports())
for p in ports:
    print(f"端口: {p.device}, 描述: {p.description}")

# 手动测试
ser = serial.Serial('COM5', 115200, timeout=1)
ser.write(b'TEST')
print(ser.read(100))
ser.close()
```

### Q4: "检测框不准确"

**优化方案**：

1. 降低 `conf_threshold`（从0.5→0.3）
2. 增加训练数据量
3. 调整 `iou_threshold`（从0.45→0.3）
4. 检查输入图像质量

---

## 参考资源

### 官方文档
- **Ultralytics YOLO11**: https://github.com/ultralytics/ultralytics
- **ONNX Runtime**: https://onnxruntime.ai/
- **OpenCV**: https://docs.opencv.org/

### 学习资料
- YOLO原理论文：https://arxiv.org/abs/1506.02640
- 目标检测综述：https://arxiv.org/abs/2201.12086
- 云台跟踪系统设计：https://en.wikipedia.org/wiki/Gimbal

### 工具
- **LabelMe标注工具**: https://github.com/wkentaro/labelme
- **Tensorboard可视化**: https://www.tensorflow.org/tensorboard
- **Python调试器**: https://docs.python.org/3/library/pdb.html

---

## 更新日志

| 版本 | 日期 | 更新内容 |
|------|------|---------|
| v1.0 | 2026-06 | 初版发布，完整文档 |

---


