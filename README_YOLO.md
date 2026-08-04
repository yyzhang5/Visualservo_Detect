# YOLO 深度学习目标检测
核心思想：
神经网络自己学习特征，不需要人工设计特征。

<!-- 模型版本：
![alt text](image-1.png)
所使用yolo11n:
优：模型小、实时性强、适合嵌入式及无人机实时跟踪；
缺：精度低于大模型 -->


#### 系统流程
摄像头/视频
    ↓
读取图像帧
    ↓
YOLO预处理
    ↓
ONNX推理
    ↓
输出目标框
    ↓
NMS去重
    ↓
得到无人机坐标
    ↓
绘制框和中心点
    ↓
发送串口坐标
    ↓
下位机控制云台/PID
    ↓
实现目标跟踪

Q
![alt text](image-2.png)

程序流程架构
![alt text](image-3.png)



#### YOLO系列目标检测
（基于卷积神经网络CNN）
https://blog.csdn.net/HUANGXIN9898/article/details/150222920
YOLO（You Only Look Once）是一种流行的目标检测算法，具有高效、实时的特点。
YOLO模型通过一次前向传播即可同时预测出目标的类别和位置，这种高效的设计使得YOLO在目标检测领域中占据了重要地位


boundingbox
置信度



