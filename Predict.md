# Kalman 滤波轨迹预测 — 原理、推导与使用说明

> **适用场景**：YOLO 视觉检测帧率低（~10-30 Hz）且不稳定，控制系统需要高频（~100-200 Hz）的目标坐标输入以实现视觉伺服。

---

## 目录

1. [问题背景与动机](#1-问题背景与动机)
2. [Kalman 滤波器基本原理](#2-kalman-滤波器基本原理)
3. [状态空间模型定义](#3-状态空间模型定义)
4. [Kalman 滤波两大步骤的完整推导](#4-kalman-滤波两大步骤的完整推导)
5. [常速度 (CV) 模型的离散化推导](#5-常速度-cv-模型的离散化推导)
6. [过程噪声协方差 Q 的离散化](#6-过程噪声协方差-q-的离散化)
7. [预测置信度机制](#7-预测置信度机制)
8. [异步 predict / update 设计（实际实现）](#8-异步-predict--update-设计实际实现)
9. [track.py 工程集成说明](#9-trackpy-工程集成说明)
10. [参数调优指南](#10-参数调优指南)
11. [串口通信协议](#11-串口通信协议)
12. [参考资料](#12-参考资料)

---

## 1. 问题背景与动机

### 1.1 问题描述

在基于 YOLO 的目标检测与视觉伺服控制系统中，存在以下矛盾：

| 环节           | 典型频率       | 说明                                       |
| -------------- | -------------- | ------------------------------------------ |
| YOLO ONNX 推理 | 10 ~ 30 Hz     | 取决于模型大小、硬件性能，且帧间隔不固定     |
| 控制环路       | 100 ~ 500+ Hz  | 伺服控制要求高频、等间隔的输入               |

**直接后果**：控制器在每个控制周期内不总能获得最新的目标坐标，可能导致：
- 系统延迟增大（等价于控制回路中引入了大时延）
- 目标高速运动时定位误差显著增长
- 控制量不平滑，引起抖振

### 1.2 解决方案

利用 **Kalman 滤波器** 对目标运动状态进行实时估计，在 YOLO 检测帧之间对目标位置进行 **连续性预测**，将低频、不定间隔的检测测量转化为高频、平滑的状态估计，供控制器使用。

核心思想：

```
YOLO 检测 (30-50Hz) ──测量更新──> Kalman 滤波器 ──高频预测(100+Hz)──> 控制系统
                                      │
                                      └── 速度估计 + 置信度
```

---

## 2. Kalman 滤波器基本原理

### 2.1 什么是 Kalman 滤波器

Kalman 滤波器（Kalman Filter, KF）是一种 **递推的、最小均方误差** 意义下的最优状态估计算法，适用于线性动态系统。它通过以下两个核心步骤交替工作：

1. **预测 (Prediction)**：基于系统动态模型，从上一时刻的状态外推当前时刻的状态
2. **更新 (Update/Correction)**：利用当前时刻的测量值，修正预测状态

> Kalman 滤波器由 Rudolf E. Kálmán 于 1960 年提出，最初用于阿波罗计划的导航系统。

### 2.2 核心假设

- 系统是 **线性** 的（或可线性化）
- 过程噪声和测量噪声均为 **零均值高斯白噪声**
- 噪声之间相互独立

### 2.3 贝叶斯视角

Kalman 滤波器实际上是对状态 $X$ 的 **后验概率** $p(X_k \mid Z_{1:k})$ 的递推计算：

- **预测步** 计算先验 $p(X_k \mid Z_{1:k-1})$
- **更新步** 利用贝叶斯公式 $p(X_k \mid Z_{1:k}) \propto p(Z_k \mid X_k) \cdot p(X_k \mid Z_{1:k-1})$

由于所有分布都是高斯分布，其均值和协方差的递推关系恰好就是 Kalman 滤波公式。

---

## 3. 状态空间模型定义

### 3.1 状态向量

对于无人机目标跟踪，定义状态向量 $X \in \mathbb{R}^{4}$：

$$
X_k =
\begin{bmatrix}
u_k \\
v_k \\
\dot{u}_k \\
\dot{v}_k
\end{bmatrix}
$$

| 分量            | 含义               | 单位     |
| --------------- | ------------------ | -------- |
| $u_k, v_k$    | 目标中心像素坐标     | px       |
| $\dot{u}_k, \dot{v}_k$ | 目标像素速度 | px/s     |

### 3.2 测量向量

YOLO 检测输出的测量向量 $Z \in \mathbb{R}^{2}$：

$$
Z_k =
\begin{bmatrix}
u_k^{\text{yolo}} \\
v_k^{\text{yolo}}
\end{bmatrix}
$$

### 3.3 测量矩阵 H

$$
Z_k = H X_k + v_k, \quad
H =
\begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0
\end{bmatrix}
$$

$v_k \sim \mathcal{N}(0, R)$，$R \in \mathbb{R}^{2 \times 2}$ 为测量噪声协方差矩阵。

---

## 4. Kalman 滤波两大步骤的完整推导

### 4.1 符号约定

| 符号 | 含义 |
|:---|:---|
| $\hat{X}_{k\|k-1}$ | 先验状态估计（基于 k-1 时刻预测 k 时刻） |
| $\hat{X}_{k\|k}$ | 后验状态估计（k 时刻测量更新后） |
| $P_{k\|k-1}$ | 先验误差协方差 |
| $P_{k\|k}$ | 后验误差协方差 |
| $K_k$ | Kalman 增益矩阵 |
| $F_k$ | 状态转移矩阵 |
| $Q_k$ | 过程噪声协方差矩阵 |
| $R$ | 测量噪声协方差矩阵 |
| $H$ | 测量矩阵 |

### 4.2 预测步骤 (Time Update)

#### 状态预测

系统从 $k-1$ 到 $k$ 的状态转移：

$$
\hat{X}_{k|k-1} = F_k \hat{X}_{k-1|k-1}
$$

物理含义：根据上一时刻的最优状态估计，通过运动模型预测当前状态。

#### 协方差预测

$$
P_{k|k-1} = F_k P_{k-1|k-1} F_k^T + Q_k
$$

物理含义：状态不确定性通过系统动力学传播，并叠加过程噪声。$F_k P F_k^T$ 是原有的不确定度通过动力学的传播，$Q_k$ 是模型本身的不确定度。

**推导（误差传播）**：

定义先验估计误差 $\tilde{X}_{k|k-1} = X_k - \hat{X}_{k|k-1}$，代入真实系统方程 $X_k = F_k X_{k-1} + w_k$：

$$
\begin{aligned}
\tilde{X}_{k|k-1} &= F_k X_{k-1} + w_k - F_k \hat{X}_{k-1|k-1} \\
&= F_k \tilde{X}_{k-1|k-1} + w_k
\end{aligned}
$$

协方差：

$$
\begin{aligned}
P_{k|k-1} &= \mathbb{E}[\tilde{X}_{k|k-1} \tilde{X}_{k|k-1}^T] \\
&= \mathbb{E}[(F_k \tilde{X}_{k-1|k-1} + w_k)(F_k \tilde{X}_{k-1|k-1} + w_k)^T] \\
&= F_k \mathbb{E}[\tilde{X}_{k-1|k-1} \tilde{X}_{k-1|k-1}^T] F_k^T + \mathbb{E}[w_k w_k^T] \\
&= F_k P_{k-1|k-1} F_k^T + Q_k
\end{aligned}
$$

（利用了 $\tilde{X}_{k-1|k-1}$ 与 $w_k$ 不相关的假设）

### 4.3 更新步骤 (Measurement Update)

#### 测量残差 (Innovation)

$$
y_k = Z_k - H \hat{X}_{k|k-1}
$$

$y_k$ 表示实际测量值与预测测量值之间的偏差。

#### 创新协方差 (Innovation Covariance)

$$
S_k = H P_{k|k-1} H^T + R
$$

$S_k$ 表示预测测量值的不确定度。

#### Kalman 增益推导

Kalman 增益 $K_k$ 是使得后验估计误差协方差 $P_{k|k}$ 的 **trace（总均方误差）最小化** 的最优权重。

后验估计定义：

$$
\hat{X}_{k|k} = \hat{X}_{k|k-1} + K_k y_k
$$

后验误差协方差：

$$
\begin{aligned}
P_{k|k} &= (I - K_k H) P_{k|k-1} (I - K_k H)^T + K_k R K_k^T
\end{aligned}
$$

对 $K_k$ 求导并令导数为零（矩阵求导）：

$$
\frac{\partial \text{tr}(P_{k|k})}{\partial K_k} = -2 (H P_{k|k-1})^T + 2 K_k S_k = 0
$$

解得：

$$
\boxed{K_k = P_{k|k-1} H^T S_k^{-1}}
$$

**物理直觉**：
- 当 $R \gg H P H^T$（测量噪声远大于预测不确定度）时，$K_k \to 0$，滤波器倾向于信任预测值
- 当 $R \ll H P H^T$ 时，$K_k \to H^{-1}$，滤波器倾向于信任测量值

#### 状态更新

$$
\hat{X}_{k|k} = \hat{X}_{k|k-1} + K_k (Z_k - H \hat{X}_{k|k-1})
$$

#### 协方差更新（Joseph 形式）

$$
\boxed{P_{k|k} = (I - K_k H) P_{k|k-1} (I - K_k H)^T + K_k R K_k^T}
$$

Joseph 形式在数值上比简化形式 $P = (I-KH)P$ 更稳定，能保证 $P$ 始终保持对称正定。

---

## 5. 常速度 (CV) 模型的离散化推导

### 5.1 连续时间运动模型

常速度模型假设目标加速度是白噪声：

$$
\begin{cases}
\dot{u}(t) = \dot{u}(t_0) + \int_{t_0}^{t} w_u(\tau) d\tau \\
u(t) = u(t_0) + \dot{u}(t_0) \cdot (t - t_0) + \int_{t_0}^{t}\int_{t_0}^{\tau} w_u(s) ds d\tau
\end{cases}
$$

### 5.2 离散化状态转移矩阵

取采样间隔 $dt = t_k - t_{k-1}$：

$$
\begin{bmatrix}
u_k \\
v_k \\
\dot{u}_k \\
\dot{v}_k
\end{bmatrix}
=
\underbrace{
\begin{bmatrix}
1 & 0 & dt & 0 \\
0 & 1 & 0 & dt \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}
}_{F(dt)}
\begin{bmatrix}
u_{k-1} \\
v_{k-1} \\
\dot{u}_{k-1} \\
\dot{v}_{k-1}
\end{bmatrix}
+ w_k
$$

其中 $w_k \sim \mathcal{N}(0, Q_k)$。

**推导验证**：$u_k$ 位置 = 上一位置 + 速度 × 时间，$u_k = u_{k-1} + \dot{u}_{k-1} \cdot dt$，$\dot{u}_k = \dot{u}_{k-1}$（常速假设）。

### 5.3 变时间步长的处理

本实现支持变 $dt$：每次 predict/update 时根据实际时间间隔动态构造 $F(dt)$ 和 $Q(dt)$。这适应 YOLO 检测帧间隔不固定的实际情况。

步长限制：$dt_{\max} = 1.0\text{s}$，防止长时间丢帧后过度外推。

---

## 6. 过程噪声协方差 Q 的离散化

### 6.1 连续白噪声模型

假设加速度是功率谱密度为 $q_c$ 的连续白噪声：

$$
\mathbb{E}[w(t) w(\tau)^T] = q_c \cdot I_{2\times2} \cdot \delta(t - \tau)
$$

### 6.2 离散化推导

对于 CV 模型，噪声增益矩阵 $G$ 为：

$$
G =
\begin{bmatrix}
\frac{dt^2}{2} & 0 \\
0 & \frac{dt^2}{2} \\
dt & 0 \\
0 & dt
\end{bmatrix}
$$

离散过程噪声协方差：

$$
\begin{aligned}
Q_k &= \mathbb{E}\left[ (G w_k)(G w_k)^T \right] = G \cdot q_c I_2 \cdot G^T \\
&= q_c
\begin{bmatrix}
\frac{dt^4}{4} & 0 & \frac{dt^3}{2} & 0 \\
0 & \frac{dt^4}{4} & 0 & \frac{dt^3}{2} \\
\frac{dt^3}{2} & 0 & dt^2 & 0 \\
0 & \frac{dt^3}{2} & 0 & dt^2
\end{bmatrix}
\end{aligned}
$$

但更常用的形式（将 $q_c$ 吸收进系数）为：

$$
\boxed{
Q_k = q^2
\begin{bmatrix}
\frac{dt^3}{3} & 0 & \frac{dt^2}{2} & 0 \\
0 & \frac{dt^3}{3} & 0 & \frac{dt^2}{2} \\
\frac{dt^2}{2} & 0 & dt & 0 \\
0 & \frac{dt^2}{2} & 0 & dt
\end{bmatrix}
}
$$

其中 $q$ 是过程噪声缩放系数（加速度标准差，单位 px/s²）。

**物理解释**：
- $dt^3/3$ 项：位置方差，随 $dt$ 三次方增长 → 时间越长，位置预测越不可靠
- $dt^2/2$ 项：位置-速度交叉相关
- $dt$ 项：速度方差，随 $dt$ 线性增长

---

## 7. 预测置信度机制

### 7.1 为什么需要置信度

当 YOLO 连续丢帧或目标运动模型偏离 CV 假设时，Kalman 的纯预测会逐渐发散。控制器需要知道当前预测是否"可信"，以决定是否采用。

### 7.2 置信度计算

置信度 $c \in [0, 1]$ 由三个因子加权合成：

$$
c = 0.5 \cdot c_{\text{pred}} + 0.3 \cdot c_{\text{cov}} + 0.2 \cdot c_{\text{innov}}
$$

#### 因子 1：连续预测惩罚 $c_{\text{pred}}$

$$
c_{\text{pred}} = 1 - \frac{N_{\text{consecutive\_predict}}}{N_{\max}}
$$

$N_{\max} = 20$。连续 20 帧以上未更新时，$c_{\text{pred}} = 0$。

#### 因子 2：协方差不确定度 $c_{\text{cov}}$

$$
c_{\text{cov}} = 1 - \frac{\text{tr}(P_{[0:2,0:2]})}{(200\text{px})^2}
$$

位置方差的 trace 超过 $(200\text{px})^2$ 时认为不可信。

#### 因子 3：创新残差马氏距离 $c_{\text{innov}}$

$$
d_M = \sqrt{y_k^T S_k^{-1} y_k}
$$

$d_M$ 服从自由度为 2 的 $\chi^2$ 分布。当 $d_M^2 > 5.99$（95% 置信阈值）时，认为检测异常，降低置信度。

### 7.3 `is_reliable()` 接口

```python
kf.is_reliable(threshold=0.5)  # 返回 bool
```

默认阈值 $0.5$，控制器可根据此判断是否采纳 Kalman 预测值。

---

## 8. 异步 predict / update 设计（实际实现）

### 8.1 设计动机

本项目的核心挑战：YOLO 推理帧率约 10-30 Hz（不固定），但控制带宽高达 100-200 Hz。解决方案是将 **Kalman 的 predict() 与 update() 完全解耦到不同线程**，实现固定 100 Hz 的高频坐标输出。

### 8.2 track.py 三线程架构

```
┌──────────────────────────────────────────────────────────────┐
│  Thread 1: read_frame_loop (采集线程)                         │
│  - SDK / OpenCV 读取原始帧 → frame_queue (maxsize=4)          │
│  - 采集帧率由硬件决定 (~30-120 fps)                            │
└─────────────────────┬────────────────────────────────────────┘
                      ↓
┌──────────────────────────────────────────────────────────────┐
│  Thread 2: infer_loop (YOLO 推理线程, ~10-30 Hz)              │
│  - 从 frame_queue 取帧                                       │
│  - YOLO ONNX 推理 → detections                                │
│  - 有检测: kalman_lock 内调用 kf.update(u, v, ts)             │
│  - 读取 kf 当前状态 → kalman_display → result_queue           │
│  - ⚠ 不调用 kf.predict()（由串口线程独占）                    │
└─────────────────────┬────────────────────────────────────────┘
                      ↓
┌──────────────────────────────────────────────────────────────┐
│  Thread 3: serial_send_loop (串口发送线程, 固定 100 Hz)       │
│  - 每 10ms: kalman_lock 内调用 kf.predict(time.time())       │
│  - 检查 kf.is_reliable()                                     │
│  - 可靠 → sci_write(serial_port, u, v, control=1)            │
│  - 不可靠 → 跳过（不发送错误坐标给控制器）                     │
│  - sleep(max(0, 0.01 - elapsed)) 精确控制 100Hz              │
└──────────────────────────────────────────────────────────────┘
```

### 8.3 线程安全设计

- `kalman_lock = threading.Lock()` 保护 `KalmanPredictor` 实例
- infer_loop 仅在 `with kalman_lock:` 内调用 `update()` / 读取状态
- serial_send_loop 仅在 `with kalman_lock:` 内调用 `predict()` / 读取状态
- `kalman_display` dict 由 infer_loop 写入，display loop 读取（通过 result_queue）

### 8.4 时间线示意

```
时间 →    t0      t0+0.01 t0+0.02 ...  t0+0.1   t0+0.11 ...
YOLO:     [检测]                       [检测]
infer:    update()                     update()
serial:   predict predict predict ...  predict  predict ...
          send    send    send         send     send
          ↑ 滤波坐标 ↑ 外推坐标 ↑      ↑ 修正后 ↑ 外推 ↑
```

### 8.5 关键设计决策

| 决策点                          | 方案                                                           |
| ------------------------------- | -------------------------------------------------------------- |
| predict() 由哪个线程调用        | **仅串口线程**（100Hz），infer_loop 不调用 predict()             |
| update() 由哪个线程调用         | **仅 infer_loop**（YOLO 有检测时）                               |
| 无检测时 Kalman 如何同步        | 串口线程持续 predict()，KF 状态自动推进                          |
| 连续丢帧如何处理                | `is_reliable()=False` → 串口线程停止发送，避免误导控制器        |
| 目标重新出现                    | `kf.update()` 自动纠正（创新残差修正）                          |
| 并发保护                        | `kalman_lock` 保护所有 KF 状态读写                              |

---

## 9. track.py 工程集成说明

### 9.1 文件结构

```
track.py                      ← 主程序（三线程 + 显示 + 绘图）
├── kalman_Predict.py         ← KalmanPredictor 类（CV 模型）
├── SCI_Write.py              ← sci_write() 串口发送
├── Initial_SCi.py            ← initialize_serial_port() 串口初始化
├── CCD_Track.py              ← CameraCapture SDK 相机采集
└── 输出到 Results/ 目录:
    ├── detection_trajectory.png       ← YOLO 检测真实轨迹（丢帧处断线）
    ├── coordinates_data.csv           ← 检测坐标数据
    ├── kalman_prediction_trajectory.png ← Kalman 预测轨迹（3 子图：u/v/confidence）
    └── kalman_coordinates_data.csv    ← Kalman 预测 + 置信度数据
```

### 9.2 导入与初始化

```python
from kalman_Predict import KalmanPredictor
from SCI_Write import sci_write
from Initial_SCi import initialize_serial_port

# 初始化 Kalman 预测器
kalman_predictor = KalmanPredictor(
    process_noise=0.5,   # 加速度方差，目标机动性大则增大
    meas_noise=5.0       # YOLO 定位误差标准差 (px)
)
kalman_lock = threading.Lock()  # 线程安全锁

# 初始化串口
serial_port = initialize_serial_port(port='COM5', baudrate=115200)
serial_stop_event = threading.Event()
```

### 9.3 推理线程核心代码

```python
def infer_loop():
    while not stop_event.is_set():
        frame = frame_queue.get(timeout=0.5)
        frame_count += 1

        detections = detector.detect(frame)  # YOLO ONNX 推理

        with kalman_lock:
            if detections_with_coords:
                # 有检测 → Kalman 测量更新
                center_u = detections_with_coords[0][6]
                center_v = detections_with_coords[0][7]
                kalman_predictor.update(center_u, center_v, time.time())

            # 读取当前 Kalman 状态（供轨迹记录与显示）
            kf_u = float(kalman_predictor.X[0, 0])
            kf_v = float(kalman_predictor.X[1, 0])
            kf_conf = kalman_predictor.get_confidence()
            ...

        # 记录轨迹 + 放入显示队列
        result_queue.put((result_frame, detections, proc_time, kalman_info))
```

### 9.4 串口发送线程核心代码

```python
def serial_send_loop():
    """固定 100 Hz 发送 Kalman 最优融合坐标"""
    target_interval = 0.01  # 100 Hz
    while not serial_stop_event.is_set():
        loop_start = time.time()

        with kalman_lock:
            kf_u, kf_v = kalman_predictor.predict(time.time())
            reliable = kalman_predictor.is_reliable()

        if serial_port and reliable:
            sci_write(serial_port, int(kf_u), int(kf_v), 1)  # 发送坐标

        # 精确控制 100 Hz
        sleep_time = max(0, target_interval - (time.time() - loop_start))
        time.sleep(sleep_time)
```

### 9.5 始终发送"最优融合坐标"

| YOLO 状态 | Kalman 动作 | 发送内容 |
|-----------|------------|----------|
| 检测到目标 | `update(检测坐标)` → 滤波后状态 | Kalman 滤波后坐标（融合了模型预测与测量） |
| 检测帧之间 | `predict()` → 外推状态 | Kalman 预测坐标（CV 模型外推） |
| 长期丢帧 | `predict()` 持续预测 | **不发送**（`is_reliable()=False` 拒绝） |

### 9.6 可视化（显示窗口）

| 元素 | 颜色/样式 | 含义 |
|------|----------|------|
| 绿色框 + 红色圆心 | — | YOLO 检测框与中心点 |
| **青色**实心圆 | (255, 255, 0) | Kalman 预测可信 (`is_reliable()=True`) |
| **灰色**实心圆 | (180, 180, 180) | Kalman 预测不可信 |
| 橙色箭头 | (0, 165, 255) | 速度矢量方向与大小 |

### 9.7 运行结束输出

程序结束时自动输出到 `D:\Bit study\Visual\UVA_Yolo\Results\`：

| 文件 | 内容 |
|------|------|
| `detection_trajectory.png` | YOLO 真实定位轨迹 — **目标出视场时曲线断线（NaN）** |
| `coordinates_data.csv` | YOLO 检测坐标 (Frame, u, v) |
| `kalman_prediction_trajectory.png` | Kalman 预测轨迹（u/v/confidence 三子图，每帧连续） |
| `kalman_coordinates_data.csv` | Kalman 坐标 + 置信度 (Frame, u, v, confidence) |

> 检测轨迹留空原理：非检测帧填 `np.nan`，matplotlib 遇到 NaN 自动断开线段，确保目标出视场期间曲线上无值。

### 9.8 串口数据包格式

```
AA 55 [control=01] [u_low] [u_high] 00 00 [v_low] [v_high] 00 00 0D
```

- `u, v`：Kalman 滤波后的最优融合像素坐标（int16，小端序）
- `control`：固定 0x01（发送 Kalman 坐标）
- 发送条件：`serial_port` 已打开 **且** `kf.is_reliable() == True`

---

## 10. 参数调优指南

### 10.1 核心参数

| 参数              | 符号 | 默认值 | 影响                                         |
| ----------------- | ---- | ------ | -------------------------------------------- |
| `process_noise`   | $q$  | 0.5    | 增大 → 滤波器更信任测量，响应更快但更"抖"     |
| `meas_noise`      | $\sigma_m$ | 5.0 | 增大 → 滤波器更信任模型预测，输出更平滑但收敛慢 |
| `max_predict_without_update` | $N_{\max}$ | 20 | 允许的最大连续预测帧数 |

### 10.2 调优策略

| 场景                         | 建议                                                         |
| ---------------------------- | ------------------------------------------------------------ |
| 目标缓慢运动（悬停 UAV）      | `process_noise` 减小 (0.1~0.3)，`meas_noise` 适中 (3~5)       |
| 目标快速机动                 | `process_noise` 增大 (1.0~3.0)，`meas_noise` 减小 (2~3)       |
| YOLO 误检/漏检较多           | `meas_noise` 增大 (8~15)，滤波更平滑但收敛更慢                |
| 需要更保守的可信度判断       | 提高 `is_reliable()` 的 threshold (0.6~0.7)                  |
| 长时间丢帧场景               | 减小 `max_predict_without_update` (10~15)，更早拒绝不可靠预测  |

### 10.3 在线观测指标

运行时可观察：

- `kalman_predictor.get_info_dict()` 输出的各项指标
- 显示窗口上 Kalman 标记颜色变化（青 → 灰说明置信度下降）
- 速度矢量方向是否与目标实际运动一致

---

## 11. 串口通信协议

### 11.1 物理参数

| 参数 | 值 |
|------|-----|
| 端口 | COM5（可配置） |
| 波特率 | 115200 |
| 数据位 | 8 |
| 校验位 | 偶校验 (Even) |
| 停止位 | 1 |
| 发送频率 | **固定 100 Hz**（由 serial_send_loop 线程控制） |

### 11.2 数据包格式

```
Byte:  [0]   [1]   [2]      [3]     [4]    [5]  [6]   [7]     [8]    [9] [10]  [11]
Data:   AA    55  control  u_low  u_high   00   00   v_low  v_high   00   00    0D
       └─包头──┘  └控制字┘ └─── data1 (u, int16 LE) ──┘ └── data2 (v, int16 LE) ──┘ └包尾┘
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `0xAA 0x55` | 包头 | 帧起始标识 |
| `control` | uint8 | 控制字，当前固定 `0x01`（Kalman 最优融合坐标） |
| `u_low, u_high` | int16 LE | Kalman 滤波后的目标 u 像素坐标 |
| `v_low, v_high` | int16 LE | Kalman 滤波后的目标 v 像素坐标 |
| `00 00` | 填充 | 保留 |
| `0x0D` | 包尾 | 帧结束标识 |

### 11.3 发送条件

仅当以下条件**同时满足**时才发送：

1. `serial_port` 已成功初始化（`initialize_serial_port` 返回有效对象）
2. `kalman_predictor.is_reliable()` 返回 `True`（置信度 ≥ 0.5）

当条件不满足时串口线程**跳过本周期**，下个 10ms 周期重新判断。

### 11.4 依赖文件

```python
from SCI_Write import sci_write                  # 串口发送函数
from Initial_SCi import initialize_serial_port   # 串口初始化
```

---

## 12. 参考资料

### 经典教材

1. **Kalman, R. E.** (1960). *A New Approach to Linear Filtering and Prediction Problems*. Journal of Basic Engineering, 82(1), 35–45.
   > 原始论文，Kalman 滤波器的奠基之作。

2. **Bar-Shalom, Y., Li, X. R., & Kirubarajan, T.** (2001). *Estimation with Applications to Tracking and Navigation*. Wiley.
   > 目标跟踪领域的权威教材，涵盖 CV/CA/CT 模型、交互多模型 (IMM) 等。

3. **Simon, D.** (2006). *Optimal State Estimation: Kalman, H∞, and Nonlinear Approaches*. Wiley.
   > 系统介绍 Kalman 滤波及其变体（EKF, UKF 等）。

### 在线资源

4. **MathWorks - vision.KalmanFilter 文档**
   [https://www.mathworks.com/help/vision/ref/vision.kalmanfilter.html](https://www.mathworks.com/help/vision/ref/vision.kalmanfilter.html)
   > MATLAB 中 Kalman 滤波的 `predict()` 和 `correct()` 接口说明。

5. **The Kalman Filter: An Introduction** (Greg Welch & Gary Bishop)
   [https://www.cs.unc.edu/~welch/media/pdf/kalman_intro.pdf](https://www.cs.unc.edu/~welch/media/pdf/kalman_intro.pdf)
   > 经典入门教程，详细推导 Kalman 滤波公式。

6. **Understanding the Basis of the Kalman Filter** (Alex Becker)
   [https://www.kalmanfilter.net/](https://www.kalmanfilter.net/)
   > 图解式 Kalman 滤波教程，适合初学者建立直观理解。

7. **rlabbe/Kalman-and-Bayesian-Filters-in-Python**
   [https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)
   > 用 Python 实现交互式 Kalman 滤波教程（Jupyter Notebook），涵盖从一维到多维、EKF、UKF 等。

### 相关跟踪算法

8. **DeepSORT** (Wojke et al., 2017)
   [https://arxiv.org/abs/1703.07402](https://arxiv.org/abs/1703.07402)
   > 使用 Kalman 滤波器进行目标状态估计 + 匈牙利算法进行数据关联的经典多目标跟踪框架。

9. **SORT** (Bewley et al., 2016)
   [https://arxiv.org/abs/1602.00763](https://arxiv.org/abs/1602.00763)
   > DeepSORT 的前身，同样基于 Kalman 滤波的轻量级跟踪器。

### 中文参考资料

10. **卡尔曼滤波原理及应用** (黄小平, 王岩)
    > 中文教材，从离散 Kalman 到 EKF/UKF 的完整讲解，含 MATLAB 仿真代码。

11. **CSDN - 卡尔曼滤波预测目标轨迹实现**
    > 搜索关键词 "kalman python 目标跟踪"，包含多种 Python 实现参考。

---

## 附录 A：Kalman 滤波公式汇总

### 系统模型

$$
\begin{aligned}
X_k &= F_k X_{k-1} + w_k, \quad w_k \sim \mathcal{N}(0, Q_k) \\
Z_k &= H X_k + v_k, \quad v_k \sim \mathcal{N}(0, R)
\end{aligned}
$$

### 预测步骤

$$
\begin{aligned}
\hat{X}_{k|k-1} &= F_k \hat{X}_{k-1|k-1} \\
P_{k|k-1} &= F_k P_{k-1|k-1} F_k^T + Q_k
\end{aligned}
$$

### 更新步骤

$$
\begin{aligned}
y_k &= Z_k - H \hat{X}_{k|k-1} \\
S_k &= H P_{k|k-1} H^T + R \\
K_k &= P_{k|k-1} H^T S_k^{-1} \\
\hat{X}_{k|k} &= \hat{X}_{k|k-1} + K_k y_k \\
P_{k|k} &= (I - K_k H) P_{k|k-1} (I - K_k H)^T + K_k R K_k^T
\end{aligned}
$$

### 常速度模型专用矩阵

$$
F(dt) =
\begin{bmatrix}
1 & 0 & dt & 0 \\
0 & 1 & 0 & dt \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{bmatrix}, \quad
H =
\begin{bmatrix}
1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0
\end{bmatrix}
$$

$$
Q(dt) = q^2
\begin{bmatrix}
\frac{dt^3}{3} & 0 & \frac{dt^2}{2} & 0 \\
0 & \frac{dt^3}{3} & 0 & \frac{dt^2}{2} \\
\frac{dt^2}{2} & 0 & dt & 0 \\
0 & \frac{dt^2}{2} & 0 & dt
\end{bmatrix}
$$

---

## 附录 B：扩展到匀加速模型 (CA)

当需要跟踪高机动目标时，可将状态扩展为 6 维：

$$
X = [u, v, \dot{u}, \dot{v}, \ddot{u}, \ddot{v}]^T
$$

状态转移矩阵：

$$
F_{CA}(dt) =
\begin{bmatrix}
1 & 0 & dt & 0 & \frac{dt^2}{2} & 0 \\
0 & 1 & 0 & dt & 0 & \frac{dt^2}{2} \\
0 & 0 & 1 & 0 & dt & 0 \\
0 & 0 & 0 & 1 & 0 & dt \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{bmatrix}
$$

此时 `get_acceleration()` 接口即可返回实际值。

---

> **文档版本**：v1.0  
> **最后更新**：2025-06-09
> **作者**：YYZ
