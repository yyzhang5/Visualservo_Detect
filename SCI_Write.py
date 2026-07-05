# SCI串口发送程序
# YYZ 2025-12-10

import struct
import serial
from Initial_SCi import initialize_serial_port   # 512行处调用
from Initial_SCi import close_serial_port

def sci_write(serial_port, data1, data2, control):
    """
    通过串口发送数据包
    
    参数:
    serial_port: 已初始化的串口对象
    data1: 第一个数据值(int16) - 十进制数值
    data2: 第二个数据值(int16) - 十进制数值
    control: 控制字(uint8)
    
    数据包格式:
    AA 55 [control] [data1_low] [data1_high] 00 00 [data2_low] [data2_high] 00 00 0D
    """
    
    # 将控制字转换为8位无符号整数
    state_index = int(control) & 0xFF
    
    # 将数据转换为int16并获取其字节表示(小端序)
    # 现在直接使用十进制数值
    d1_bytes = struct.pack('<h', int(data1))  # '<h' 表示小端序signed short
    d2_bytes = struct.pack('<h', int(data2))  # '<h' 表示小端序signed short
    
    # 构建填充字节
    padding = b'\x00\x00'
    
    # 构建发送数据包
    send_data = bytearray([
        0xAA,           # 包头 [0]
        0x55,           # 包头 [1]
        state_index,    # 控制字 [2]
        d1_bytes[0],    # data1低字节 [3]
        d1_bytes[1],    # data1高字节 [4]
        padding[0],     # 填充0 [5]
        padding[1],     # 填充1 [6]
        d2_bytes[0],    # data2低字节 [7]
        d2_bytes[1],    # data2高字节 [8]
        padding[0],     # 填充0 [9]
        padding[1],     # 填充1 [10]
        0x0D            # 包尾 [11]
    ])
    
    # 通过串口发送数据
    try:
        serial_port.write(send_data)
        print(f"成功发送数据包: {[hex(b) for b in send_data]}")
        return True
    except Exception as e:
        print(f"发送数据失败: {e}")
        return False
    


# 使用示例
if __name__ == "__main__":
    # 示例用法（需要先初始化串口）
    serial_port = initialize_serial_port(port='COM5', baudrate=115200)
    # 修改为发送十进制数值
    sci_write(serial_port, -666, 66, 2)  # 发送十进制数据
    # ! 关闭串口连接
    # close_serial_port(serial_port)
pass


# if __name__ == "__main__":
#     # 增加关闭串口命令
    
# pass   