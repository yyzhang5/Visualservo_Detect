# README
相机驱动及相关依赖


## 依赖（相机驱动）
MVS官网下载"工业相机客户端"
使用python打开相机
参考[网址](https://www.cnblogs.com/yfceshi/p/19036002)

## 注意事项
1. 此处几个python文件为相机驱动，请勿删除，且需要与track.py同放在根目录
文件来源目录：D:\Softwares\MVS\MVS\Development\Samples\Python\MvImport
![alt text](ReadmeCamera1.png)


2. 运行BasicDemo.py，能够设置相机参数
文件来源目录yuan：D:\Softwares\MVS\MVS\Development\Samples\Python\AreaScanCamera\BasicDemo.py
曝光、增益、触犯方式等


3. CCD_Track.py连续采集方式，实现摄像头数据采集
该程序根据例程BasicDemo.py更改的
运行track.py时，会自动调用该程序

4. 运行track.py，能够实现相机数据采集与目标检测
详细内容参考README_TRACK.md