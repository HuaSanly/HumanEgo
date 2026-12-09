# 核心产品系列｜Ego 第一视角采集设备

## 产品图片与主要规格

| 项目 | Rokid Glass3 企业版 | PICO 4 Ultra |
| --- | --- | --- |
| 产品图片 | <img src="assets/rokid-glass3.webp" alt="Rokid Glass3 企业版眼镜，图中标示电源键和触控面板" width="260"> | <img src="assets/pico-4-ultra.png" alt="PICO 4 Ultra 头显与双手柄正视图" width="260"> |
| 产品类型 | 光学透视 AR 智能眼镜 | VR/MR 混合现实一体机 |
| 整机重量 | 约 51 g | 约 580 g（±3 g） |
| 处理器 | 高通骁龙 AR1 | 高通骁龙 XR2 Gen 2 |
| 内存与存储 | 2 GB RAM、32 GB 存储 | 12 GB LPDDR5、256 GB UFS 3.1 |
| 显示与光学 | 双目衍射光波导、单绿色 Micro LED，480 × 640、1,500 尼特，显示视场角 30° | 双 2.56 英寸屏与 Pancake 透镜，单眼 2160 × 2160、90 Hz，显示视场角 105° |
| 彩色相机 | 1 颗 1,200 万像素 Sony IMX681，照片分辨率 3024 × 4032，F2.25、109° 广角 | 2 颗 3,200 万像素彩色透视摄像头 |
| 空间感知 | 六轴 IMU（加速度计和陀螺仪） | 1 颗 iToF 深度摄像头、4 颗环境追踪摄像头，支持 6DoF 头部追踪 |
| 无线连接 | Wi‑Fi 6（2.4 GHz / 5 GHz）、蓝牙 5.3 | Wi‑Fi 7、蓝牙 5.3 |
| 电池与充电 | 210 mAh，磁吸充电，支持外接胶囊电池 | 5,700 mAh 额定容量、5,770 mAh 典型容量，最高 45 W 快充 |

产品图与硬件参数来自厂商资料。[Rokid Glass3 企业版产品手册](https://x-docs.rokid.com/docs/terminal-sdk/resources/%E4%BA%A7%E5%93%81%E6%89%8B%E5%86%8C.html) · [PICO 4 Ultra 产品概览](https://www.picoxr.com/cn/products/pico4-ultra) · [PICO 4 Ultra 技术规格](https://www.picoxr.com/cn/products/pico4-ultra/specs) · [PICO 开发者设备规格](https://developer.picoxr.com/zh/document/discover/xr-devices/)

## 产品介绍

**Rokid Glass3 企业版**是一款轻量的光学透视眼镜。佩戴者可以透过镜片直接观察工作台，前置广角相机从佩戴者视角记录手部动作和物体变化，光波导显示则可呈现操作提示。眼镜支持按键、触控和语音交互，佩戴者可腾出双手完成操作示范。

**PICO 4 Ultra**是一款具备彩色透视的 VR/MR 头显。双彩色相机让佩戴者在头显里看到真实操作场景，环境追踪相机和深度传感器提供空间感知能力。设备支持六自由度追踪，可记录头部的位置和朝向，适合需要空间位姿的第一视角采集。

## 在 Ego 中的使用

**Rokid Glass3 用于实时采集第一视角视频和惯性数据。** 示范者打开眼镜端 EgoGlass 应用并完成桌面操作，眼镜通过局域网将视频、帧时间戳和原始 IMU 数据发给 Windows 采集客户端。默认采集配置为 640 × 480、30 FPS。客户端可实时预览画面和传感器曲线，每段录制保存视频、相机时间戳、加速度计与陀螺仪数据，以及对应的标定文件。GlassEgo 离线处理时对齐视频和 IMU，用视觉惯性里程计估计相机轨迹，并结合手部与物体跟踪生成训练样本。[EgoGlass 眼镜端采集](https://github.com/HuaSanly/EgoGlass_glasses/blob/aee3a91ec840146a382c6014bdbcdb697070c95a/README.md) · [EgoGlass 采集客户端](https://github.com/HuaSanly/EgoGlass_client/blob/4c3664b5dd521abc6d8755084fc91ec7a1870688/README.md) · [GlassEgo 相机位姿处理](https://github.com/HuaSanly/GlassEgo/blob/future/main/preprocess/vio/README.md)

**PICO 4 Ultra 用于录制带头部位姿的第一视角空间数据。** 示范者佩戴头显完成桌面抓放等操作，再将 SpatialMLCapture 生成的 SpatialMP4 导入。Ego 从文件提取带标定的左目画面、原始时间戳和头部位姿，将头部位姿换算为左目相机轨迹，并通过 HaMeR 从画面重建手部动作。以 HumanEgo 的抓方块任务为例，现有处理链路用左目图像和相机轨迹生成训练输入。右目画面与有记录的深度数据保留在原始文件中，供后续使用。[GlassEgo 空间录像导入](https://github.com/HuaSanly/GlassEgo/blob/future/main/datacollection/pico/README.md) · [HumanEgo PICO 数据预处理](../README.md#pico-spatial-数据预处理)
