# PICO 双目 RGB 预处理 / PICO stereo RGB preprocessing

管线从 PICO SpatialMP4 提取去畸变的左右目图像，使用 RGB 匹配恢复米制深度，并通过射线 Z 换算将深度写回左目像素网格。手部阶段用双目观测标定 HaMeR 骨架尺度，再逐帧拟合。物体阶段在 `object_centric` 窗口内融合有掩码约束的双目 3D 观测，继续使用现有的分割、跟踪、渲染和数据集格式。源文件带有 `raw1` / `dtmm` iToF 时，来源报告仅记录其存在性。

The pipeline decodes side-by-side RGB, rectifies each pair, and recovers depth aligned to the undistorted left image. It fits metric HaMeR hand poses and lifts masked object tracks even with a stationary head. PICO head poses supply the world trajectory. All depth measurements come from binocular RGB.

## 使用 / Usage

从仓库根目录执行。使用项目的 `humanego` Conda 环境和现有预处理依赖。FFmpeg、FFprobe、HaMeR 及 ViTPose 或 MediaPipe 需可用。处理目录下直接包含的 MP4 文件。

```bash
conda activate humanego
python -m preprocess_stereo.SpatialStereoPreprocess \
  --input-dir /path/to/recordings \
  --task pick_cube --stage all \
  --cfg_path cfg/preprocess_stereo/base/PreprocessStereo.yaml \
  --stereo-backend sgbm --export-video
```

| Option | Purpose |
|---|---|
| `--stage prepare` | Decode stereo RGB, compute depth and hands, and export camera, SLAM and phase metadata. Default stage. |
| `--stage downstream` | Run indices → DINOSAM → keypoint selection → CoTracker → stereo object lifting → LaMa → VisualKpts → DatasetGen → QA on prepared recordings. |
| `--stage all` | Run both stages with isolated workers. |
| `--head-model-offset X Y Z` | Override the head-to-device model offset in metres. The default is the PICO reference vector `(-0.05057, -0.01874, 0.04309)`. |
| `--export-video` | Save depth and downstream keypoint overlay MP4s. |

同一录制按完整文件的 SHA256 分配固定编号。分阶段运行时保持配置、后端、头部偏移和导出选项一致。失败输出保留在任务的失败目录，索引记录失败原因。共享 Brown 畸变盒用于双眼，有独立视图编号时按编号分配。两个均无编号的畸变盒按左右顺序解释。头姿覆盖范围外的 RGB 帧跳过。

## 视差后端 / Disparity backends

**FoundationStereo** is the default. In `StereoDepth.yaml`, set `foundation_stereo.repo_path` to the local NVlabs checkout and `foundation_stereo.ckpt_path` to the checkpoint file. The corresponding environment variables are `FOUNDATION_STEREO_REPO` and `FOUNDATION_STEREO_CKPT`. Keep the release's companion `cfg.yaml` next to the checkpoint and match `variant` to its `vit_size` (`vit_small` maps to `vits`, `vit_large` to `vitl`). The backend uses CUDA. The upstream model constructor can initialize pretrained backbone components, so make their weights available in the normal model cache for offline use. [FoundationStereo setup and model releases](https://github.com/NVlabs/FoundationStereo)

`--stereo-backend sgbm` 使用 OpenCV 双向 StereoSGBM 和左右一致性检查，无需额外的视差模型权重。配置 `fallback_to_sgbm: true` 可在 FoundationStereo 初始化失败时切换。质检记录请求的后端和实际后端。默认深度范围是 0.12–2.50 m，默认保留双眼 PNG 和深度 PNG。

## 输出 / Output

```text
data/<task>/
├── spatial_stereo_index.json
├── .spatial_stereo_failed/
└── spatial_stereo/
    └── spatial_stereo_<task>_<NNN>/
        ├── spatial_stereo_source.json
        └── preprocess/
            ├── cfg/
            ├── aria_cam_rgb_config.json
            ├── stereo_rig_config.json
            ├── stereo_depth_stats.json
            ├── stereo_hands_diagnostics.json
            ├── stereo_object_diagnostics.json
            ├── stereo_qa_report.json
            ├── camtriangulator_results.json
            ├── camtriangulator_vis.ply
            ├── camtriangulator_vis.png
            ├── vis/stereo_depth_vis.mp4
            └── all_data/<idx>/
                ├── rgb.png
                ├── rgb_right.png
                ├── depth_stereo.png
                ├── aria_cam_rgb.json
                ├── stereo_cam.json
                ├── aria_hands.json
                ├── hamer_hands.json
                ├── aria_slam.json
                ├── aria_phases.json
                └── training_data.json
```

`depth_stereo.png` uses uint16 millimetres with zero reserved for invalid pixels. Its coordinates and optical Z values correspond to `rgb.png` and `aria_cam_rgb.json.k`. Per-frame `training_data.json` is produced for usable downstream phase frames. Keeping both eyes and depth increases disk use.

## 质检 / QA

| Report section | Contents |
|---|---|
| `calibration` | 基线、ORB/RANSAC 匹配数量、Sampson 中位数和 90 分位数。无足够匹配时状态为空。 |
| `depth` | 实际和请求的后端、有效像素比例、全序列有效深度分位数。 |
| `hands` | 每侧尺度、有效双目锚定帧比例、2D 重投影和深度误差、连续帧夹爪中点 Z 二阶差分。 |
| `objects` | 关键点跨帧 3D 离散度、点数、掩码内有效覆盖率、位姿方法和可选体积偏移。 |
| `grasp_contact` | 连续训练帧发生抓取时，手中点到最近非锚点物体中心的距离。 |
| `head_offset_rotation_drift` | 静态锚点在头部转动较大的帧中的漂移、相关系数和拟合残差。拟合仅诊断，输入偏移由 CLI 指定。 |

`StereoObjectLifter.yaml` accepts a single `pose_method` or a per-object map with a `default` entry. The default `support_plane_dense` fits the tabletop around the object mask and fuses dense stereo points across the object window. It estimates the anchor's in-plane heading with PCA or a minimum-area rectangle and points each context object's X axis toward the anchor. The fitted normal defines anchor Z and, by default, context Y. If the tabletop fit fails, it estimates the normal from dense or tracked points. Translation uses the tracked surface center by default and can use a volumetric center with `use_volumetric_center`.

Built-in alternatives are `pca1`, `pca1_fixed`, `pca2`, and `vlm`. Use `register_pose_method(name, estimator)` from `preprocess_stereo.pose_estimators` to add an estimator that accepts `PoseEstimationInput` and returns an object-to-camera transform and diagnostics.

`StereoHands.yaml` can enable right-eye hand reprojection and set the grasp mode. The pipeline uses fixed sequence scale for frames with insufficient stereo hand observations.

## 训练 / Training

在训练配置中选择双目源，使用已经完成下游处理的录制。替换示例中的 `N` 为所需训练会话数。如果将 `spatial_stereo` 设置为评估来源，训练器会为评估保留排序后的第一段。

```yaml
data_sources:
  spatial_stereo: N
eval_source: spatial_stereo
```
