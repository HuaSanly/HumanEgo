"""Persistent GPU vision, metric object updates and episode grasp association."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import logging
import os
from pathlib import Path
import time

import cv2
import numpy as np

from .config import ARM_SIDES, InferenceConfig
from .diagnostics import current_trace
from .data_types import ObjectState, Observation, SceneState, StereoFrame
from .stereo import StereoDepthEstimator

logger = logging.getLogger(__name__)


def mirror_pose(T: np.ndarray) -> np.ndarray:
    """Reflect both camera and local X, preserving a proper rotation."""
    signs = np.array([-1, 1, 1, 1], dtype=T.dtype)
    return signs[:, None] * T * signs


def mirror_intrinsics_exact(K: np.ndarray, width: int) -> np.ndarray:
    flipped = K.copy()
    flipped[0, 2] = (width - 1) - K[0, 2]
    return flipped


def split_mask_by_x(mask: np.ndarray, split_x: int) -> dict[str, np.ndarray]:
    """Assign connected instances by centroid, or cut a single merged instance."""
    binary = (mask != 0).astype(np.uint8)
    right, left = np.zeros(binary.shape, bool), np.zeros(binary.shape, bool)
    if binary.any():
        n, labels, stats, centers = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        components = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 50]
        if len(components) == 1:
            component = labels == components[0]
            right[:, split_x:] = component[:, split_x:]
            left[:, :split_x] = component[:, :split_x]
        else:
            for i in components:
                side = right if centers[i, 0] >= split_x else left
                side |= labels == i
    return {"right": right, "left": left}


def _is_hf_offline() -> bool:
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {
        "1",
        "on",
        "yes",
        "true",
    }:
        return True
    from huggingface_hub import constants

    return bool(constants.HF_HUB_OFFLINE)


def _resolve_hub_file(
    repo_id: str, filename: str, *, revision: str | None = None
) -> str:
    local_file = Path(filename).expanduser()
    if local_file.is_absolute():
        if local_file.is_file():
            return str(local_file)
        raise FileNotFoundError(f"Local weight file not found: {local_file}")
    local_repo = Path(repo_id).expanduser()
    if local_repo.is_file():
        return str(local_repo)
    if local_repo.is_dir():
        candidate = local_repo / filename
        if candidate.is_file():
            return str(candidate)
        raise FileNotFoundError(f"Local weight file not found: {candidate}")
    if local_repo.is_absolute():
        raise FileNotFoundError(f"Local weight path not found: {local_repo}")

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        return hf_hub_download(
            repo_id, filename, revision=revision, local_files_only=True
        )
    except LocalEntryNotFoundError:
        if _is_hf_offline():
            raise
        logger.info(
            "Local cache miss for %s/%s (revision=%s); downloading from Hub",
            repo_id,
            filename,
            revision,
        )
        return hf_hub_download(repo_id, filename, revision=revision)


def _load_pretrained_local_first(
    loader, repo_or_path: str, *, revision: str | None = None, **kwargs
):
    local_path = Path(repo_or_path).expanduser()
    if local_path.is_dir():
        return loader.from_pretrained(str(local_path), local_files_only=True, **kwargs)
    if local_path.is_absolute():
        raise FileNotFoundError(f"Local pretrained directory not found: {local_path}")

    try:
        return loader.from_pretrained(
            repo_or_path, revision=revision, local_files_only=True, **kwargs
        )
    except OSError:
        if _is_hf_offline():
            raise
        logger.info(
            "Local cache miss for %s (revision=%s); downloading from Hub",
            repo_or_path,
            revision,
        )
        return loader.from_pretrained(repo_or_path, revision=revision, **kwargs)


def _load_kernel_local_first(repo_id: str, *, revision: str):
    from huggingface_hub.errors import LocalEntryNotFoundError
    from kernels import get_kernel, get_local_kernel, install_kernel

    try:
        package_name, variant_path = install_kernel(
            repo_id, revision=revision, local_files_only=True
        )
    except (LocalEntryNotFoundError, FileNotFoundError):
        if _is_hf_offline():
            raise
        logger.info(
            "Local cache miss for kernel %s (revision=%s); downloading from Hub",
            repo_id,
            revision,
        )
        return get_kernel(repo_id, revision=revision)
    return get_local_kernel(variant_path, package_name)


class Segmentation:
    """DINO uses PIL RGB; SAM encodes each RGB image once for all prompts."""

    def __init__(self, config):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = config.policy["device"]
        opts = config.perception["segmentation"]
        self.threshold = opts["box_threshold"]
        self.dino_precision = opts.get("dino_precision", "float32")
        self.sam_precision = opts.get("sam_precision", "float32")
        self.joint_object_detection = opts.get("joint_object_detection", False)
        for precision in (self.dino_precision, self.sam_precision):
            if precision not in ("float32", "float16", "bfloat16"):
                raise ValueError(f"Unsupported segmentation precision: {precision}")
        self.processor = _load_pretrained_local_first(
            AutoProcessor,
            opts["dino_model_id"],
            revision=opts["dino_revision"],
            backend="pil",
        )
        self.processor.image_processor.size = {
            "shortest_edge": opts.get("dino_shortest_edge", 800),
            "longest_edge": 1333,
        }
        self.model = (
            _load_pretrained_local_first(
                AutoModelForZeroShotObjectDetection,
                opts["dino_model_id"],
                revision=opts["dino_revision"],
            )
            .to(self.device)
            .eval()
        )
        self.set_dino_kernel(opts.get("dino_cuda_kernel_revision"))
        checkpoint = _resolve_hub_file(
            opts["sam2_repo_id"], "sam2_hiera_tiny.pt", revision=opts["sam2_revision"]
        )
        self.sam = SAM2ImagePredictor(
            build_sam2(
                "configs/sam2/sam2_hiera_t.yaml",
                checkpoint,
                device=self.device,
                mode="eval",
            )
        )

    def set_dino_kernel(self, revision):
        from transformers.models.grounding_dino.modeling_grounding_dino import (
            MultiScaleDeformableAttention,
        )

        if revision:
            kernel = _load_kernel_local_first(
                "kernels-community/deformable-detr", revision=revision
            )

            def forward(
                value,
                spatial_shapes,
                spatial_shapes_list,
                level_start_index,
                sampling_locations,
                attention_weights,
                im2col_step,
            ):
                # Autocast produces mixed input types. The fused operator needs
                # one dtype; FP32 matches grid_sample's existing accumulation.
                return kernel.ms_deform_attn_forward(
                    value.float().contiguous(),
                    spatial_shapes,
                    level_start_index,
                    sampling_locations.float().contiguous(),
                    attention_weights.float().contiguous(),
                    im2col_step,
                )

        for module in self.model.modules():
            if isinstance(module, MultiScaleDeformableAttention):
                if revision:
                    module.forward = forward
                elif "forward" in module.__dict__:
                    del module.forward

    def _autocast(self, precision):
        import torch

        if precision == "float32":
            return nullcontext()
        return torch.autocast(
            device_type=torch.device(self.device).type, dtype=getattr(torch, precision)
        )

    def segment(
        self,
        rgb,
        object_prompts,
        erase_prompt=None,
        object_boxes=None,
        *,
        multi_instance_keys=frozenset(),
    ):
        if not object_prompts and erase_prompt is None and not object_boxes:
            return {}

        import torch

        prompts = dict(object_prompts)
        if erase_prompt is not None:
            prompts["arms"] = erase_prompt
        trace = current_trace()
        with torch.inference_mode():
            masks = {}
            box_groups = {}
            for key, scores, predicted_boxes in self._detect(rgb, prompts):
                prompt = prompts[key]
                keep = scores > self.threshold
                boxes = predicted_boxes[keep]
                if not len(boxes):
                    if trace:
                        trace.json(
                            f"detections/{key}.json",
                            {
                                "prompt": prompt,
                                "boxes_xyxy": [],
                                "threshold": self.threshold,
                            },
                        )
                    masks[key] = np.zeros(rgb.shape[:2], bool)
                    continue
                if key != "arms" and key not in multi_instance_keys:
                    boxes = boxes[scores[keep].argmax()].unsqueeze(0)
                cx, cy, w, h = boxes.unbind(-1)
                xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)
                xyxy *= xyxy.new_tensor(
                    [rgb.shape[1], rgb.shape[0], rgb.shape[1], rgb.shape[0]]
                )
                boxes_numpy = xyxy.float().cpu().numpy()
                if trace:
                    trace.json(
                        f"detections/{key}.json",
                        {
                            "prompt": prompt,
                            "threshold": self.threshold,
                            "selected_boxes_xyxy": boxes_numpy.tolist(),
                            "candidate_scores": scores[keep].float().cpu().tolist(),
                        },
                    )
                box_groups[key] = boxes_numpy
            # Existing metric poses provide prompts without another DINO forward.
            for key, box in (object_boxes or {}).items():
                if trace:
                    trace.json(
                        f"detections/{key}.json",
                        {
                            "source": "scene_projection",
                            "box_xyxy": None if box is None else box.tolist(),
                        },
                    )
                if box is None or not np.size(box):
                    masks[key] = np.zeros(rgb.shape[:2], bool)
                    continue
                box_groups[key] = np.asarray(box).reshape(-1, 4)
            # Decode all independent box prompts together, retaining the union
            # for multi-arm detections and one mask per protected object.
            if box_groups:
                with self._autocast(self.sam_precision):
                    self.sam.set_image(rgb)
                    result, _, _ = self.sam.predict(
                        box=np.concatenate(list(box_groups.values())),
                        multimask_output=False,
                    )
                result = result.reshape(-1, *rgb.shape[:2])
                offset = 0
                for key, boxes in box_groups.items():
                    masks[key] = np.any(result[offset : offset + len(boxes)], axis=0)
                    offset += len(boxes)
        return masks

    def _detect(self, rgb, prompts):
        objects = {k: v for k, v in prompts.items() if k != "arms"}
        joint_objects = self.joint_object_detection and len(objects) > 1
        if joint_objects:
            caption = " ".join(
                prompt.strip().rstrip(".") + " ." for prompt in objects.values()
            )
            joint_objects = (
                len(self.processor.tokenizer(caption)["input_ids"])
                <= self.model.config.max_text_len
            )
        groups = [objects] if joint_objects else [{k: v} for k, v in objects.items()]
        if "arms" in prompts:
            groups.append({"arms": prompts["arms"]})
        if not groups:
            return

        from PIL import Image

        image = Image.fromarray(rgb)
        image_inputs = None
        for group in groups:
            text = ""
            spans = {}
            for key, prompt in group.items():
                start = len(text)
                text += prompt.strip().rstrip(".") + " . "
                spans[key] = (start, len(text))
            batch = self.processor(
                images=image if image_inputs is None else None,
                text=text,
                return_tensors="pt",
            ).to(self.device)
            if image_inputs is None:
                image_inputs = {
                    key: batch[key] for key in ("pixel_values", "pixel_mask")
                }
            else:
                batch.update(image_inputs)
            with self._autocast(self.dino_precision):
                output = self.model(**batch)
            probabilities = output.logits[0].sigmoid()
            if len(group) == 1:
                yield next(iter(group)), probabilities.amax(-1), output.pred_boxes[0]
                continue
            offsets = self.processor.tokenizer(text, return_offsets_mapping=True)[
                "offset_mapping"
            ]
            for key, (start, end) in spans.items():
                # Restrict each label to its own caption tokens. Otherwise a
                # confident arm could incorrectly become the object candidate.
                indices = [
                    i
                    for i, (a, b) in enumerate(offsets)
                    if b > a and a >= start and b <= end
                ]
                yield key, probabilities[:, indices].amax(-1), output.pred_boxes[0]


class Inpainter:
    """Training-side BGR LaMa normalization, dilation and soft blending."""

    def __init__(self, config):
        import torch  # Load CUDA/cuDNN libraries before ONNX Runtime.
        import onnxruntime as ort

        self.opts = config.perception["lama"]
        path = _resolve_hub_file(
            self.opts["repo_id"], self.opts["filename"], revision=self.opts["revision"]
        )
        ort.preload_dlls()
        device_id = torch.device(config.policy["device"]).index or 0
        self.device_id = device_id
        self.binding = None
        self.cuda_inputs = {}
        self.cuda_outputs = {}
        session_options = ort.SessionOptions()
        # Requests contain exactly one image. Resolve shape arithmetic at startup
        # instead of copying shape tensors between CPU and CUDA for every FFT.
        if self.opts.get("static_batch", False) or self.opts.get("cuda_graph", False):
            session_options.add_free_dimension_override_by_name("batch", 1)
        self.session = ort.InferenceSession(
            path,
            sess_options=session_options,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": device_id,
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "enable_cuda_graph": int(self.opts.get("cuda_graph", False)),
                    },
                ),
                "CPUExecutionProvider",
            ],
        )
        if "CUDAExecutionProvider" not in self.session.get_providers():
            raise RuntimeError(
                "LaMa requires CUDAExecutionProvider; GPU initialization failed"
            )
        # ORT caches graph captures per calling thread. Startup warmup and the
        # server worker must run on the same thread to reuse that capture.
        self.executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="humanego-lama")
            if self.opts.get("cuda_graph", False)
            else None
        )

    def _run_graph(self):
        self.session.run_with_iobinding(self.binding)
        return self.binding.copy_outputs_to_cpu()[0]

    def inpaint(self, bgr, mask, protected):
        mask = cv2.dilate(
            mask.astype(np.uint8) * 255,
            np.ones((self.opts["mask_dilation"],) * 2, np.uint8),
            iterations=2,
        )
        mask[protected] = 0
        trace = current_trace()
        if trace:
            trace.image("lama/effective_mask.png", mask)
        if not np.any(mask):
            return bgr.copy()
        size = tuple(self.opts["input_size_hw"][::-1])
        image = cv2.resize(bgr, size).astype(np.float32).transpose(2, 0, 1)[None] / 255
        small = cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST)
        inputs = {
            self.session.get_inputs()[0].name: image,
            self.session.get_inputs()[1].name: (small > 127).astype(np.float32)[
                None, None
            ],
        }
        if trace:
            trace.arrays(
                "lama/inputs.npz",
                image_bgr=inputs[self.session.get_inputs()[0].name],
                mask=inputs[self.session.get_inputs()[1].name],
            )
        if self.opts.get("cuda_graph", False):
            import onnxruntime as ort

            if self.binding is None:
                self.binding = self.session.io_binding()
                for name, value in inputs.items():
                    self.cuda_inputs[name] = ort.OrtValue.ortvalue_from_numpy(
                        np.ascontiguousarray(value), "cuda", self.device_id
                    )
                    self.binding.bind_ortvalue_input(name, self.cuda_inputs[name])
                for output_meta in self.session.get_outputs():
                    output_buffer = ort.OrtValue.ortvalue_from_shape_and_type(
                        (1, 3, *self.opts["input_size_hw"]),
                        np.float32,
                        "cuda",
                        self.device_id,
                    )
                    self.cuda_outputs[output_meta.name] = output_buffer
                    self.binding.bind_ortvalue_output(output_meta.name, output_buffer)
            else:
                for name, value in inputs.items():
                    self.cuda_inputs[name].update_inplace(np.ascontiguousarray(value))
            model_output = self.executor.submit(self._run_graph).result()
        else:
            model_output = self.session.run(None, inputs)[0]
        if trace:
            trace.array("lama/output.npy", model_output)
        output = model_output[0].transpose(1, 2, 0)
        output = np.clip(
            output * 255 if output.max() <= 1.1 else output, 0, 255
        ).astype(np.uint8)
        output = cv2.resize(output, bgr.shape[1::-1])
        alpha = cv2.GaussianBlur(mask.astype(np.float32) / 255, (5, 5), 0)[..., None]
        result = (output * alpha + bgr * (1 - alpha)).astype(np.uint8)
        result[protected] = bgr[protected]
        return result


class Perception:
    def __init__(
        self,
        config: InferenceConfig,
        *,
        segmentation=None,
        inpainter=None,
        clock=time.monotonic,
    ):
        self.config = config
        arm_mode = config.deployment.get("arm_mode", "single_right")
        self.configured_sides = ARM_SIDES[arm_mode]
        self.placement_key = config.perception["anchor_key"]
        self.object_keys = tuple(sorted(config.perception["object_prompts"]))
        splitting = arm_mode == "bimanual" or config.perception.get(
            "split_single_arm", False
        )
        if not splitting:
            self.split_keys = frozenset()
        elif config.perception.get("shared_context", True):
            split_key = config.perception.get("split_key")
            self.split_keys = frozenset(self.object_keys) & {split_key}
        else:
            self.split_keys = frozenset(self.object_keys)
        # DatasetGen selects the first sorted object as the model anchor.
        self.model_anchor_key = self.object_keys[0]
        self.stereo = StereoDepthEstimator(config)
        self.segmentation = (
            segmentation if segmentation is not None else Segmentation(config)
        )
        self.inpainter = inpainter
        if self.inpainter is None and config.perception.get("erase_arms", True):
            self.inpainter = Inpainter(config)
        self.clock = clock
        self.reset()

    def reset(self):
        self.masks = None
        self._last_depth = None
        self._last_left_rgb = None
        self._split_masks = {}
        self._projected_protection = None
        self.diagnostics = {}

    def observe(self, observation, object_keys=None, scene=None) -> dict[str, np.ndarray]:
        """The original stereo and segmentation share one capture, before inpainting."""
        start = time.perf_counter()
        erase_arms = self.config.perception.get("erase_arms", True)
        if object_keys is None:
            object_keys = self.object_keys
        masks = {}
        self._projected_protection = None
        if erase_arms or object_keys:
            prompts = {
                key: self.config.perception["object_prompts"][key] for key in object_keys
            }
            options = {}
            multi_instance_keys = self.split_keys.intersection(prompts)
            if multi_instance_keys:
                options["multi_instance_keys"] = multi_instance_keys
            if erase_arms and scene is not None:
                options["object_boxes"] = self._protection_boxes(
                    scene, prompts, observation.frame.left_rgb.shape[:2]
                )
            masks = self.segmentation.segment(
                observation.frame.left_rgb,
                prompts,
                self.config.perception["erase_prompt"] if erase_arms else None,
                **options,
            )
        trace = current_trace()
        if trace:
            for key, mask in masks.items():
                trace.image(f"masks/{key}.png", mask.astype(np.uint8) * 255)
        depth_start = time.perf_counter()
        depth = self.stereo.estimate(observation.frame) if object_keys else None
        depth_s = time.perf_counter() - depth_start if depth is not None else 0.0
        self.masks = masks
        self._last_depth = depth
        self._last_left_rgb = observation.frame.left_rgb
        ratio = self.config.perception.get("split_x_ratio", 0.5)
        split_x = int(observation.frame.left_rgb.shape[1] * ratio)
        self._split_masks = {
            key: split_mask_by_x(masks[key], split_x)
            for key in self.split_keys.intersection(object_keys)
        }
        if trace:
            if depth is not None:
                settings = self.config.perception["stereo"]
                backend = settings["backend"]
                trace.json("stereo/depth_stats.json", {
                    "backend": backend,
                    "settings": settings[backend],
                    "elapsed_s": depth_s,
                    "valid_ratio": float(depth.valid_mask.mean()),
                    "depth_range_m": [settings["min_depth_m"], settings["max_depth_m"]],
                })
                trace.arrays(
                    "stereo/depth.npz",
                    disparity_px=depth.disparity_px,
                    depth_m=depth.depth_m,
                    valid_mask=depth.valid_mask,
                )
            trace.json(
                "stereo/status.json",
                {"computed": depth is not None, "localized_objects": list(object_keys)},
            )
        points = {}
        for key in object_keys:
            if key not in self._split_masks:
                points[key] = self.stereo.points_from_mask(depth, masks[key])
                if trace:
                    trace.arrays("stereo/object_points.npz", **points)
        self.diagnostics = {
            "arm_erasure_enabled": erase_arms,
            "localized_objects": list(object_keys),
            "stereo_s": depth_s,
            "valid_points": {k: len(v) for k, v in points.items()},
            "mask_pixels": {k: int(v.sum()) for k, v in masks.items()},
            "geometry_segmentation_s": time.perf_counter() - start,
        }
        return points

    def _protection_boxes(self, scene, prompts, shape):
        if isinstance(scene, SceneState):
            return {
                key: self._object_box(obj, self.configured_sides[0])
                for key, obj in scene.objects.items()
                if key not in prompts
            }
        boxes = {}
        projection = np.zeros(shape, np.uint8)
        for side, side_scene in scene.items():
            for key, obj in side_scene.objects.items():
                box = self._object_box(obj, side)
                if key not in prompts:
                    projected = boxes.setdefault(key, [])
                    if box is not None:
                        projected.append(box)
                if box is not None:
                    # Keep projected protection separate from localization masks.
                    cv2.rectangle(
                        projection,
                        tuple(np.floor(box[:2]).astype(int)),
                        tuple(np.ceil(box[2:]).astype(int)),
                        1,
                        -1,
                    )
        self._projected_protection = projection.astype(bool)
        return {key: np.asarray(projected) for key, projected in boxes.items()}

    def _object_box(self, obj, side="right"):
        points = obj.kpts_local @ obj.T_in_cam[:3, :3].T + obj.T_in_cam[:3, 3]
        if side == "left":
            points[:, 0] *= -1
        points = points[points[:, 2] > 0]
        if len(points) < 3:
            return None
        uv = points @ self.stereo.K.T
        uv = uv[:, :2] / uv[:, 2:]
        low = np.maximum(uv.min(axis=0) - 4, [0, 0])
        high = np.minimum(uv.max(axis=0) + 4, [639, 479])
        return (
            np.concatenate([low, high]).astype(np.float32)
            if np.all(high > low)
            else None
        )

    @staticmethod
    def _crop_for_vlm(left_rgb: np.ndarray, mask: np.ndarray, *, mirror: bool = False, pad: int = 40):
        from PIL import Image

        ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
        crop = left_rgb
        if len(ys):
            h, w = left_rgb.shape[:2]
            x1, x2 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)
            y1, y2 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
            crop = left_rgb[y1:y2, x1:x2]
        return Image.fromarray(cv2.flip(crop, 1) if mirror else crop)

    def _locate(self, points, existing=None, *, side="right", side_masks=None):
        from utils.pose_estimators import (
            PoseEstimationInput,
            estimate_pose,
            resolve_pose_method,
        )

        depth = self._last_depth
        has_metric_depth = (
            depth is not None
            and hasattr(depth, "depth_m")
            and hasattr(depth, "valid_mask")
        )
        left_rgb = self._last_left_rgb
        masks = self.masks
        exclude_mask = None
        if depth is not None and masks:
            exclude_mask = np.logical_or.reduce(list(masks.values()), axis=0)
            if self._projected_protection is not None:
                exclude_mask |= self._projected_protection
        localization_masks = side_masks if side_masks is not None else (masks or {})
        pose_method_cfg = self.config.perception.get("pose_method", "support_plane_dense")
        pose_cfg = dict(self.config.perception.get("pose_estimation", {}))

        objects = {}
        for key in self.object_keys:
            pts = points.get(key, [])
            if len(pts) < 8:
                continue
            is_anchor = key == self.model_anchor_key
            anchor = objects.get(self.model_anchor_key) or (existing or {}).get(
                self.model_anchor_key
            )
            if not is_anchor and anchor is None:
                continue
            method = resolve_pose_method(pose_method_cfg, key, default="support_plane_dense")
            raw_pts = np.asarray(pts, dtype=np.float64)
            center_cam = grasp_info = support_normal = dense_pts = None
            obj_mask = localization_masks.get(key)
            if depth is not None and obj_mask is not None:
                surface_center = raw_pts.mean(axis=0)
                center_cam, grasp_info = self.stereo.estimate_volume_center(
                    depth,
                    obj_mask,
                    raw_pts,
                    surface_center,
                    exclude_mask=exclude_mask,
                )
                if grasp_info and "support_normal_cam" in grasp_info:
                    support_normal = np.asarray(grasp_info["support_normal_cam"], dtype=np.float64)
                if method == "support_plane_dense" and has_metric_depth:
                    if support_normal is None:
                        plane = self.stereo.fit_support_plane(
                            depth, obj_mask, exclude_mask=exclude_mask,
                            surface_center_cam=surface_center,
                        )
                        if plane is not None:
                            support_normal = np.asarray(plane["support_normal_cam"], dtype=np.float64)
                    dense_pts = self.stereo.dense_points_from_mask(
                        depth, obj_mask,
                        max_points=int(pose_cfg.get("dense_cloud_max_points", 4000)),
                    )

            crop_img = None
            if method == "vlm" and left_rgb is not None and obj_mask is not None:
                crop_img = self._crop_for_vlm(left_rgb, obj_mask, mirror=(side == "left"))

            pts = raw_pts.copy()
            if side == "left":
                pts[:, 0] *= -1
                if dense_pts is not None and len(dense_pts):
                    dense_pts = dense_pts.copy()
                    dense_pts[:, 0] *= -1
                if support_normal is not None:
                    support_normal = support_normal * [-1.0, 1.0, 1.0]
                if center_cam is not None:
                    center_cam = center_cam * [-1, 1, 1]
                    for field in ("offset_cam_m", "support_normal_cam"):
                        if grasp_info and field in grasp_info:
                            x, y, z = grasp_info[field]
                            grasp_info = grasp_info | {field: [-x, y, z]}
            try:
                T, pose_info = estimate_pose(
                    method,
                    PoseEstimationInput(
                        points_cam=pts,
                        is_anchor=is_anchor,
                        anchor_center_cam=None if anchor is None else anchor.T_in_cam[:3, 3],
                        dense_points_cam=dense_pts,
                        support_normal_cam=support_normal,
                        volumetric_center_cam=center_cam,
                        crop_img=crop_img,
                        cfg=pose_cfg,
                    ),
                )
            except ValueError as exc:
                if "Unknown stereo object pose method" in str(exc):
                    raise
                continue
            self.diagnostics.setdefault("pose_methods", {})[key] = pose_info["pose_method"]
            local = (pts - T[:3, 3]) @ T[:3, :3]
            pose_f32, local_f32 = T.astype(np.float32), local.astype(np.float32)
            if center_cam is None:
                objects[key] = ObjectState(pose_f32, local_f32)
                continue
            center_local = ((center_cam - T[:3, 3]) @ T[:3, :3]).astype(np.float32)
            objects[key] = ObjectState(
                pose_f32,
                local_f32,
                grasp_center_local=center_local if np.isfinite(center_local).all() else None,
                grasp_center_info=grasp_info,
            )
        return objects

    def _locate_side(self, side, keys, points, existing=None):
        side_points = {key: points[key] for key in keys if key in points}
        side_masks = {}
        for key in keys:
            if key in self._split_masks:
                mask = self._split_masks[key][side]
                side_masks[key] = mask
                side_points[key] = self.stereo.points_from_mask(self._last_depth, mask)
            elif self.masks is not None and key in self.masks:
                side_masks[key] = self.masks[key]
        if side == "right" and not self.split_keys:
            return self._locate(side_points, existing)
        self.diagnostics.setdefault("valid_points_by_side", {})[side] = {
            key: len(pts) for key, pts in side_points.items()
        }
        trace = current_trace()
        if trace and side_points:
            trace.arrays(f"stereo/object_points_{side}.npz", **side_points)
        return self._locate(side_points, existing, side=side, side_masks=side_masks)

    def _hand_in_cam(self, robot, side):
        hand = robot.T_ee_in_cam @ np.asarray(self.config.extrinsics["T_EE_from_hand"])
        return mirror_pose(hand) if side == "left" else hand

    def initialize_scene(
        self, observation: Observation
    ) -> SceneState | dict[str, SceneState]:
        points = self.observe(observation)
        now = self.clock()
        scenes = {}
        for side in self.configured_sides:
            robot = observation.robots[side]
            objects = self._locate_side(side, self.object_keys, points)
            missing = set(self.object_keys) - objects.keys()
            if missing:
                raise ValueError(
                    f"Cannot initialize {side} scene: missing valid metric objects "
                    f"{sorted(missing)}; {self.diagnostics}"
                )
            scene = SceneState(
                objects,
                deepcopy(objects[self.model_anchor_key]),
                self._hand_in_cam(robot, side),
                robot.gripper,
                last_seen=dict.fromkeys(objects, now),
                model_anchor_key=self.model_anchor_key,
            )
            if observation.arm_active[side]:
                self._associate(scene, now)
            scenes[side] = scene
        logger.info(
            "Scenes initialized sides=%s diagnostics=%s",
            self.configured_sides,
            self.diagnostics,
        )
        return scenes if len(scenes) == 2 else scenes[self.configured_sides[0]]

    def update_scene(
        self, observation: Observation, scene: SceneState | dict[str, SceneState]
    ) -> SceneState | dict[str, SceneState]:
        single = isinstance(scene, SceneState)
        scenes = {self.configured_sides[0]: scene} if single else scene
        updated = dict(scenes)
        now = self.clock()
        mode = self.config.perception.get("object_update_mode", "continuous")
        events = mode in ("events", "kinematic")
        relocalize_on_release = mode != "kinematic"
        requested = {}
        for side in self.configured_sides:
            if not observation.arm_active[side]:
                continue
            # Commit state only after every active side passes localization checks.
            side_scene = deepcopy(scenes[side])
            self._propagate_hand(
                side_scene,
                observation.robots[side],
                side,
                now,
                relocalize_on_release=relocalize_on_release,
            )
            updated[side] = side_scene
            keys = side_scene.relocalization_started if events else self.object_keys
            requested[side] = tuple(key for key in keys if key != side_scene.latched_object)

        if not requested:
            self.reset()
            return scene

        object_keys = tuple(sorted({key for keys in requested.values() for key in keys}))
        if len(self.configured_sides) == 2:
            points = self.observe(observation, object_keys, updated)
        elif events:
            points = self.observe(observation, object_keys, updated[self.configured_sides[0]])
        else:
            points = self.observe(observation)
        for side, keys in requested.items():
            side_scene = updated[side]
            visible = self._locate_side(side, keys, points, side_scene.objects)
            self._update_objects(side, side_scene, visible, now, events)
        return updated[self.configured_sides[0]] if single else updated

    def _propagate_hand(self, scene, robot, side, now, *, relocalize_on_release=True):
        scene.hand_in_cam = self._hand_in_cam(robot, side)
        scene.gripper = robot.gripper
        held = scene.latched_object
        if held:
            scene.objects[held].T_in_cam = scene.hand_in_cam @ scene.T_object_in_hand
            scene.last_seen[held] = now
            if scene.gripper <= 0.5:
                scene.latched_object, scene.T_object_in_hand = None, None
                if relocalize_on_release:
                    scene.relocalization_started[held] = now

    def _update_objects(self, side, scene, visible, now, events):
        for key, obj in visible.items():
            if key != scene.latched_object:
                scene.objects[key] = obj
                scene.last_seen[key] = now
                scene.relocalization_started.pop(key, None)
        self._associate(scene, now, require_fresh=not events)
        ttl = self.config.perception.get("object_ttl_s", 1.0)
        deadlines = scene.relocalization_started if events else scene.last_seen
        for key, last_valid in deadlines.items():
            if key != scene.latched_object and now - last_valid > ttl:
                raise ValueError(f"{side} {key}: visual localization expired after {ttl}s")

    def _associate(self, scene, now, require_fresh=True):
        if scene.latched_object is not None or scene.gripper <= 0.5:
            return
        # Event mode assumes stationary unheld objects; pending relocation is untrusted.
        distances = {
            key: np.linalg.norm(obj.T_in_cam[:3, 3] - scene.hand_in_cam[:3, 3])
            for key, obj in scene.objects.items()
            if key != self.placement_key
            and key not in scene.relocalization_started
            and (not require_fresh or scene.last_seen[key] == now)
        }
        closest = min(distances, key=distances.get, default=None)
        if closest is not None and distances[closest] < 0.20:
            scene.latched_object = closest
            scene.T_object_in_hand = (
                np.linalg.inv(scene.hand_in_cam) @ scene.objects[closest].T_in_cam
            )

    def erase_arms(self, frame: StereoFrame) -> np.ndarray:
        if self.masks is None:
            raise RuntimeError(
                "Scene measurement must precede inpainting for this capture"
            )
        bgr = cv2.cvtColor(frame.left_rgb, cv2.COLOR_RGB2BGR)
        trace = current_trace()
        if not self.config.perception.get("erase_arms", True):
            if trace:
                trace.json(
                    "lama/status.json",
                    {"requested": False, "reason": "arm_erasure_disabled"},
                )
            self.diagnostics["inpainting"] = "disabled"
            return bgr

        if self.inpainter is None:
            self.inpainter = Inpainter(self.config)
        protected = np.zeros(frame.left_rgb.shape[:2], bool)
        for key in self.object_keys:
            if key in self.masks:
                protected |= self.masks[key]
        if self._projected_protection is not None:
            protected |= self._projected_protection
        mask = self.masks["arms"] & ~protected
        has_mask = bool(mask.any())
        if trace:
            trace.image("masks/protected_objects.png", protected.astype(np.uint8) * 255)
            trace.image("masks/arms_to_erase.png", mask.astype(np.uint8) * 255)
            trace.json("lama/status.json", {"requested": has_mask})
        if not has_mask:
            self.diagnostics["inpainting"] = "empty_mask"
            return bgr
        start = time.perf_counter()
        result = self.inpainter.inpaint(bgr, mask, protected)
        self.diagnostics.update(
            inpainting="inpainted", inpaint_s=time.perf_counter() - start
        )
        return result
