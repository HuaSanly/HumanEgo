"""Native LeRobot configuration for the HumanEgo serving interface."""

from dataclasses import dataclass

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies import RTCConfig

from .config import ARM_SIDES


@PreTrainedConfig.register_subclass("humanego")
@dataclass
class HumanEgoConfig(PreTrainedConfig):
    chunk_size: int = 50
    n_action_steps: int = 50
    arm_mode: str = "single_right"
    rtc_config: RTCConfig | None = None

    def __post_init__(self):
        super().__post_init__()
        if (
            self.n_obs_steps != 1
            or self.chunk_size != 50
            or not 0 < self.n_action_steps <= 50
        ):
            raise ValueError(
                "HumanEgo requires one observation and a 50-step prediction horizon"
            )
        if self.use_amp or self.dtype is not None:
            raise ValueError(
                "HumanEgo preserves the original float32 policy; AMP/dtype overrides are unsupported"
            )
        inputs, outputs = self._expected_features()
        self.input_features = self.input_features or inputs
        self.output_features = self.output_features or outputs
        self.validate_features()

    def _expected_features(self):
        if self.arm_mode not in ARM_SIDES:
            raise ValueError(f"Unsupported HumanEgo arm_mode {self.arm_mode!r}")
        shape = (10 * len(ARM_SIDES[self.arm_mode]),)
        inputs = {
            f"observation.images.head_{side}": PolicyFeature(
                FeatureType.VISUAL, (3, 480, 640)
            )
            for side in ("left", "right")
        }
        inputs["observation.state"] = PolicyFeature(FeatureType.STATE, shape)
        if self.arm_mode == "bimanual":
            inputs["observation.arm_active"] = PolicyFeature(FeatureType.STATE, (2,))
        return inputs, {"action": PolicyFeature(FeatureType.ACTION, shape)}

    def validate_features(self):
        inputs, outputs = self._expected_features()
        if self.input_features != inputs or self.output_features != outputs:
            raise ValueError(
                f"HumanEgo features must match the {self.arm_mode} stereo640 contract"
            )

    @property
    def observation_delta_indices(self):
        return [0]

    @property
    def action_delta_indices(self):
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self):
        return None

    def get_optimizer_preset(self):
        raise NotImplementedError(
            "This plugin serves the existing ICTPolicy; use the original trainer"
        )

    def get_scheduler_preset(self):
        return None
