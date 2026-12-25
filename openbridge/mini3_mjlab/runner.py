"""Mini3 checkpoint retention with a synchronized latest ONNX export."""

from pathlib import Path
import re
import warnings

from mjlab.rl.runner import MjlabOnPolicyRunner

from .checkpoint import resolve_gait_clock, resolve_joint_vel_obs_scale, validate_control_contract
from .policy_export import export_policy, policy_contract
from .domain_randomization import JOINT_VEL_OBS_SCALE

CHECKPOINTS_TO_KEEP = 2
_CHECKPOINT_NAME = re.compile(r"model_([0-9]+)\.pt")


class Mini3OnPolicyRunner(MjlabOnPolicyRunner):
    def __init__(self, env, train_cfg: dict, log_dir: str | None = None,
                 device: str = "cpu", *, task: str,
                 joint_vel_obs_scale: float = JOINT_VEL_OBS_SCALE,
                 gait_clock: dict | None = None,
                 keep_checkpoints: int = CHECKPOINTS_TO_KEEP) -> None:
        if type(keep_checkpoints) is not int or keep_checkpoints < 0:
            raise ValueError("keep_checkpoints must be a non-negative integer")
        self.keep_checkpoints = keep_checkpoints
        self._checkpoint_directory = Path(log_dir).resolve() if log_dir is not None else None
        self.task = task
        self.gait_clock = policy_contract(task, joint_vel_obs_scale, gait_clock).get("gait_clock")
        self.joint_vel_obs_scale = joint_vel_obs_scale
        self.export_checkpoint: str | None = None
        super().__init__(env, train_cfg, log_dir, device)

    def _motion_reference(self) -> dict | None:
        if self.task == "dance":
            return self.env.unwrapped.command_manager.get_term("motion").motion.reference_metadata
        return None

    def save(self, path: str, infos: dict | None = None) -> None:
        infos = {
            **(infos or {}),
            "policy_contract": policy_contract(
                self.task, self.joint_vel_obs_scale, gait_clock=getattr(self, "gait_clock", None),
                motion_reference=self._motion_reference(),
            ),
        }
        super().save(path, infos)
        self.export_checkpoint = Path(path).name
        self.export_policy_to_onnx(str(Path(path).parent / "exported"))
        self._prune_checkpoints(Path(path))

    def _prune_checkpoints(self, saved_checkpoint: Path) -> None:
        """Prune this run only after saving and exporting successfully; zero keeps all."""
        directory = getattr(self, "_checkpoint_directory", None)
        keep = getattr(self, "keep_checkpoints", CHECKPOINTS_TO_KEEP)
        if (not keep or directory is None or saved_checkpoint.parent.resolve() != directory
                or _CHECKPOINT_NAME.fullmatch(saved_checkpoint.name) is None
                or saved_checkpoint.is_symlink() or not saved_checkpoint.is_file()):
            return
        checkpoints = []
        for path in directory.iterdir():
            match = _CHECKPOINT_NAME.fullmatch(path.name)
            if match is not None and not path.is_symlink() and path.is_file():
                checkpoints.append((int(match.group(1)), path))
        checkpoints.sort(key=lambda item: (item[0], item[1].name), reverse=True)
        for _, path in checkpoints[keep:]:
            try:
                path.unlink()
            except OSError as error:
                warnings.warn(f"Could not remove old checkpoint {path}: {error}", RuntimeWarning, stacklevel=2)

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True,
             map_location: str | None = None) -> dict:
        # Validate before loading any weights or restoring environment counters.
        validate_control_contract(Path(path), task=self.task)
        resolve_joint_vel_obs_scale(Path(path), task=self.task, requested=self.joint_vel_obs_scale)
        gait_clock = getattr(self, "gait_clock", None)
        resolve_gait_clock(Path(path), task=self.task,
                           requested=gait_clock if gait_clock is not None else {"period_s": 0.0})
        infos = super().load(path, load_cfg, strict, map_location)
        self.export_checkpoint = Path(path).name
        return infos

    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx",
                              verbose: bool = False) -> None:
        destination = export_policy(
            self.alg.get_policy(), Path(path), task=self.task,
            checkpoint=self.export_checkpoint, walk_joint_vel_scale=self.joint_vel_obs_scale,
            gait_clock=getattr(self, "gait_clock", None),
            motion_reference=self._motion_reference(), filename=filename, verbose=verbose,
        )
        print(f"Exported ONNX: {destination} (checkpoint: {self.export_checkpoint})")
