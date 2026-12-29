# OpenBridge-Training-Hub

在 mjlab 中用 PPO 训练 Mini3 Daisy 行走和舞蹈。两项任务使用同一套 21 关节模型，仿真和 IMU 更新频率为 500 Hz，策略频率为 50 Hz。

Train Mini3 Daisy walking and dance policies with PPO in mjlab. Both tasks use the same 21-joint model, with 500 Hz simulation and IMU updates and a 50 Hz policy.

## 安装与检查 / Setup and checks

在项目根目录使用 Python 3.12 和 uv。以下 CPU 命令可快速检查两个环境。

Use Python 3.12 and uv from the project root. Run the CPU commands to check both environments.

```bash
uv sync --frozen
uv run --frozen mini3-train --task walk --device cpu --num-envs 2 --flat --smoke-test 5
uv run --frozen mini3-train --task dance --motion-file data/motions/mengguwu_v2.npz --device cpu --num-envs 2 --flat --smoke-test 5
```

## 训练 / Training

默认使用生成地形，可加 `--flat` 切换到平地。按显存调整 `--num-envs`。舞蹈动作可选 `mengguwu_v2.npz`、`breaking_v2.npz` 或 `backflip_v2.npz`。

Both tasks use generated terrain by default. Pass `--flat` for a plane and adjust `--num-envs` to fit GPU memory. Choose any of the three clips in [data/motions](data/motions).

舞蹈训练按动作文件名选择接触规则。蒙古舞和 Breaking 检查摆动脚离地高度和反复触地。Breaking 允许髋部支撑，后空翻允许手肘支撑。

Dance contact settings follow the clip filename. Mengguwu and Breaking track swing clearance and repeated foot contacts. Breaking allows hip support and Backflip allows elbow support.

```bash
uv run --frozen mini3-train --task walk --device cuda:0 --num-envs 4096
uv run --frozen mini3-train --task dance --motion-file data/motions/mengguwu_v2.npz --device cuda:0 --num-envs 4096
```

每次训练在 `logs/rsl_rl/` 下创建独立目录，保存配置、检查点和导出的策略。默认保留最近两个检查点。续训时添加 `--checkpoint /path/to/model_500.pt`。

Each run saves its configuration, checkpoints and exported policy under `logs/rsl_rl/`. The two latest checkpoints are kept by default. Add `--checkpoint /path/to/model_500.pt` to resume.

## 回放 / Playback

将示例路径替换为实际文件。用 `mini3-play` 在 mjlab 中回放检查点，或用 `mini3-sim2sim` 在原生 MuJoCo 中回放 PT 或 ONNX 策略。请将 `policy.json` 与 `policy.onnx` 放在同一目录。单独回放舞蹈策略时，用 `--motion-file` 指定对应动作。最后一条命令可直接预览舞蹈动作。

Replace the example paths with your files. Use `mini3-play` for mjlab checkpoints or `mini3-sim2sim` for PT and ONNX policies in native MuJoCo. Keep `policy.json` beside `policy.onnx`. Pass the matching clip with `--motion-file` for a standalone dance policy. The last command previews a dance clip directly.

```bash
uv run --frozen mini3-play --task walk --checkpoint /path/to/model_500.pt
uv run --frozen mini3-play --task dance --checkpoint /path/to/model_500.pt --motion-file data/motions/mengguwu_v2.npz
uv run --frozen mini3-sim2sim --task walk --checkpoint /path/to/exported/policy.onnx
uv run --frozen python -m mini3_mjlab.replay_motion --motion-file data/motions/breaking_v2.npz
```

ONNX 输出 21 维原始动作。训练和回放会在计算关节目标角后、指令延迟前，调用 [`project_targets_`](openbridge/mini3_mjlab/ankle_limits.py) 对每只脚的踝部俯仰角和横滚角做联合投影。单独使用 ONNX 时也需要这一步。

ONNX returns 21 raw actions. Training and playback call [`project_targets_`](openbridge/mini3_mjlab/ankle_limits.py) on each ankle’s pitch and roll targets before command delay. Apply the same projection when running ONNX separately.

## 机器人模型 / Robot Model

Mini3 Daisy 的 21 自由度机器人 URDF 模型可通过以下链接获取。

The 21-DOF Mini3 Daisy robot URDF model is available at the link below.

[Mini3 Daisy URDF](https://github.com/ZerothRobot/OpenBridge-Training-Hub/tree/main/openbridge/mini3_mjlab/assets/mini3_develop_v2/urdf)

## 许可 / License

[GPL-3.0](LICENSE) · [第三方声明与模型来源 / Third-party notices and model attribution](licenses/NOTICE.txt)
