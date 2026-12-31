# MiniMax-H3 v0.8 RC1：八卡 Ascend910ProB 部署

本目录提供串行 T2VA 部署。文本编码后卸载文本模型，DiT 和 VAE 解码器留在原卡，下一条请求自动恢复文本模型。v0.8 在此基础上启用 Linear 后处理融合、Attention 输入准备优化，以及完整消息尾部的通信写回、向量门控和 SwiGLU 融合。

安装时使用下表中的固定框架源码和本目录补丁。原有 `scripts/start-v061-sequential.sh` 和基础单请求入口仍可用。新入口为 `scripts/start-v08-sequential.sh`，由它调用 `scripts/start-v08-runtime.sh`。

## 环境与支持范围

| 项目 | 已验证配置 |
| --- | --- |
| 设备 | 8×Ascend910ProB，原始 910/C100/SoC103，约 32 GiB/卡，aarch64 |
| 容器 | `quay.io/ascend/cann:9.1.0-910-openeuler24.03-py3.12` |
| CANN / ATB / 驱动 | 9.1.0 / 9.1.0 / 本机驱动 26.1.0 |
| Python / PyTorch / torch_npu | 3.12.13 / 2.10.0+cpu / 2.10.0.post4 |
| vLLM | `5df63a7203cdb9328d824a27b682e77c7b9928be`，v0.32.0 |
| vLLM-Omni | `5917730a4b02aedb44d374173cdc1b10484ccd52` |
| vLLM-Ascend | `24487f4f48ee99cf45d86d1c504e645549b8c1ef` |
| 模型 | [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)，原始 FL2VA 权重 |
| 并行方式 | TP8、textTP8、USP1、ring1、VAE tile 并行8、Eager |

当前范围为串行纯文字 T2VA。视觉塔及编码组件留在 CPU，不支持直接用此入口处理参考媒体任务。未验证并发、长期压测、取消恢复或权重热更新。优化不绑定固定提示词、token 数、分辨率、帧数或步数；新长度仍可能编译 Attention。更大规格需要单独验证显存边界。

## 准备容器与模型

先检出包含本 PR 的仓库提交，部署文件位于 `deployment/ascend910-prob/`。审阅时使用 PR 分支；合入后可使用 `luoyc123/vllm-omni` 的 `910A_opt`。源码不包含模型、框架源码包、wheel 或编译缓存。

已有相同环境可直接使用下一节。新容器可在宿主执行以下命令，先将两个路径改为实际位置；`h3-prob-v08` 容器名应尚未占用：

```bash
export H3_DEPLOY_HOST_DIR=/absolute/path/to/vllm-omni/deployment/ascend910-prob
export H3_MODEL_HOST_DIR=/absolute/path/to/MiniMax-H3
docker run -d --name h3-prob-v08 \
  --network host --ipc host --privileged \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v "$H3_DEPLOY_HOST_DIR:/opt/h3-prob" \
  -v "$H3_MODEL_HOST_DIR:/models/MiniMax-H3:ro" \
  -w /opt/h3-prob --entrypoint bash \
  quay.io/ascend/cann:9.1.0-910-openeuler24.03-py3.12 \
  -lc 'exec sleep infinity'
docker exec -it h3-prob-v08 bash
```

模型应挂载为 `/models/MiniMax-H3/FL2VA`。在容器内先运行 `npu-smi info`，确认八卡识别；宿主驱动库与设备权限须正确映射。

## 安装与校验

以下均在部署目录执行。新建虚拟环境和三个源码目录应尚不存在；已经部署的环境先核对版本和补丁状态，勿重复应用补丁。

```bash
cd /opt/h3-prob
sha256sum -c SHA256SUMS
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
/usr/local/python3.12.13/bin/python3 -m venv /opt/.venv-h3-prob
source /opt/.venv-h3-prob/bin/activate
python -m pip install --index-url https://mirrors.huaweicloud.com/repository/pypi/simple pip==26.3
python -m pip install --no-deps \
  --index-url https://mirrors.huaweicloud.com/repository/pypi/simple \
  -r requirements.lock.txt
mkdir -p src
git clone https://github.com/vllm-project/vllm.git src/vllm-0.32.0
git -C src/vllm-0.32.0 checkout --detach 5df63a7203cdb9328d824a27b682e77c7b9928be
git clone https://github.com/vllm-project/vllm-omni.git src/vllm-omni
git -C src/vllm-omni checkout --detach 5917730a4b02aedb44d374173cdc1b10484ccd52
git clone https://github.com/vllm-project/vllm-ascend.git src/vllm-ascend
git -C src/vllm-ascend checkout --detach 24487f4f48ee99cf45d86d1c504e645549b8c1ef
git -C src/vllm-omni apply --check "$PWD/patches/omni-working-tree.patch"
git -C src/vllm-omni apply "$PWD/patches/omni-working-tree.patch"
git -C src/vllm-ascend apply --check "$PWD/patches/ascend-working-tree.patch"
git -C src/vllm-ascend apply "$PWD/patches/ascend-working-tree.patch"
python verify_sources.py
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.32.0 VLLM_REQUIRE_RUST_FRONTEND=0 \
  python -m pip install --no-deps --no-build-isolation -e src/vllm-0.32.0
VLLM_OMNI_TARGET_DEVICE=npu VLLM_OMNI_VERSION_OVERRIDE=0.32.0+npu \
  python -m pip install --no-deps --no-build-isolation -e src/vllm-omni
COMPILE_CUSTOM_KERNELS=0 SETUPTOOLS_SCM_PRETEND_VERSION=0.32.0rc2.dev0+g24487f4f4.d20261119 \
  python -m pip install --no-deps --no-build-isolation -e src/vllm-ascend
```

依赖锁是完整环境快照，部分 ARM64 包可能需要源码构建。任何安装或补丁失败应记录现场，不通过删依赖、强制合并或替换框架版本继续。`verify_sources.py` 仅检查所列源码身份，不能代替推理验收。上述安装指向包内的 `src/`，不是目标仓库根目录的较新框架。

## 启动与连续请求

在服务终端运行，等待 `/health` 返回成功。每次启动使用一个新的绝对记录目录；连续请求共用同一服务，不清理磁盘缓存。

```bash
cd /opt/h3-prob
export H3_PROB_VENV_PATH=/opt/.venv-h3-prob
export H3_RUN_DIR=/opt/h3-runs/v08-service-001
export MODEL_DIR=/models/MiniMax-H3/FL2VA
bash scripts/start-v08-sequential.sh
```

在另一终端检查并提交请求，上一条结束后再提交下一条：

```bash
curl --fail http://127.0.0.1:18089/health
curl --fail http://127.0.0.1:18089/v1/videos \
  -F 'model=/models/MiniMax-H3/FL2VA' \
  -F 'prompt=A lighthouse standing beside a calm sea at sunset.' \
  -F 'width=1344' -F 'height=768' -F 'num_frames=124' \
  -F 'fps=24' -F 'seconds=5' -F 'aspect_ratio=16:9' \
  -F 'num_inference_steps=8' -F 'seed=1101' -F 'flow_shift=12' \
  -F 'extra_params={"task":"t2va","duration":5.0,"aspect_ratio":"16:9","audio_flow_shift":3.0}'
```

请求和结果查询字段以固定 Omni 版本为准；包内保留基础请求工具 `scripts/smoke_request.py`。生成任务异步返回标识后，查询对应 `/v1/videos/{id}`，完成后通过 `/v1/videos/{id}/content` 获取媒体。新的提示词仍重新编码并执行所有去噪步骤，不缓存或重用上一条视频。

服务默认仅监听 `127.0.0.1:18089`，额外 CLI 参数透传，如 `--port 18090`。停止时在服务终端按 Ctrl+C，等待工作进程退出后用 `npu-smi info` 核对八卡释放。

| 设置 | 行为 |
| --- | --- |
| `H3_PROB_STAGE_POLICY=text`，默认 | 文本编码后卸载文本模型；DiT/VAE常驻；下一条恢复文本模型 |
| `H3_PROB_STAGE_POLICY=full` | 在新服务启动前选择：请求开始恢复DiT/文本，解码前卸载两者 |
| `H3_PROB_V06_CACHE` | 覆盖Query64磁盘缓存目录，默认 `runtime/query64-attention` |
| `H3_PROB_CANN_CACHE_DIR` / `ASCEND_CACHE_PATH` | 控制CANN/Ascend缓存目录；正常使用保留 |
| `H3_PROB_VENV_PATH` / `MODEL_DIR` | 覆盖环境与模型路径 |

`runtime_adapters/` 存放当前权重驻留适配，名称不限定请求分辨率。默认入口通过其中的 `residency-site/` 加载 `prob_residency.py`；基础版旧卸载和诊断入口保留在原 `optimizations-768p/` 目录。

策略在工作进程安装时固定，`full` 不表示运行中自动 OOM 回退。执行或搬运失败后工作进程拒绝复用，应记录错误并重启。数值 finite/范围保护默认保留；不要通过关闭检查处理错误。旧基础卸载入口原样保留，单请求使用限制继续适用于它。

## v0.8 开关与复验

在启动前设置环境变量，修改后使用新的 `H3_RUN_DIR` 重新启动服务。

| 设置 | 默认行为 |
| --- | --- |
| `H3_PROB_V08=1` | 启用完整消息尾部。设为 `0` 时关闭下列三项并恢复 2048 行窗口，仍保留 Linear 和 Attention 输入准备优化。 |
| `H3_PROB_TRANSPORT=1` | 写入 FP32 通信缓冲区时保留 BF16 舍入。 |
| `H3_PROB_VECTOR_GATE=1` | 向量化门控和残差更新。 |
| `H3_PROB_SWIGLU=1` | 融合尾部 SwiGLU。 |
| `H3_PROB_TAIL_PREPARE_ROWS=8192` | 支持 2048 或 8192 行，GEMM 仍按 512 行缩放。 |
| `H3_PROB_DETERMINISTIC=0` | 设为 `1` 启用 PyTorch 确定性算法。 |
| `H3_PROB_LONG_ATTENTION=0` | 设为 `1` 将 Query64 路由上限由 37760 扩至 65536 行；路由上限不代表显存或实测上限。 |

尾部执行记录位于 `$H3_RUN_DIR/tail-full/`。实验分块模式 `H3_PROB_TAIL_PIPELINE` 默认关闭，与完整消息尾部互斥。保留原有数值检查与不支持输入的回退路径。

[RC1 原始验收记录](https://github.com/graden11/-/blob/d17e365bd53ec74e6e20dfb787acd98b194f00c9/docs/optimizations/full-tail-v08/README.md)包含测试环境、缓存条件和跨规格对照。精简包未重新执行八卡整模型推理。Linux 下可先用 `python tests/check_v08_launcher.py` 检查启动参数、回退与非法设置，无需模型或 NPU。

以下为本目录的手动复验入口。环境、固定框架补丁及CANN须安装完毕，NPU测试要求八卡空闲；输出目录应使用新的位置。它们是独立部署验证脚本，尚未接入目标仓库pytest/Buildkite。

```bash
cd /opt/h3-prob
export H3_PROB_VENV_PATH=/opt/.venv-h3-prob
source env.sh
export H3_PROB_NATIVE_ATTN=1 H3_PROB_NATIVE_ROWMAX=query64_split
export H3_PROB_BF16_FINITE_BITS=1
export H3_PROB_MODULATION_FP32_GATHER=1 H3_PROB_MODULATION_FUSION=all
export H3_PROB_NORM_INPUT_CORE=1
python tests/check_v07_ops.py --output /tmp/h3-linear-prepare.json
python tests/check_v061_launcher.py --output /tmp/h3-v061-launcher.json
python tests/check_residency.py --output-dir /tmp/h3-v061-residency
python tests/check_v06.py --output-dir /tmp/h3-v061-kernels
python tests/validate_integration.py --output /tmp/h3-v061-modulation.json
torchrun --standalone --nproc-per-node=8 tests/check_native_tp8.py --output-dir /tmp/h3-v061-tp8
```

Attention验收默认使用合成输入、多个长度、保护及非默认stream，不依赖未打包的捕获文件；`--capture`为可选真实输入回放。历史长请求结果与本地局部检查分别解释，不新增性能收益承诺。
