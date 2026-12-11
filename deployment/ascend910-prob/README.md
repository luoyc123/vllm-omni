# MiniMax-H3 v0.6.1：八卡 Ascend910ProB 部署

本目录在已合入的 ProB 基础部署上提供 v0.6.1 累积优化：TIK 融合 Attention、BF16 精确转换与检查、门控/残差及 Norm 仿射融合、运行时长度布局/Cast/RoPE、预编译文本 Norm，以及串行连续请求的权重驻留管理。文本编码后仅卸载文本模型，DiT 与 VAE 解码器留在原卡，下一条请求自动恢复文本模型。

这是使用固定框架版本的独立部署目录。安装时另取下表中的框架源码并应用本目录补丁；目标仓库根目录的框架、后端选择、依赖及 CI 配置保持原状。本版精简启动和验收材料，移除了默认关闭的权重标量缓存与开发用调制 A/B 重放。TIK builder、C++ 队列、计算顺序、精度保护及不支持输入的正确回退均保留。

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

已有相同环境可直接使用下一节。新容器可在宿主执行以下命令，先将两个路径改为实际位置；`h3-prob-v061` 容器名应尚未占用：

```bash
export H3_DEPLOY_HOST_DIR=/absolute/path/to/vllm-omni/deployment/ascend910-prob
export H3_MODEL_HOST_DIR=/absolute/path/to/MiniMax-H3
docker run -d --name h3-prob-v061 \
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
docker exec -it h3-prob-v061 bash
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
export H3_RUN_DIR=/opt/h3-runs/v061-service-001
export MODEL_DIR=/models/MiniMax-H3/FL2VA
bash scripts/start-v061-sequential.sh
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

策略在工作进程安装时固定，`full` 不表示运行中自动 OOM 回退。执行或搬运失败后工作进程拒绝复用，应记录错误并重启。数值 finite/范围保护默认保留；不要通过关闭检查处理错误。旧基础卸载入口原样保留，单请求使用限制继续适用于它。

## 验证结果与复验

正式发布运行代码的历史完整八步验收：同一新服务依次执行A首次、相同A热态、全新B，仅B替换提示词。每条1344×768、5秒、124帧、24fps、8卡8步、seed1101；保留磁盘编译缓存和已构建扩展，无额外目标推理预热，启动375.118秒另计。

| 条件 | 文本/s | 去噪/s | decode合计/s | 服务端总计/s |
| --- | ---: | ---: | ---: | ---: |
| A首次，49 token | 24.701 | 698.412 | 113.688 | 842.070，14分02秒 |
| A热态，相同表单 | 5.086 | 606.280 | 22.375 | 637.729，10分38秒 |
| 全新B，33 token | 87.237 | 690.322 | 21.923 | 805.387，13分25秒 |

三条媒体完整性、精度保护和八卡运行检查通过，无OOM或分配重试。A首次→热态的204.341秒差额包含运行时准备和缓存复用，不能作为卸载策略独立收益。新B实际Attention对象编译29.016秒，已经计入请求。该序列不是版本A/B、全空缓存部署或长期稳定性证明，也不保证任意陌生请求低于15分钟。

这些结果来自[正式发布提交](https://github.com/graden11/-/commit/22d97f5203a955b079c454cf3bee67fc532a2165)，[完整报告](https://github.com/graden11/-/blob/377e5e9200e47a231fbf8ba4021ddf7480fb1569/docs/optimizations/text-residency-20261211/full8-acceptance-20261211.md)、[结构化数据](https://github.com/graden11/-/blob/377e5e9200e47a231fbf8ba4021ddf7480fb1569/docs/optimizations/text-residency-20261211/full8-acceptance-20261211.json)和[优化总账](https://github.com/graden11/-/blob/377e5e9200e47a231fbf8ba4021ddf7480fb1569/docs/optimizations/OPTIMIZATION_REVIEW_AFTER_55MIN_20261210.md)使用固定提交链接。本次精简目录的局部复验另列，不将历史完整模型结果改称精简包已经重跑八步。

本地精简目录验收：启动参数及两种策略环境对照通过；真实NPU生命周期检查通过；62项Attention/Norm/转换/RoPE/回退检查通过；三段外围融合接入检查通过；四组Linear输出与发布代码逐位一致，非法权重拒绝；八rank Attention＋投影/HCCL集成通过。结束后八卡空闲。后续精简目录已完成下列三条完整八步请求验收。


精简目录完整八步复验（相同硬件/请求规格，A首次→相同A热态→全新44-token C）：

| 请求 | 文本/s | 去噪/s | 视频解码/s | 音频解码/s | decode合计/s | 服务端总计/s | rank0峰值预留/MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first-A-eight | 23.948 | 943.832 | 71.955 | 50.628 | 122.849 | **1096.221** | 24798 |
| warm-A-eight | 4.996 | 606.608 | 21.455 | 0.196 | 21.919 | **637.885** | 24798 |
| new-C-eight | 86.027 | 691.292 | 22.198 | 0.215 | 22.696 | **805.656** | 25218 |

本轮启动297.100秒另计，三条共用服务，无额外目标推理预热。保留与历史相同的磁盘缓存起点及局部检查已构建扩展；精简目录首条仍补建大形状内核，该成本计入请求。每条视频124帧及音频检查通过，八卡无OOM/分配重试，结束后停服释放。三条共9600次主融合调用，DiT地址不变，后两条自动恢复文本。首条与历史发布目录的构建覆盖不同，C与历史B也不同，不能据此声明版本净收益。

以下为本目录的手动复验入口。环境、固定框架补丁及CANN须安装完毕，NPU测试要求八卡空闲；输出目录应使用新的位置。它们是独立部署验证脚本，尚未接入目标仓库pytest/Buildkite。

```bash
cd /opt/h3-prob
export H3_PROB_VENV_PATH=/opt/.venv-h3-prob
source env.sh
export H3_PROB_NATIVE_ATTN=1 H3_PROB_NATIVE_ROWMAX=query64_split
export H3_PROB_BF16_FINITE_BITS=1
export H3_PROB_MODULATION_FP32_GATHER=1 H3_PROB_MODULATION_FUSION=all
export H3_PROB_NORM_INPUT_CORE=1
python tests/check_v061_launcher.py --output /tmp/h3-v061-launcher.json
python tests/check_residency.py --output-dir /tmp/h3-v061-residency
python tests/check_v06.py --output-dir /tmp/h3-v061-kernels
python tests/validate_integration.py --output /tmp/h3-v061-modulation.json
torchrun --standalone --nproc-per-node=8 tests/check_native_tp8.py --output-dir /tmp/h3-v061-tp8
```

Attention验收默认使用合成输入、多个长度、保护及非默认stream，不依赖未打包的捕获文件；`--capture`为可选真实输入回放。历史长请求结果与本地局部检查分别解释，不新增性能收益承诺。
