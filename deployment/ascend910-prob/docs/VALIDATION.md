# 验证摘要与复现

本PR保留部署代码、完整README和回归程序。运行及测试源码与
[`graden11/-@f0530b3`](https://github.com/graden11/-/commit/f0530b34376acf07e99072d1f8243f0acc52330e)
逐字节一致。历史报告、逐卡JSON及各轮实验记录通过固定提交链接访问，不重复放入本PR。

## 当前完整请求

8×Ascend910ProB（SoC103/C100，约32GB HBM/卡），CANN/ATB9.1.0、Python3.12.13、
torch2.10.0+cpu、torch_npu2.10.0.post4；安装的框架固定提交见根README第2节和第5.9节。
MiniMax-H3 FL2VA纯T2VA，1344×768、124帧、24fps、8步、seed1101、flow shift12/3，
DiT及文本TP8、USP1、ring1、eager、TORCH_SDPA。全部累积优化开启，解码前卸载保留。

| 请求条件 | 文本编码 / 秒 | 去噪 / 秒 | decode / 秒 | 整单，不含启动 |
| --- | ---: | ---: | ---: | ---: |
| 木船，已有对应磁盘产物 | 31.183 | 755.191 | 138.035 | 929.940秒，15分30秒 |
| 狐狸，已有对应磁盘产物 | 22.307 | 766.369 | 172.767 | 966.754秒，16分07秒 |
| 新火车规格，首次 | 193.919 | 911.391 | 151.414 | 1264.242秒，21分04秒 |
| 火车原样复测 | 21.980 | 759.972 | 162.355 | 949.703秒，15分50秒 |

每条新起服务、保留磁盘缓存，无请求预热，启动约346～367秒单列。
79份运行源码及除提示词外参数一致；实际31/35/45token，对应valid Key37741/37745/37755，Q/K仍37760。
八卡各400次主干native调用，共3200次；完整124帧H264和每通道165600个有限音频样本校验通过。
完整条件和逐次证据见[请求缓存矩阵](https://github.com/graden11/-/blob/f0530b34376acf07e99072d1f8243f0acc52330e/docs/optimizations/attention-kernel-20261205/REQUEST_CACHE_MATRIX_20261206.md)。

火车首次共享构建一次自研核25.017秒，复测未构建新自研核。稳定步骤约86～88秒；
大部分差额在文本和首步，但不能将整单节省314.539秒全部称为纯编译。
CompileOp包括查找、准备和可能的编译，且与设备执行可重叠。单次记录不构成任意请求的SLA。

## 已完成回归

- 原v0.5包内56项精确替换检查，包括真实768P保存QKV的FP32/BF16逐位输出、检查标志、异常和非默认stream。
- 新旧融合核各10类入口/回退及9类非有限输入拒绝，4类Linear输入、5类标志检查，八rank合成Attention/投影/HCCL检查。
- 移到本PR子目录后另行通过10类路由/回退、9类非有限输入拒绝、环境关闭行为及八rank合成Attention/投影/HCCL检查。
- 当前精简只调整文档、证据链接、分发元数据和校验清单；除README、元数据及校验清单外的83个部署和测试文件逐字节保留，不新增设备执行。

原包内检查记录见[packaging-validation.json](https://github.com/graden11/-/blob/f0530b34376acf07e99072d1f8243f0acc52330e/docs/optimizations/attention-kernel-20261205/results/packaging-validation.json)。
配对计时、原始完整请求和逐卡检查见[固定证据目录](https://github.com/graden11/-/tree/f0530b34376acf07e99072d1f8243f0acc52330e/docs/optimizations/attention-kernel-20261205/results)。
完整生成来自原实验部署，不代表PR子目录版本或新容器又跑过一次完整模型。

## 回归命令

先按根README安装，在设备空闲时从部署包根目录运行；输出目录必须尚不存在。
以下是独立命令行检查，不是目标仓库通用pytest测试套件。
`check_attention_v05.py` 可选 `--capture /path/to/real-qkv.pt` 补充真实输入，该张量不随源码提供。

```bash
source env.sh
source scripts/enable-v05.sh
export PYTHONPATH="$PWD/compat:$PWD/tests:${PYTHONPATH}"
python tests/check_attention_v05.py --output-dir /experiment-data/v05-check-exact-001
python tests/check_native_attention.py --output-dir /experiment-data/v05-check-route-001
python tests/validate_linear_input.py --output-dir /experiment-data/v05-check-linear-001
python tests/validate_batch_flags.py --output-dir /experiment-data/v05-check-flags-001
torchrun --standalone --nnodes=1 --nproc-per-node=8 tests/check_native_tp8.py \
  --output-dir /experiment-data/v05-check-tp8-001
```

运行完整请求使用根README第6.2节启动器和第7.2节客户端；每条请求结束后停服并确认设备释放，再重启测试。

## 未解决或未验证

API allocator峰值仍29786MiB，HBM接近上限；各当前请求一次rank0的20MiB分配失败后回收重试成功。
保留解码前权重卸载、每进程单请求；自动恢复、任意规格预热和文本归约波动尚未解决。
完整媒体检查不证明全量数值或视觉等价，相同seed可能产生不同媒体。

PR仍为草稿：SPDX、原有导入及Ruff/格式检查问题尚未解决，补丁上下文及原helper EOF也触发空白检查。
目标根框架pytest、Buildkite、完整pre-commit和shellcheck未运行；不能据本次文档精简声称这些检查通过。
