# 部署版本演进

本目录提供当前v0.5完整部署代码。历史版本、详细实验报告和JSON证据保存在
[来源仓库的固定v0.5提交](https://github.com/graden11/-/tree/f0530b34376acf07e99072d1f8243f0acc52330e)，
本PR仅保留部署及回归所需文件，避免重复归档。

| 来源仓库标签 | 累积内容 |
| --- | --- |
| `h3-prob-v0.1-baseline` | 原基础部署与完整八步记录 |
| `h3-prob-v0.2-bf16-direct-store` | GIL安全的BF16输出直接写回 |
| `h3-prob-v0.3-native-attention` | 独立C100分块QK、前缀mask、在线Softmax及PV融合 |
| `h3-prob-v0.4-conversion-layout` | 外围融合、转换与布局优化、Norm输入展开及最终Norm分块 |
| `h3-prob-v0.5-attention-kernel` | 精确行max、检查准备和向量广播；累积开启Linear输入展开及检查标志批量归约 |

这些标签属于 `graden11/-`，不要求目标仓库具有同名标签。
详细历史见[固定版本说明](https://github.com/graden11/-/blob/f0530b34376acf07e99072d1f8243f0acc52330e/docs/VERSION_HISTORY.md)。

获取和比较历史版本时使用来源仓库：

```bash
git clone --branch h3-prob-v0.5-attention-kernel --single-branch https://github.com/graden11/-.git h3-prob
git -C h3-prob fetch origin tag h3-prob-v0.4-conversion-layout
git -C h3-prob diff h3-prob-v0.4-conversion-layout h3-prob-v0.5-attention-kernel -- compat/ scripts/
```

本PR的获取和安装方式见[完整README](../README.md)，最新启动入口为
`scripts/start-v05-single.sh`。验证摘要与回归命令见[VALIDATION.md](VALIDATION.md)。

默认新内核仍关闭，最新启动器显式开启累积优化；不支持的输入保留语义回退。
切换旧内核不等于切换整个历史版本。新规格首次准备、显存余量、每进程单请求和文本归约波动的限制仍保留。
