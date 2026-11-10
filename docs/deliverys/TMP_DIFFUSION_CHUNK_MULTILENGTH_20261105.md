# Diffusion 多长度 chunk 验证与官方加速接口核查

日期：2026-11-05。继续使用 UCloud 4090-48G、Protenix 1.0.0、Mini-ESM v0.5.0 权重和原实验数据；固定联合特征缓存保持关闭。

## 实验协议

- 实验脚本：`scripts/benchmark_diffusion_chunks.py`。
- 从实际 train/val/test 清单的不同总 token 长度中等间隔选取 6 档，每档选一个真实四链复合物，包含最短与最长输入。实际范围为 405–433 tokens；不人为拼接更长序列。因此结果只覆盖当前数据集的长度范围。
- GPU 2：chunk=5 对照 chunk=32，固定 samples=32、steps=20、cycles=4。相邻长度交替配置顺序。每档独立预热一次，再计时三次。
- GPU 3：最短与最长输入，chunk=32，分别运行官方 `enable_efficient_fusion=False/True`。同卡比较，不使用 GPU 2 的数字作为 fusion 对照。
- 冻结 encoder 推理计时包含 trunk、diffusion、confidence、特征聚合；不含 CPU 特征构造、模型加载、任务头前反向或优化器更新。阶段边界 CUDA 同步。这是延迟探针，不是异步训练吞吐测量。
- 验证特征形状、四链 token 顺序、有限值、geometry/PAE 概率非负及归一化、ipTM 范围。通过这些检查不代表模型准确率等价；本轮不读取测试集标签来调参或计算预测指标。
- 实际运行开关：shared-vars cache=True、TF32=True、triangle attention/multiplicative=cuEquivariance。diffusion/confidence 沿用短输入默认 FP32。
- GPU 0 原实验独立运行，主机 CPU/I/O 共享。生产训练参数没有替换；联合特征缓存没有启动。

远程原始结果位于 `/data/luyq/tmp_diffusion_20261104/chunk_lengths_20261105/` 与 `fusion_probe_20261105/{off,on}/`。包含选择清单、计时、峰值 allocated/reserved、验证结果及错误状态。

## 官方实现核查

核查当前安装源码，并于本日查看官方仓库 main、推理文档和维护者答复；没有升级远程环境。

| 方法 | 官方是否提供 | 本项目现状及含义 |
|---|---|---|
| diffusion sample chunk | 是，`infer_setting.sample_diffusion_chunk_size` | 本轮验证 32；它不控制 confidence 的 sample 循环 |
| diffusion shared-vars cache | 是，`enable_cache` / `enable_diffusion_shared_vars_cache` | 已开启；单次推理中复用与去噪步无关的变量，占显存，不是磁盘固定特征缓存 |
| diffusion kernel fusion | 是，`enable_fusion` / `enable_efficient_fusion` | 原代码关闭，本轮独立探针验证；不会直接加速 confidence |
| TF32 | 是，`enable_tf32` | 已开启，不是尚未利用的新收益 |
| cuEquivariance triangle kernels | 是 | 冻结 encoder 已使用 |
| diffusion/confidence AMP | 是，按 token 数动态配置 | 短输入优先 FP32；强行 BF16 需额外精度验证，不是当前默认等价方案 |
| confidence 沿 sample 维度批处理 | 当前检查的 forward 仍逐结构循环 | 没有发现与 diffusion chunk 对应的原生批处理开关 |
| diffusion 与 confidence 异步流水线 | 本次核查的官方路径未提供 | 官方主调用先取得全部坐标，再调用 confidence；不能只设置一个参数实现重叠 |
| 多个独立复合物单卡 batch>1 | 维护者在 issue #279 中说明不支持 | 不应与同一复合物的 N_sample 混淆；现有多进程 MPS 是独立的执行方案 |

依据：

- [官方发布说明：共享变量复用、fusion、TF32](https://github.com/bytedance/Protenix#-latest-updates)
- [官方 CLI 参数与 runner 配置](https://github.com/bytedance/Protenix/blob/main/runner/batch_inference.py)
- [官方 generator 的 diffusion 分块循环](https://github.com/bytedance/Protenix/blob/main/protenix/model/generator.py)
- [官方主推理的 diffusion → confidence 调用关系](https://github.com/bytedance/Protenix/blob/main/protenix/model/protenix.py)
- [官方 confidence 的逐 sample 循环](https://github.com/bytedance/Protenix/blob/main/protenix/model/modules/confidence.py)
- [官方推理精度说明](https://github.com/bytedance/Protenix/blob/main/docs/training_inference_instructions.md)
- [维护者关于独立复合物 batch>1 的答复](https://github.com/bytedance/Protenix/issues/279)

## 可进一步实现的方向及边界

1. **Confidence 小批量执行**：复用同一复合物的 trunk 特征，把 2/4 个结构组成 batch；必须核查所有层的 batch 维度、cuEquivariance 支持和显存，并在相同坐标上比较 PAE/ipTM，隔离 diffusion 随机差异。这是自定义改造，不是已验证的官方功能。
2. **Confidence 输出流式聚合**：当前一次保存所有 sample 的 PAE/PDE 等张量，而任务只需要平均 PAE、平均 ipTM。逐块累积可以降低峰值，可能为并发留出空间；必须保持“每个结构 softmax 后求平均”和“每个结构算 ipTM 后求平均”，不能把 logits 先平均。降低内存不保证降低时间。
3. **跨复合物/结构块流水线**：已完成坐标的块运行 confidence，其他块继续 diffusion。需 chunk 产出接口、CUDA events、张量生命周期和随机数策略处理。chunk=32、samples=32 只有一块，同一复合物没有块间流水线空间；减小 chunk 又会牺牲本轮的 diffusion 批处理收益。
4. **跨 GPU 分阶段**：可以隔离资源竞争，但增加 s/z 传输和调度开销。应与相同 GPU 数的完整 encoder 副本并行比较，不能把增加 GPU 带来的收益算作算法加速。
5. **降低 steps/samples**：官方 Mini 默认少步采样是另一种速度方案，但当前 32×20 有明确实验依据，本轮保持不变。此方向会改变特征采样协议，需要单独实验。

以上自定义方法尚未实现或声称获得加速。当前优先完成已存在的官方开关对照，再决定是否值得改造 confidence。

## 上轮并发长测补充

2 encoder、48 组/144 条已完成：训练计时 780.641 秒，吞吐 0.184464 条/秒；整 case 峰值 44.098 GiB。训练窗口 200ms 采样平均利用率 99.502%，98.025% 的采样点 ≥95%，最低 70%。因此仍不能称“全程 ≥95%”。显存峰值已超过总容量的 90%，虽然没有持续触发保护，不宜按短测峰值估计长期余量。

这组长测与上一轮 12 组输入不同，只证明该配置完成了较长运行；没有相同 48 组的 1 encoder 配对基线，不能由此增加新的加速百分比结论。

## 官方 fusion 开关实测结果

同一 GPU 3、相同最短/最长输入、chunk=32、32×20；每档剔除一次预热，统计三次。

| tokens | fusion 关闭 diffusion 秒 | fusion 开启 diffusion 秒 | 关闭 encoder 秒 | 开启 encoder 秒 | encoder 时间下降 |
|---:|---:|---:|---:|---:|---:|
| 405 | 1.7110 | 1.6986 | 4.4861 | 4.4800 | 0.14% |
| 433 | 1.8975 | 1.8982 | 5.1195 | 5.1234 | -0.08% |

本次未测出稳定的端到端收益，保留 fusion=False。两档特征检查均通过；峰值 allocated 分别约 5.024/5.666 GiB，开关前后基本相同。ipTM 重复值有小幅差异，不能推断逐位一致或准确率等价。这里只测试两个复合物，不否定 fusion 在其他模型、长度、硬件上的价值。

## 多长度 chunk 对照结果

所有 12 档均完成，每档 1 次预热和 3 次计时，共 48 次推理，特征检查全部通过。

| tokens | chunk=5 diffusion 秒 | chunk=32 diffusion 秒 | chunk=5 encoder 秒 | chunk=32 encoder 秒 | encoder 时间下降 | chunk=32 peak allocated GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 405 | 2.540 | 1.725 | 5.340 | 4.530 | 15.17% | 5.024 |
| 410 | 2.575 | 1.753 | 5.445 | 4.618 | 15.19% | 5.138 |
| 415 | 2.608 | 1.783 | 5.575 | 4.754 | 14.73% | 5.248 |
| 421 | 2.637 | 1.808 | 5.689 | 4.863 | 14.52% | 5.381 |
| 426 | 2.650 | 1.876 | 5.778 | 5.006 | 13.37% | 5.496 |
| 433 | 2.708 | 1.912 | 5.970 | 5.171 | 13.38% | 5.666 |

按本次六个输入等权汇总，encoder 时间下降 14.37%，diffusion 时间下降 30.92%。这不是按全数据集长度分布加权的 epoch 估计。confidence 未获得对应加速。

chunk=32 在本轮每个长度均更快，且未 OOM；推荐作为下一轮训练吞吐验证的候选。全 encoder 显存峰值相近不代表 denoiser 内部没有增加显存。每个长度仅一个复合物、三次重复，不能推断精度等价、长序列安全性或整轮训练收益；原始逐次数字保存在 result.json，统计在 summary.json。
