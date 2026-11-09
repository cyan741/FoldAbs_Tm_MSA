# Diffusion 分块、并发与缓存容量补充（2026-11-05）

本次按用户要求新增资源测试；未开启联合特征缓存或完整训练。原单编码器重复矩阵继续在 GPU 0 运行，新并发测试使用 GPU 1，chunk 探针使用 GPU 2。各 GPU 独立，但共享主机 CPU/I/O，因此并发实测应使用本次相同运行条件下的基线比较。

## Protenix 原生 chunk 接口

已核对安装的 Protenix 1.0.0：`configs/configs_base.py` 的 `infer_setting.sample_diffusion_chunk_size` 默认 5；`Protenix.sample_diffusion` 把它传给 generator 的 `diffusion_chunk_size`。generator 对 sample 维度分块，每块完整执行所有去噪 steps，再拼接坐标。设置 None 表示所有 samples 一块执行。

同属一个 chunk 不代表相同耗时。批次大小增大仍增加算量和张量大小；当前 confidence 则逐结构循环，与 denoiser chunk 分块不同。

### 新增 chunk 实测

固定同一 431-token 四链输入、S=32、T=20，trunk cycles=4，confidence 设置不变；每档 1 次预热、3 次计时。测量冻结 encoder，不包含任务头和训练。阶段边界 CUDA 同步，报告 mean。

| chunk | chunk 数 | Diffusion 秒 | 冻结 encoder 合计秒 | 整条 encoder peak allocated GiB |
|---|---:|---:|---:|---:|
| 5 | 7 | 2.656 | 5.902 | 5.618 |
| 8 | 4 | 2.223 | 5.474 | 5.618 |
| 16 | 2 | 1.944 | 5.201 | 5.617 |
| 32 | 1 | 1.909 | 5.171 | 5.617 |

confidence 均值约 2.49–2.50 秒，未被此参数加速。chunk=16 相对 5 的 diffusion 时间下降约 26.8%，encoder 总时间下降约 11.9%；chunk=32 相对 5 的 encoder 总时间下降约 12.4%。全流程 allocated 峰值接近，不表示 denoiser 内部张量大小没有变化，因为峰值可能由其他阶段决定。

仅一个长输入、三次重复，尚不是多长度完整训练结论。固定 seed 下，本次重复的 ipTM 仍存在小幅差异，不能声称逐位确定性；改变 chunk 也改变 RNG 消费方式，不保证候选结构逐个相同。没有将正式矩阵的 chunk=5 静默替换。

原始结果：远程 `/data/luyq/tmp_diffusion_20261104/chunk_20261105/result.json`；本地 `/data/luyq/ucloud4090_48g_setup/chunk_results_20261105.json`。

## 可行加速方向与依赖关系

- 同一结构的 confidence 依赖去噪完成后的坐标，不能从时间零点与该结构的 diffusion 并行。不同结构块、不同复合物之间可以设计流水线。
- 当前实现先得到全部坐标，再跑 confidence，尚无现成的两阶段重叠开关。按 chunk 产出坐标、异步运行 confidence、维护 CUDA event/生命周期与 RNG，需要代码改造和正确性验证；单 GPU 还可能因计算资源竞争而没有收益。
- 已实测的低改动方向是增大 denoiser sample chunk；另一个方向是多个冻结 encoder + MPS，保留相同 32×20。
- confidence 的 sample 批处理、混合精度、减少不需要的置信度分支、减少不必要的缓存清理，属于待验证改造。当前 confidence/diffusion FP32 行为不能未经数值验证直接改成 BF16。
- 减少 samples/steps 可能有更大时间收益，但改变特征采样协议，不能当作等价加速。固定样本缓存可以完整跳过冻结 encoder，但任务头仍需重新运行。

## 单卡多 encoder 测试

新增 GPU 1 专用 MPS；D32 32×20、chunk=5、Torch 任务头、activation checkpoint 开启、joint cache 关闭。每卡一个任务头；encoder 为独立 CUDA 进程，以有界 IPC 队列传输一组特征。先测 1、2、4、6、8 个 encoder，每档 12 组/36 条；整卡显存连续 5 个 200ms 采样点超过容量 90% 时停止该档，并不再增加进程数。成功配置中吞吐最高的一档继续 48 组测试。

初步已完成：

| encoder 数 | 36 条计时秒 | 条/秒 | 整个 case 整卡峰值 GiB | 训练平均 GPU 利用率 | 训练采样点 ≥95% |
|---:|---:|---:|---:|---:|---:|
| 1 | 218.612 | 0.16468 | 23.472 | 92.462% | 52.704% |
| 2 | 197.496 | 0.18228 | 34.642 | 98.683% | 97.769% |
| 4 | 未完成有效计时 | — | 44.728 | — | — |

4 encoder 在初始化/预热阶段连续超过 90% 整卡容量保护线（约 43.19 GiB），监督进程以 SIGTERM 停止本 case，记录 `stop_reason=capacity_above_90pct`。这不是已确认 OOM；不能声称 4 encoder 永远不可行，也不能填入吞吐。按既定保护规则未继续 6、8 encoder，随后开始 2 encoder 的 48 组长测。3 encoder 尚未测试，所以 2 只是已成功完成的 1/2 两档中更快的配置，不是已证实的全局最优。

两档输入清单哈希相同。2 encoder 吞吐提高约 10.7%，但不能据此说所有时刻都 ≥95%：两档训练窗口的采样最小值都是 0。利用率是 NVML 活跃时间统计，不等于 GPU 算力达到峰值。

这些独立 encoder 进程有各自 CUDA context/allocator，IPC 还需要保留导出张量；其显存不能用原先单进程端到端的约 13.6 GiB 整卡峰值直接按比例外推。CPU、读取与 GPU 争用也会影响实际收益。

运行入口：远程 `/root/tmp_diffusion_setup/pool_20261105/run_pool_matrix_20261105.py`。状态与原始日志：`/data/luyq/tmp_diffusion_20261104/pool_20261105/`。训练利用率按各 case 的 `start_epoch`/`end_epoch` 精确截取 200ms NVML 采样，区别于整个进程窗口。

历史单进程 D32 repeat1 的整个进程窗口（包含初始化、独立推理、预热）平均利用率为 87.224%，≥95% 的采样点为 49.199%，不能作为纯训练利用率。

## 固定样本缓存容量

对实际固定 manifests 重新核算，保持原生 dtype：s/z BF16，d_geom/PAE/ipTM FP32，asym_id int64；geometry 模式省略不用的 p_dist。不保存 S 份原始坐标或逐结构 PAE。

| 缓存范围 | 复合物数 | 未压缩估计 GiB |
|---|---:|---:|
| 训练正样本 | 4960 | 619.036 |
| 固定验证正负样本 | 7737 | 962.835 |
| 固定测试正负样本 | 1947 | 242.393 |
| 合计 | 14644 | 1824.265（1.782 TiB） |

公式为每条 `768*N² + 776*N + 4` bytes，另有少量序列/指纹/文件元数据。若同时保存 p_dist，需额外约 607 GiB。无损压缩后的全量真实大小尚未实测。核对时本机 /data 约剩 785 GiB，远程系统盘约剩 26 GiB，均不能直接容纳全量未压缩缓存。

可以缓存 diffusion/confidence 的最终聚合输出 d_geom、p_pae、iptm。与 s/z 一起缓存后，命中的输入可跳过 trunk、diffusion 和 confidence；只缓存后三项仍需重新生成 s/z。缓存任务头 logits 或训练中的 conditioned z 不适用于持续更新的任务头。

缓存身份必须包含四链序列与顺序、权重/代码/ESM 版本、cycles、samples、steps、chunk、精度和 RNG 策略。缓存意味着固定一个已生成的特征实现；不能自动等价于每轮重新随机采样，也不能由固定 seed 推断线上逐位一致。

训练中的动态负样本继续在线，训练正样本缓存可省去约三分之一的 encoder 调用；固定验证可省去其全部重复 encoder 调用，但仍有读盘和任务头前向。测试通常仅最终执行一次，优先缓存测试的收益低于反复运行的验证集。此次保持用户要求的缓存暂停状态。

容量清单：本机 `/data/luyq/tmp_diffusion_20261104/cache_capacity_all_20261105/capacity_plan.json`。

## 后续进展

2 encoder 的 48 组长测现已完成，144 条训练计时 780.641 秒、吞吐 0.184464 条/秒，整 case 峰值 44.098 GiB。多长度 chunk=32 对照、官方 fusion 探针和异步实现核查记录于 [多长度与官方加速报告](TMP_DIFFUSION_CHUNK_MULTILENGTH_20261105.md)。固定联合特征缓存继续暂停。
