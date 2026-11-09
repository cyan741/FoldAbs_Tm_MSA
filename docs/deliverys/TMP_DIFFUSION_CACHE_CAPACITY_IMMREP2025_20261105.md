# 固定子集与完整 IMMREP2025 缓存容量核算

本次仅做 CPU 清单与长度核算，没有启动 GPU 特征提取或建立联合特征缓存。

## 口径

缓存 s `[N,384]` BF16、z `[N,N,128]` BF16、d_geom/p_PAE 各 `[N,N,64]` FP32、ipTM 标量 FP32、asym_id `[N]` int64。当前 geometry 模式省略不使用的 p_dist。

每条未压缩张量有效载荷为 `768*N*N + 776*N + 4` bytes。仅缓存 d_geom/p_PAE/ipTM 为 `512*N*N + 4` bytes，但这样仍要在线生成 s/z。以下均不是实际 gzip 文件大小，另有少量文件元数据；gzip 无损压缩收益尚未全量测量。GiB=2^30 bytes，TiB=2^40 bytes。

不保存所有 sample 的原始坐标或逐 sample PAE；保存最终聚合结果，故固定 N 下容量不随 samples=1/4/32 成倍增加。不同 samples/steps/chunk 的缓存内容和身份仍不同。

## 当前训练实验的固定缓存

| 范围 | 条数 | 全特征 GiB | 仅 d_geom/p_PAE/ipTM GiB |
|---|---:|---:|---:|
| train 正例 | 4960 | 619.036 | 411.694 |
| val 固定正负例 | 7737 | 962.835 | 640.337 |
| test 固定正负例 | 1947 | 242.393 | 161.204 |
| 合计 | 14644 | 1824.265（1.782 TiB） | 1213.236 |

按有序四链序列去重后仍为 14644 条。当前固定 val/test 是原始正例加两倍数量固定负例；不是每轮重新抽样。

原始 `/NAS/luyq/TMP_prediction/data/hitph_l4_v1/splits/immrep25_subset_cdr3_cap50_{train,val,test}.csv` 均只有正例。若只缓存这些原始 CSV：train 4960/619.036 GiB，val 2579/320.850 GiB，test 649/80.806 GiB，共 8188/1020.692 GiB（0.997 TiB）。这个范围不能覆盖当前完整验证/测试的负例。

## 完整 IMMREP2025 TSV

来源：`/NAS/luyq/TMP_prediction/immrep2025_dataset.tsv`。
SHA256：`3b08910bb294287c4904fadad811fa809d1e0f73574750cdd8a19c63758c14c1`。

共 8938 条，905 正例、8033 负例；四链输入去重后仍 8938 条。使用文件内 `tcra_trimmed + tcrb_trimmed + peptide + hla_trimmed`，总长度 402–420。TSV 的 `tcra_v/tcrb_v` 是基因名称，不是应送入 encoder 的序列。

| TSV split | 条数 | 全特征 GiB |
|---|---:|---:|
| private | 7344 | 887.584 |
| public | 175 | 21.212 |
| exclude | 1419 | 171.679 |
| private + public | 7519 | 908.796（0.887 TiB） |
| 整个文件，含 exclude | 8938 | 1080.474（1.055 TiB） |

以上 split 按文件标签列出，不自行认定 exclude 应纳入评估。TSV 已含固定负例，不再额外生成两倍负例。整个文件仅存 d_geom/p_PAE/ipTM 需 718.548 GiB。

HLA 预处理必须固定：TSV `hla_trimmed` 为 175 aa，当前训练的 HLA clip 为 182 aa。若保留 TSV 的 TCR trimmed、将 HLA 按等位基因映射到当前训练的 182-aa clip，全部 8938 条变为 409–427 tokens，需 **1117.581 GiB（1.091 TiB）**。两种结果不能混用同一缓存。这里两种 HLA 对应的当前参考 clip 均唯一。

若误用 TSV 完整 `hla_sequence`（362/365 aa），全部文件则需 2298.415 GiB（2.245 TiB）；这也是输入协议的变化，不能仅为了容量任意切换。

当前 TSV 尚未转换为现有缓存入口所需 manifest；正式预计算还需适配字段、固定评估负例的可缓存标识和 ESM 输入资产。本次没有生成这些特征。

## Diffusion 结果是否每轮变化

当前 `OnlineFeatures` 将 encoder 设为 eval 并冻结全部参数；每个输入的推理在独立 RNG scope 中重置 CPU/CUDA seed=42，不包含 epoch。特征构造也固定随机种子。因此固定输入的 trunk/diffusion/confidence **不会按 epoch 主动更新权重或主动更换采样种子**，适合预计算复用。

但此前实测同配置重复推理仍有小幅数值差异，固定 seed 不保证 CUDA 运算逐位确定。离线缓存固定一次生成的特征实现，避免重复计算和该类波动，不声称与每次在线结果逐位相等。

训练中每轮变化的是动态负例的四链组合，以及训练任务头的参数。新的负例组合需要自己的完整联合特征，不能复用对应正例特征；任务头 logits、训练中 conditioned z 也不能作为跨 epoch 固定缓存。若未来解冻 encoder、每轮主动重采 diffusion seed、改变序列预处理/权重/steps/samples/chunk/精度等，需重新定义或重建缓存。

将 s/z 与最终 d_geom/p_PAE/ipTM 一并缓存，可跳过整个冻结 encoder，仅运行训练任务头与读盘。训练正例缓存省去当前约三分之一的训练 encoder 调用；固定验证测试缓存省去其重复 encoder 调用。

精确字节数、长度范围、逐 split 与四链去重统计：`/data/luyq/tmp_diffusion_20261104/cache_capacity_immrep2025_20261105/capacity.json`。
