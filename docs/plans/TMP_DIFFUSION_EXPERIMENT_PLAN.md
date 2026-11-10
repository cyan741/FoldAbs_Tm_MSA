# TMP diffusion 特征实验计划（待用户审计）

日期：2026-11-04。用户已批准前置适配及 A/B/C，并要求评估在 /data/luyq 缓存固定验证输入和训练正样本。完整训练 D 仍待资源测量后的预算审计。

## 1. 目的与特征口径

在既有 Group ranking 任务上比较：

| 编号 | 分类头输入 | diffusion samples × steps | 用途 |
|---|---|---|---|
| B0 | s、z、p_dist | 无 | 同环境重新测量的基线 |
| D32 | s、z、d_geom、p_pae、iptm | 32 × 20 | 主实验 |
| D1 / D4 / D8 | 同 D32 | 1 / 4 / 8 × 20 | 短时资源曲线，不默认完整训练 |

geometry 模式以 concat(d_geom,p_pae) 替代 p_dist 条件输入，并在池化后拼接 32 维 ipTM embedding；不是同时保留 p_dist 的六特征模型。d_geom 与 PAE 各为 [N,N,64]，ipTM 为标量。32 个样本按当前实现平均聚合。训练冻结 trunk、diffusion 和 confidence head，只更新任务分类头。新增特征各自的性能贡献需另做消融，不由此次联合实验推断。

## 2. 固定数据与负采样

原始目录：`/NAS/luyq/TMP_prediction/data/hitph_l4_v1/splits`。

| 文件 | 行数 | SHA256 |
|---|---:|---|
| immrep25_subset_cdr3_cap50_train.csv | 4960 | e6bfce3bb0aa7ff15905c6e8f256f45eb04fcc9a156b719e9b5bf2a8ad94ebef |
| immrep25_subset_cdr3_cap50_val.csv | 2579 | 389bad9faa705167c8caf45684629f83bd7c3fd4a5fa14f21e7fa797562f8edb |
| immrep25_subset_cdr3_cap50_test.csv | 649 | e2bba0737d3d4fe9be67a906a54ed0a075beff02aa4c839d600556af18ef4882 |

以上均为正样本。为训练入口建立独立 splits 目录，分别映射为 train.csv、val.csv、test.csv，避免误读原始目录中同名全量数据。核对并复用原实验的 blacklilst.npy、各 split 的 pep2candidates.npy 及固定评估负样本生成协议，记录其哈希。训练按 epoch 动态采样，每组 1 正 + 2 负；验证和测试负样本固定。B0 与 D32 使用相同 anchor 顺序和每个 epoch 的负样本清单。

启动前检查候选池覆盖率、非法负样本、跨 split 重复以及不足两负样本的 group；记录实际有效 group 数、跳过数和 DDP 尾部丢弃数，不把 4960 自动当成有效训练组数。若全部有效，每 epoch 为 14880 个训练复合物；双卡每次更新 2 组时为 2480 次更新。评估实际条数由固定 manifest 决定。

## 3. 实验前置实现与验证

1. 固定代码 commit、Protenix 权重哈希、环境版本、ESM cache 指纹及硬件信息。当前本机 nvidia-smi 无法连接驱动；目标优先沿用前一会话的双 A100 80GB 环境，实际执行前核验。
2. 现有在线 BCE/Group 入口已经调用 diffusion 特征函数，但不能据此认定 GPU 路径已验证。现有 encoder-pool benchmark 的分类头未启用 geometry，且从旧 checkpoint 加载配置/参数，需要先适配新特征、默认配置、全新初始化和计时逻辑。
3. 为正式 Group 入口增加明确的 head kernel 配置，使 B0、D32 都能使用同一 Torch 分类头；冻结编码器沿用已验证的 cuEquivariance/BF16 路径。复用引用会话的确定性 atom 聚合修复；diffusion 随机数与训练 dropout 分离并记录策略，不承诺未经验证的逐位复现。
4. 运行 geometry、Group、在线入口、特征缓存与预测相关测试。真实四链输入核验代表原子映射、链顺序、PAE 概率归一化、ipTM 范围和有限性；检查冻结模块无梯度、任务头梯度有限且新参数确实更新。
5. 准备一个离线抽取样本验证特征保存及配置指纹；性能归因对照采用纯在线计算。另测固定样本缓存后的实际训练耗时，ESM cache 固定。

## 4. 分阶段 GPU 计划

### A：正确性与可运行性

先单卡单编码器，以 1×2 做接口 smoke，再以 32×20 做真实配置 smoke；分别完成一个 Group 更新及小规模固定验证。补一个 BCE 单步仅验证共享接口，不纳入正式性能比较。覆盖训练集短、中、长及最长输入；检查 NaN、梯度、链映射和 OOM。

### B：同配置资源对照

- 先使用单卡、1 编码器 + 1 Torch 分类头，关闭 activation checkpoint，顺序测试 B0、D1、D4、D8、D32。
- 从 train 的固定负采样清单按 token 长度分层选择 48 组（144 条），包含最长输入；所有配置使用同一清单。每次先用独立的 2 个 group 预热，再从相同初始化开始正式计时；每配置重复 3 次，报告中位数及范围。
- D1/D4/D8 只解释 rollout 资源成本，不替代 D32；32×20 若 OOM，记录失败长度、阶段和峰值，不静默降低 samples/steps。
- 在双卡、每卡 1 编码器 + 1 分类头上重复 B0/D32 对照，固定有效组 batch=2。单卡/双卡吞吐可比较，但更新 batch 的区别须显式注明。

### C：并发配置测试

双卡依次测试每卡 1、2、3 个编码器 + 1 个 Torch 分类头，B0/D32 保持同配置配对。沿用 MPS 设置并记录进程数、队列深度和 IPC 策略。只有前一档通过最长输入且有余量才提升并发。旧会话每卡 3 编码器的结果仅作历史参考。

采用单元素有界队列防止额外特征堆积；显存目标为整卡峰值不超过容量 90%。若关闭重计算不可行，单独增加 B0/D32 都开启重计算的配对配置，不把不同重计算设置的差异归因于 diffusion。若单编码器 D32 仍不可行，先报告，再设计 sample chunking；修改聚合/RNG 后重新验证，不能直接视为原实现等价。

选定配置后，用 96 组（288 条）作长测，必要时延长到至少 5 分钟；保持固定输入顺序，检验显存是否持续增长、吞吐稳定性和多卡一致性。

### D：完整训练及评估

资源测量完成后给出真实单 epoch 和总时长预算，再经用户确认进入完整训练。建议 B0/D32 各自从头训练，主 seed=42，最多 10 epochs；不得从旧 p_dist head/optimizer 恢复 geometry 模型。第一轮为单 seed 比较，不宣称统计显著提升。

固定超参数：Group rank，K=2，margin=1.0，group accumulation=1，双卡有效组 batch=2；AdamW lr=1e-4、weight_decay=0.01、dropout=0.1；trunk cycles=4、任务 Pairformer=4 blocks、pooling=C。ReduceLROnPlateau 按验证 macro pAUROC@0.1 最大化，factor=0.5、patience=2、min_lr=1e-6；early stop patience=5。两组使用相同 kernel、并发数和重计算开关。

每 epoch 固定验证，按验证 macro pAUROC@0.1 选 best，保留每 epoch checkpoint。测试集仅在最终 best 模型上评估，不参与配置选择。输出 AUROC、AUPRC、macro AUROC、macro pAUROC@0.1、Group loss、pairwise accuracy；报告差值与训练曲线。

## 5. 显存与时间测量口径

- 时间：冷启动（模型加载、缓存 staging、初始化）单列；预热后测端到端墙钟，包含数据等待、编码器、diffusion、confidence、分类头反向/更新及通信。CUDA synchronize 只放在必要计时边界，避免逐阶段同步破坏真实并行吞吐。
- 阶段剖析另跑：记录 trunk、diffusion、confidence/聚合、head forward/backward、optimizer、通信和等待时间；异步重叠阶段不直接相加当作端到端耗时。
- 显存：各进程 torch peak allocated/reserved，加整卡 NVML 100–200ms 采样；标明整卡结果是采样峰值。保留初始化和训练阶段峰值；不将多个进程在不同时刻的峰值简单相加。
- 输出每组/每条耗时、总吞吐、每卡峰值、利用率、长度分位数、OOM 长度，以及 D32/B0 的时间比与显存增量。三次独立运行保持硬件和共驻任务条件一致。
- epoch 预算用有效训练复合物数除以实测吞吐，验证以独立推理吞吐估计，再加 checkpoint/I/O；完整运行记录真实 train/val/test 总时间和 GPU-hours，不按 32×20 次数线性臆测。

## 6. 交付与审计边界

新目录分别保存 B0、D32 和资源曲线配置，保留 config、数据指纹、group manifest、逐阶段日志、NVML 曲线、benchmark 汇总及最终模型指标。不得覆盖既有实验输出。

本次建议先批准前置适配及 A/B/C（正确性、显存、时间和并发测量）；拿到实测预算后再启动 D。需用户审计的核心选择：沿用 Group loss；geometry 替换 p_dist；32×20 为主配置；双 A100 80GB 为目标；正式训练从头开始且先单 seed。

## 7. 2026-11-04 已批准后的执行进展与缓存补充

- 本机权限环境更新后 GPU 可见：8×A40，检查时全部有其他任务。原 SSH 别名 Bitahub_A100 连接被拒绝。尚未运行 GPU 实验，目标设备待用户指定。
- 已使用已有 prepare_immrep25_subset_training.py，在 `/data/luyq/tmp_diffusion_20261104/splits` 按 seed=42 重建子集专属候选池、全量已知正样本黑名单和固定评估负样本。不是直接使用全量目录的候选池；原始正样本文件哈希保持一致。train=4960 正例，val=7737 条，test=1947 条。
- 训练候选中有 2 个正例只有 1 个合法负例；全局负例补足协议与 group K=2 协议须分别报告。val 有 48 个、test 有 1 个无候选正例，固定评估的全局 1:2 缺额分配到其他有候选输入，与原实验准备协议一致。
- 缓存预检清单位于 `/data/luyq/tmp_diffusion_20261104/cache_preparation/cache_manifest.csv`，容量报告为同目录 capacity_plan.json。默认先 val 全部正负例，再 train 正例；test 仅最终评估一次，不默认提前缓存。
- 共 12697 条。假设 s/z 为 BF16、PAE/geometry 为 FP32，移除 geometry 分支不使用的 p_dist 后，未压缩估计 val=1033836713132 bytes，train=664685360096 bytes，合计约 1582 GiB。GPU 实测输出 dtype 可能改变估计，尚未测得真实压缩率。
- `/data` 检查时约 820 GiB 空闲。缓存默认上限 500 GiB，并保留至少 100 GiB 空闲；容量不足时安全停止预生成，训练缺失项仍在线计算。上限是防止写满磁盘的保护值，不代表全量缓存已可容纳。
- 实现以 gzip 无损压缩保存原生 tensor dtype，geometry 分支省略未使用 p_dist；不会自动使用 FP16/BF16 量化 PAE。若全量仍放不下，需额外空间或采用部分固定缓存，不能将部分覆盖称为全量缓存。
- 缓存身份包括有序四链序列、权重/资产指纹、源码指纹、ESM spec、推理配置、samples/steps、固定 seed=42、硬件/软件信息。仅保存冻结特征，不保存 head logits。改变 diffusion seed 或重新采样策略必须使用不同缓存身份。
- 新入口 `scripts/prepare_tmp_joint_cache.py` 支持 `--plan-only`、`--limit`、可续建和容量停止。在线入口通过 `--joint-cache-dir` 启用，默认 read，`--joint-cache-mode readwrite` 允许补齐固定样本；动态训练负样本不落盘。
- 在线 BCE/Group 已增加 `--head-kernel torch`。多编码器 benchmark 已接入 geometry、新 head 初始化和配置记录；该 benchmark 强制关闭 joint cache 以测纯在线资源，GPU 正确性仍待验证。
- 已通过 57 项 CPU 回归测试（缓存、geometry、Group、在线入口、抽取 resume、预测）。当前没有 GPU 峰值、吞吐、压缩率或性能提升结论。

GPU 可用后先执行 `--limit 6` 缓存 pilot（覆盖长短输入需固定清单），核验在线/读缓存特征与 head 结果一致，测保存/解压时间及压缩率，再决定容量覆盖范围。缓存收益分别报告：一次性构建成本、每 epoch 在线负样本时间、固定特征读盘时间、head 时间，以及含预生成成本的累计总耗时。
