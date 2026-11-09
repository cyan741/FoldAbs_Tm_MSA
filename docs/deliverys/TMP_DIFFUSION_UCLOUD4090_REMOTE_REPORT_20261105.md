# TMP diffusion：UCloud 4090 远程执行与资源测试报告

报告日期：2026-11-05。结果快照时间：**2026-11-05 00:56:55，Asia/Shanghai（北京时间）**。

**最新追加核查：2026-11-05 01:25:06（北京时间），见第 9 节。前八节保留原快照；D32 第一轮长测现已完成。**

本报告对应 `docs/plans/TMP_DIFFUSION_EXPERIMENT_PLAN.md`，记录本次迁移后的实际执行结果，不将计划项、运行中的实验或历史 A100 结果记为已完成。远程日志采用 UTC，文内完成时间已转换为北京时间。

## 1. 当前结论与完成范围

- **已完成**：SSH 免密连接、实验资源迁移与当前源文件校验、环境适配、diffusion 原子聚合修复、GPU 推理/训练正确性检查。
- **已完成**：B0 与 D32 的配对短测；B0、D1、D4、D8 各自第一轮 48 组、144 条复合物的正式资源测量。
- **运行中**：D32 第一轮 48 组资源测试。单卡矩阵共计划 5 个配置 × 3 次重复；快照时完成 **4/15 个长测**，不含正确性测试与 pilot。
- **未开始**：多 GPU／MPS 并发实验 C；完整训练 D。完整训练仍需资源预算审计，不因资源测试成功而自动启动。
- **缓存状态**：joint feature cache 构建暂停，当前测试不读写 joint cache；继续读取已存在的 ESM 链级缓存，并允许将这些文件暂存到本地磁盘。这不等于重新执行 ESM 模型或生成联合特征缓存。

本次报告整理未停止、重启或修改正在运行的资源矩阵。

### 已完成实验时间线

| 工作 | 完成时间（北京时间） | 结果 |
|---|---|---|
| 修复后 GPU 正确性测试序列 | 2026-11-05 00:21:23 | B0、1×2、32×20 训练接口及固定验证检查通过 |
| B0 配对 pilot | 2026-11-05 00:22:34 | 2 组计时段完成 |
| D32 配对 pilot | 2026-11-05 00:25:02 | 2 组计时段完成，配对门禁通过 |
| B0 repeat 1 | 2026-11-05 00:29:38 | 48 组／144 条完成 |
| D1 repeat 1 | 2026-11-05 00:35:33 | 48 组／144 条完成 |
| D4 repeat 1 | 2026-11-05 00:42:21 | 48 组／144 条完成 |
| D8 repeat 1 | 2026-11-05 00:51:20 | 48 组／144 条完成 |
| D32 repeat 1 | 2026-11-05 00:51:20 开始 | 快照时仍在运行，不填最终耗时或峰值 |

## 2. 远程连接、环境与资源迁移

### 2.1 连接与硬件

已经配置 `ucloud4090-48G` SSH 别名，并验证密钥认证可以在 `BatchMode=yes` 下连接，不再需要交互输入密码。本报告不记录密码或私钥内容。

远程实际设备为 **4 张 NVIDIA GeForce RTX 4090，每张报告 49140 MiB 显存**，驱动版本 610.57.04。目前矩阵固定使用 `CUDA_VISIBLE_DEVICES=0`，不是四卡训练。

环境激活入口：`/root/tmp_diffusion_setup/activate.sh`。

| 组件 | 实际版本 |
|---|---|
| Python | 3.11.16 |
| PyTorch | 2.7.1+cu118 |
| PyTorch CUDA runtime | 11.8 |
| Protenix | 1.0.0 |
| Triton | 3.3.1 |
| cuEquivariance / Torch adapter | 0.5.1 |

Python 路径：`/NAS/luyq/miniconda3/envs/foldtmp/bin/python`。环境版本、代码基准 commit、源码快照及关键文件 SHA256 已留档；工作区存在未提交适配，因此不能仅凭基准 commit 重建本次执行状态，还需对应源码快照和哈希。

### 2.2 已迁移并核对的资源

- 当前实验代码、训练/验证/测试 splits 与采样相关资源已就绪。
- ESM 缓存共 **24,673 个文件、12,845,294,509 字节**；对照当前本机源文件的校验结果为 `errors: []`。
- 五项 Protenix 资源的校验清单已留档，实验可从缓存资产启动。
- 实验 splits 独立放在 `/data/luyq/tmp_diffusion_20261104/splits`，避免误读原目录的其他同名数据集。

**可比性限制**：当前 ESM 文件与历史 A100 SHA 清单存在 **13,134 个差异文件**。本次迁移通过的是“与当前源文件一致”的核验，不代表与历史 A100 实验输入逐位相同。本报告只将当前同环境、同输入清单的配置作为配对比较。

## 3. 已完成的适配、故障修复与正确性验证

### 3.1 保留的失败记录与处理

1. **关闭 activation checkpoint 的 B0 训练发生 OOM**：首次训练预热组中，PyTorch 已分配显存约 45.58 GiB，另有约 1.31 GiB reserved-but-unused；同配置推理可以通过。失败记录保留，未覆盖。
2. **diffusion 原子聚合维度不兼容**：旧实现只接受 `[atoms, channels]`，diffusion 带有额外 sample 维度。已将稳定聚合扩展为 `[..., atoms, channels]`，沿原子轴执行 FP32 分段平均后转回原 dtype；保留共享的 atom-to-token 排序映射，不减少 samples、steps，也不修改 RNG 协议。
3. **早期计时混入每组 DataLoader 重建**：新增 `persistent_loader_v3` 协议，每个阶段复用同一个预取迭代器，避免每个 group 重复启动 worker。该改动与模型、samples、steps 的变化分开记录。

当前资源对照统一开启**任务分类头 activation checkpoint**，不是训练 Protenix，也不是生成训练权重 checkpoint 文件。

### 3.2 正确性验证结果

修复后的 `d1s2_inference`、`d32s20_inference` 已完成。以下三项均完成两个独立 warmup groups、四个 measured groups，以及 BCE 接口更新与六条固定验证记录检查：

| 配置 | Group 训练 | BCE 接口检查 | 固定验证记录 | 状态 |
|---|---|---|---:|---|
| B0 + activation checkpoint | 通过 | 通过 | 6 | complete |
| diffusion 1×2 + activation checkpoint | 通过 | 通过 | 6 | complete |
| diffusion 32×20 + activation checkpoint | 通过 | 通过 | 6 | complete |

检查覆盖四链顺序、张量形状、有限值、geometry/PAE 概率、ipTM、被监测任务头参数的更新，以及冻结 encoder 没有梯度。固定验证记录包含正负样本与长短输入，最长 433 tokens。

**六条验证只是接口/数值检查，不是完整验证集评估，也不能证明泛化性能提升。** BCE 是独立 smoke check，正式资源矩阵使用 Group ranking loss。

相关回归测试已有 **75 passed** 的日志记录，14 条 warning；该数字来自已有测试执行，本次只整理报告，没有重新启动 GPU 测试。

## 4. 当前数据输入、特征与输出流程

### 4.1 数据与一次更新的单位

训练集有 4960 个正样本 anchor，训练按 epoch 动态生成 peptide mismatch 负样本。当前采样审计结果：

| 项目 | 实际数量 |
|---|---:|
| 有效训练 groups | 4960 |
| 有 2 个负样本的 groups | 4958 |
| 仅有 1 个合法负样本的 groups | 2 |
| 跳过的 anchors | 0 |
| 负样本总数 | 9918 |
| 该采样清单的训练复合物总数 | **14878** |
| 固定验证复合物 | 7737 |
| 固定测试复合物 | 1947 |

因此不能将训练规模直接写为 `4960 × 3 = 14880`。本次各个 48 组计时清单均为完整三样本组，所以每轮实测确实为 144 条。测试集没有用于调参。

### 4.2 在线执行路径

```text
CSV / 采样清单
  → 一组：相同 TCRα、TCRβ、HLA；1 条正 peptide + 2 条负 peptide
  → 逐条组装四链，顺序固定为 TCRα / TCRβ / peptide / HLA
  → 读取已有 ESM2 3B 链级 embedding：[L_chain, 2560]
  → CPU token/atom 特征、掩码、参考坐标与链标识
  → DataLoader(batch_size=1, worker=1, prefetch_factor=2)
  → 冻结 Protenix：每条复合物执行 trunk（4 recycling cycles）
      B0：s、z、p_dist
      D*：复用 trunk，采样 S 个结构 → confidence → 聚合 geometry/PAE/ipTM
  → 可训练任务头：pair conditioning → 4 个 Pairformer blocks → pooling C
  → 每条复合物产生 1 个 logit
  → 同组 logits 汇总 → Group ranking loss
  → 1 次 backward → 1 次 AdamW step → 清理引用和梯度
  → 下一组
```

不执行在线 ESM 模型推理、MSA 搜索或模板检索。示例输入 405 tokens，四链长度为 `[104, 110, 9, 182]`；训练最长输入 431 tokens。

### 4.3 特征接口与精度

| 张量 | 形状 | 当前接口 dtype / 用途 |
|---|---|---|
| `s` | `[N, 384]` | BF16，单 token 表征 |
| `z` | `[N, N, 128]` | BF16，pair 表征 |
| `p_dist` | `[N, N, 64]` | FP32，B0 的 pair 条件输入 |
| diffusion coordinates | `[S, N_atom, 3]` | 中间结构结果，不作为最终训练样本数 |
| `d_geom` | `[N, N, 64]` | FP32，对 S 个结构的距离直方图做平均 |
| `p_pae` | `[N, N, 64]` | FP32，先对每个结构 PAE logits 做 softmax，再平均概率 |
| `iptm` | 标量 | FP32，对每个结构的 ipTM 求平均 |

Geometry 模式使用 `concat(d_geom, p_pae)` **替代** `p_dist` 条件输入，并在池化后增加 32 维 ipTM embedding。四个 `s` 池化项与五个 `z` 界面池化项组成 2176 维向量，geometry 模式为 2208 维；不是同时把 `p_dist` 加入条件的六特征模型。

当前 provider 仍计算并返回 `p_dist`，但 geometry 任务头不使用它；因此这部分计算和返回张量尚未省掉。

冻结 encoder 使用 `eval()`、`requires_grad_(False)` 与 `no_grad()`。Trunk 的 `s/z` 和任务头使用 BF16；**不能将整条管线称为全 BF16**：当前短输入触发上游 `skip_amp.sample_diffusion=True`、`skip_amp.confidence_head=True`，diffusion 与 confidence 按该实现走 FP32／关闭 AMP 路径。

### 4.4 Loss、反向与释放

本次正式测量采用：

```text
loss = mean(softplus(1.0 + negative_logit - positive_logit))
```

三条复合物分别前向，随后**一组只做一次共同反向和 AdamW 更新**。只更新任务头，不反向穿过 trunk、diffusion 或 confidence。

每条前向后调用 `del values, batch` 只是去掉这些 Python 引用；任务头反向需要的张量仍由计算图持有，不能理解为“该样本显存已经全部释放”。同组第一条样本需要等待后面的负样本前向和组级 backward 才结束其训练依赖。组更新后执行 `del logits, loss` 和 `optimizer.zero_grad(set_to_none=True)`；模型及优化器状态继续常驻。

本次输出为 `result.json`、GPU 采样 CSV、运行日志及源码/环境证据，不交付正式训练权重，也不保存 joint feature cache 或完整结构坐标文件作为训练成果。

## 5. 耗时：完整组更新与单条均摊必须分开

### 5.1 当前正式测量口径

以下使用 `persistent_loader_v3`，单 GPU、单冻结 encoder、Torch 任务头、activation checkpoint 开启、joint cache 关闭。各配置使用相同 48 组输入清单，预热使用两个独立 groups；预热后重置任务头、优化器和 RNG。

表中训练 wall time 来自 `training_measured_wall_seconds`，包含 measured loop 的输入等待、encoder、任务头前向、backward/update、检查、清理调用和逐组 JSON 写入；不包含进程初始化、独立推理阶段、预热和完整验证。计时段会在组更新后同步 CUDA，但没有单独测量清理后的显存回落。

| 配置 | 已完成重复数 | 计时 groups / 复合物 | 训练 wall time（秒） | 秒 / group 更新 | 秒 / 复合物（均摊） |
|---|---:|---:|---:|---:|---:|
| B0 | 1 / 3 | 48 / 144 | 172.164 | 3.587 | **1.196** |
| D1：1×20 | 1 / 3 | 48 / 144 | 228.556 | 4.762 | **1.587** |
| D4：4×20 | 1 / 3 | 48 / 144 | 269.582 | 5.616 | **1.872** |
| D8：8×20 | 1 / 3 | 48 / 144 | 358.140 | 7.461 | **2.487** |
| D32：32×20 | 0 / 3 | 第一轮运行中 | 不填未完成结果 | — | — |

已完成四个长测的输入清单哈希一致：

```text
fc5f2cd9fadce2fac982a7f1526a099f84a91d9ea69670785afbabcd7d569973
```

这些是第一轮实测，不是三轮中位数；尚不能给出跨重复波动或完整 epoch 实测时间。

### 5.2 已完成的 B0 / D32 配对 pilot

| 配置 | 计时 groups / 复合物 | 完整训练循环（秒） | 秒 / group | 秒 / 复合物（均摊） |
|---|---:|---:|---:|---:|
| B0 pilot | 2 / 6 | 7.061 | 3.530 | 1.177 |
| D32 pilot | 2 / 6 | 36.274 | 18.137 | **6.046** |

两个 pilot 使用相同输入清单，哈希为 `d15ba44ad160e106cc5dc20d087d11df5b0d125fbf3596d48abe17869a6f08a1`。D32 的 6.046 秒只能标为短测的“单条均摊训练成本”，不能冒充 48 组长测结果，也不能直接与另一长度分布的长测混合计算严格加速比。

**对“一条样本从输入到前向、后向、释放需要多久”的回答**：当前程序的独立更新单位是 group，不存在每条样本单独 backward/update 的测量。上表的单条时间是组循环耗时除以该组样本数，不是独立样本延迟。现有计时包含清理调用，但没有单独的 `del`、梯度清理耗时或释放后 live-memory 快照，不能声称已测出完整 GPU 释放的毫秒数。

作为独立前向参考，D32 pilot 中两条 measured inference 记录如下，均不含反向：

| 输入长度 | 输入等待 + encoder + 任务头前向（秒） | encoder（秒） | 任务头前向（秒） |
|---|---:|---:|---:|
| 405 tokens | 5.406 | 5.275 | 0.112 |
| 431 tokens | 5.944 | 5.796 | 0.131 |

### 5.3 同步阶段 profiling：用于归因，不混入正式吞吐

下面来自独立开启 `TMP_PROFILE_STAGES=1` 的正确性阶段，四个 measured groups、12 条复合物。阶段边界同步会影响执行重叠，所以它与 v3 正式 wall time 是不同统计口径。

| D32 阶段 | 每条复合物均值（秒） | 说明 |
|---|---:|---|
| Trunk，含 4 次 recycling | 0.581 | B0 对应值同样约 0.581 |
| Diffusion rollout，32×20 | 2.584 | 结构采样 |
| Confidence head | 2.262 | 逐结构置信度推理 |
| Encoder 总计 | 5.538 | 包含以上阶段及其他未独立计时工作，不与以上三项重复相加 |
| 任务头 forward | 0.120 | 每条一次 |
| backward + optimizer | 0.355（均摊） | 实际为每组一次，1.065 秒 / group |

D32 主要新增时间位于 diffusion 与 confidence，不是重新运行 32 次完整 trunk。Encoder 总计与三个具名阶段之和的差约 0.111 秒／条，是未进一步拆分的其他 encoder 工作，不能全部归因于某一种算子。

v3 pilot 的主线程数据等待约 0.061 秒／组，只代表预取后的可见等待，不代表完整 CPU featurization 成本。初始化另需约 19 秒／进程，首轮 worker 启动也属于冷启动；不能和稳态训练耗时混为一谈。

早期 v2 曾出现 B0 约 17 秒／组、D32 约 32 秒／组的结果，其中含每组重建 loader 的开销。这些旧数值仍保留作诊断，不作为当前稳态吞吐，变化也不能归因于减少 diffusion 样本。

## 6. 显存分配、占用与生命周期

### 6.1 已完成测量的峰值

单位统一为 GiB（MiB / 1024）。PyTorch 列取 measured training 记录中的峰值；整卡列来自该实验进程运行期间的 200 ms GPU 采样，可能包含初始化、推理和预热，不能保证捕获所有瞬时峰值。三列不是同一时刻的分解，**不能相加**。

| 配置 / 证据范围 | PyTorch peak allocated | PyTorch peak reserved | 整卡采样峰值 |
|---|---:|---:|---:|
| B0，48 组 repeat 1 | 9.827 | 13.061 | 13.543 |
| D1，48 组 repeat 1 | 10.033 | 14.311 | 14.795 |
| D4，48 组 repeat 1 | 10.032 | 14.271 | 14.756 |
| D8，48 组 repeat 1 | 10.029 | 14.371 | 14.855 |
| B0，2 组配对 pilot | 9.827 | 13.061 | 13.543 |
| D32，2 组配对 pilot | 10.027 | 13.330 | 13.814 |

`allocated` 表示张量活跃分配，`reserved` 还包括 PyTorch 缓存分配器保留的可复用块，整卡采样还包含 CUDA 上下文等开销。不能把 reserved 全部解释为正在使用的模型张量。

D32 pilot 的 reserved 小于某些 D1/D4/D8 长测，不代表 samples 增多会降低显存需求：长度覆盖、运行历史、allocator 缓存行为和采样窗口不同，且 D32 长测未结束。

### 6.2 一组训练中的显存去向

| 生命周期位置 | 主要分配 / 保留内容 | 现有证据边界 |
|---|---|---|
| 初始化 | 冻结模型、任务头及初始化临时分配 | 初始化记录的 allocated 峰值约 1066 MiB、reserved 峰值 1088 MiB；不是稳态 idle 基线 |
| 单条 encoder | ESM/atom 输入、trunk 中间结果、输出特征；D* 另有结构和 confidence 临时张量 | encoder 冻结，不保留其训练反向图 |
| 同组逐条任务头 forward | 条件投影、Pairformer 激活与多个样本待反向的图 | 删除 provider 返回变量，不会删除仍被任务头图引用的张量 |
| group backward / update | 重计算的 block 激活、梯度、AdamW 状态与临时工作区 | 当前使用 activation checkpoint；没有逐算子显存归因快照 |
| group cleanup | 释放不再引用的图，梯度设为 `None`；模型、优化器状态和缓存块继续存在 | 未独立记录释放后的 allocated 基线，整卡占用不要求降回零 |

OOM 与开启 checkpoint 后完成训练的对照支持：**任务头激活及同组三条图的保留是当前显存压力的重要来源，而不是对 32 个结构做 diffusion 反向**。这不是各模块占用比例的精确测量；目前无法给出“权重、优化器、激活各占多少 GiB”的完整饼图。

另需区分磁盘缓存与显存分配器：上游 Protenix confidence 在 eval 路径中实际调用了 `torch.cuda.empty_cache()`，因此不能宣称本流程“从不清理 CUDA cache”。该调用不能释放仍在被任务头图引用的活跃张量，也不等于构建或暂停 joint feature cache。

### 6.3 按张量形状计算的容量参考，不是分配实测

以训练长输入 `N=431` 为例，不计对象、allocator 或临时工作区开销：

| 张量 | 静态字节量换算 |
|---|---:|
| `s [431,384]`，BF16 | 约 0.316 MiB |
| `z [431,431,128]`，BF16 | 约 45.352 MiB |
| 单个 `[431,431,64]`，FP32 | 约 45.352 MiB |
| B0 的 `s/z/p_dist` | 约 91.019 MiB |
| Geometry 返回的 `s/z/p_dist/d_geom/p_pae` | 约 181.723 MiB，含任务头不使用的 `p_dist` |
| D32 聚合前 PAE 概率 `[32,431,431,64]`，FP32 | 约 1.417 GiB，临时张量 |

这些形状解释部分缓冲区规模，但不能相加后当作完整训练峰值；训练峰值还包含任务头激活、模型状态与其他临时分配。

## 7. Diffusion samples 与 steps 的实际区别

| 名称 | samples | steps | 当前用途 |
|---|---:|---:|---|
| B0 | 不启用 | 不启用 | trunk-only 对照 |
| 接口 smoke | 1 | 2 | 快速验证 GPU 接口，不是正式 D1 |
| D1 | 1 | 20 | 资源曲线 |
| D4 | 4 | 20 | 资源曲线 |
| D8 | 8 | 20 | 资源曲线 |
| D32 | 32 | 20 | 主 diffusion 配置 |

- `samples` 是**同一个复合物的候选三维结构数量**，不是训练 batch size、负样本数量或 encoder 进程数。
- `steps` 是每个结构的顺序去噪迭代数。增加 steps 延长 rollout，但由于模型冻结，不会保留 20 个去噪步骤的训练反向图。
- 同一复合物只执行一次含 recycling 的 trunk；S 个结构聚合后，只执行一次任务分类头。最终 `d_geom/p_pae` 的形状不会随着 S 增大。
- 当前上游 `sample_diffusion_chunk_size=5`。D32 按 `5+5+5+5+5+5+2` 共七个 chunk 执行，每个 chunk 都做 20 steps；D8 为 `5+3`。这是现有上游分块行为，没有把 D32 偷换成更少结构。
- Confidence 实现逐结构循环并堆叠结果，再计算平均特征。因此 samples 增加主要增加 diffusion/confidence 时间及聚合前临时张量；不能简单按“32 × 整个 B0 流程”估算。
- Diffusion seed 固定为 42，但改变 S 或 chunk 形状可能改变随机数消费；不能据此保证 D1 恰好等于 D32 的第一份结构，也不能由资源测试推断更多结构必然提高准确率。

B0 的 JSON 中保留了 argparse 的默认 `diffusion_samples=32`、`diffusion_steps=20` 字段，但 `use_d_geom=false`，不会执行 diffusion。判断实际配置应同时看开关与参数，而不是只看默认数字。

## 8. 证据位置与后续边界

### 8.1 远程证据

| 内容 | 路径 |
|---|---|
| 当前 ESM 核验 | `/root/tmp_diffusion_setup/current-esm-verification.json` |
| 当前 ESM 哈希 | `/root/tmp_diffusion_setup/current-esm-sha256.json` |
| 与历史 ESM 的差异 | `/root/tmp_diffusion_setup/historical-esm-differences.json` |
| 代码和 splits 哈希 | `/root/tmp_diffusion_setup/source-and-splits.sha256` |
| 五项 Protenix 资源哈希 | `/root/tmp_diffusion_setup/source-assets.sha256` |
| 环境与基准 commit | `/root/tmp_diffusion_setup/environment.json`、`/root/tmp_diffusion_setup/source-commit.txt` |
| 未开启 checkpoint 的 OOM | `/data/luyq/tmp_diffusion_20261104/tests_20261104_2341/b0/result.json` |
| 修复后的 GPU 正确性结果 | `/data/luyq/tmp_diffusion_20261104/tests_20261105_aggregation_fix/` |
| 正式资源矩阵与 pilot | `/data/luyq/tmp_diffusion_20261104/resource_20261105/` |
| 矩阵日志 | `/data/luyq/tmp_diffusion_20261104/resource_20261105/launcher.log` |
| 矩阵源码快照 | `/data/luyq/tmp_diffusion_20261104/resource_20261105/source_snapshot.tar.gz` |
| 队列启动脚本 | `/root/tmp_diffusion_setup/run_resources.sh` |

每个已完成 case 的 `result.json` 中 `status=complete`；`gpu.csv` 留存采样显存。快照核对时队列 PID 为 20899，D32 测试进程 PID 为 21732；PID 只用于此次核对，不是长期标识。

### 8.2 本地证据与实现入口

- 本报告使用的远程摘要快照：`.foldtmp-run/diffusion_20261104/remote_delivery_snapshot_20261105.json`。
- 本地已有原始结果副本：`.foldtmp-run/diffusion_20261104/resource_20261105/` 与 `.foldtmp-run/diffusion_20261104/tests_20261105_aggregation_fix/`；并非远程全部 case 均已同步，完整原始证据以远程为准。
- 75 项回归测试日志：`.foldtmp-run/diffusion_20261104/regression-tests.log`。
- 数据与冻结 provider：`scripts/train_mini_esm_online_ddp.py:137`，CPU loader：`scripts/train_mini_esm_online_ddp.py:245`，未缓存推理：`scripts/train_mini_esm_online_ddp.py:287`。
- Diffusion / confidence / 聚合：`src/foldabs_repro/tmp_prediction/geometry.py:71`。
- 条件输入与任务头 checkpoint：`src/foldabs_repro/tmp_prediction/model.py:50`、`src/foldabs_repro/tmp_prediction/model.py:174`。
- Group loss：`src/foldabs_repro/tmp_prediction/group_rank.py:11`。
- 资源测量和清理计时边界：`scripts/benchmark_tmp_diffusion.py:207`。
- 支持 sample 维度的稳定聚合：`src/foldabs_repro/tmp_prediction/encoder_numerics.py:12`。

### 8.3 尚未交付的结论

等待当前矩阵完成后，才能汇总五个配置的三次重复中位数与波动、D32 长段显存及吞吐，并据此做训练阶段预算估算。资源测试不是完整 epoch，也未包含全量验证、测试、权重保存等成本。

多卡并发能力、完整训练指标、各 geometry 特征的单独性能贡献、每阶段精确 live-memory 和单条释放延迟，均不属于本报告已经完成或已经证明的内容。

## 9. 01:25:06 远程状态与 D32 长测追加

本次仅查看进程、同步 JSON/CSV 日志并汇总，没有停止队列、改动远程代码或启动额外 GPU profiling。

### 9.1 当前任务

- 正式矩阵完成 7/15：B0、D1 各两次，D4、D8、D32 各一次。
- `d4_repeat2` 正常运行，快照时独立推理 48/48 条、measured training 1/48 组。队列 PID 20899，实验 Python PID 29247。
- GPU 0 快照占用 11788 MiB、利用率 100%；GPU 1–3 均为 1 MiB、0%。瞬时占用不等于峰值。
- D32 repeat 1 已于北京时间 01:12:09 完成。全部已完成长测的输入清单哈希相同。
- 尚未执行多卡/MPS 并发矩阵和完整训练；joint cache 仍关闭，链级 ESM 缓存继续使用。

### 9.2 第一轮五配置的完整配对结果

各训练计时段均为 48 组、144 条复合物；以下统一只比较 repeat 1，不将已完成次数不同的配置混算成三次重复中位数。独立推理均值取同一清单中每组最长的一条（48 条），不是训练的全部 144 条。

| 配置 | 独立推理 秒/条 | 训练计时段 秒 | 训练 秒/组 | 训练均摊 秒/条 | 训练耗时/B0 |
|---|---:|---:|---:|---:|---:|
| B0 | 0.822 | 172.164 | 3.587 | 1.196 | 1.00 |
| D1：1×20 | 1.223 | 228.556 | 4.762 | 1.587 | 1.33 |
| D4：4×20 | 1.466 | 269.582 | 5.616 | 1.872 | 1.57 |
| D8：8×20 | 2.117 | 358.140 | 7.461 | 2.487 | 2.08 |
| D32：32×20 | 5.679 | 869.400 | 18.112 | 6.037 | 5.05 |

B0 第二轮为 170.353 秒，D1 第二轮为 228.887 秒。其他配置的第二/三轮未完成，暂不发布最终重复统计。

### 9.3 补全显存比较

| 配置 | 独立推理 peak allocated GiB | 训练 peak allocated GiB | 训练 peak reserved GiB | 全进程整卡采样峰值 GiB |
|---|---:|---:|---:|---:|
| B0 | 2.799 | 9.827 | 13.061 | 13.543 |
| D1 | 2.887 | 10.033 | 14.311 | 14.795 |
| D4 | 2.887 | 10.032 | 14.271 | 14.756 |
| D8 | 3.126 | 10.029 | 14.371 | 14.855 |
| D32 | 5.668 | 10.029 | 13.160 | 13.645 |

这些列都是峰值口径，不是各模块独立内存量，不可相加。当前 activation checkpoint 开启后的 Group 训练峰值没有随 S 线性增加；D32 独立推理的 allocated 峰值则明显高于 B0。不能由 reserved 的非单调变化推断较多 samples 天然更省显存。

### 9.4 阶段耗时与显存归因的边界

同步 profiling 的 D32 每条复合物：trunk 0.581 秒、diffusion 2.584 秒、confidence 2.262 秒，encoder 总计 5.538 秒，其他 encoder 工作约 0.112 秒；任务头 forward 0.120 秒，backward+optimizer 1.065 秒/组三条（均摊 0.355 秒/条）。来源为四组、12 条同步 profiling，不能称作当前 48 组长测各算子的精确分账。

当前 D32 长测可见 loader 等待约 0.021 秒/条、0.063 秒/组；它来自持久化预取 loader，不等于完整 CPU 特征生成成本。长测的 encoder/head 中间计时未逐段同步，不能将这些异步值当作精确 GPU kernel 时间，因此阶段归因仍采用独立同步 profiling。

每阶段权重、激活、梯度和 AdamW 状态的单独 GiB 分配、cleanup 的耗时及释放后的 live-memory 都尚未采集。能确认的只有总峰值、初始化峰值以及第 6.3 节按张量形状计算的容量。后续若需要精确分配表，应另做阶段 live/peak memory profiling，并将其与当前无额外 profiling 的吞吐矩阵分开；本次核查没有插入这些额外测量。

本次同步结果：`.foldtmp-run/diffusion_20261104/resource_20261105/`；D32 完整原始结果为其中 `d32_repeat1/result.json`，整卡采样为同目录 `gpu.csv`。
