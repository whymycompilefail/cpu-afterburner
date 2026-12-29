# Nanbeige 3B Q4 decode 魔改思路

> 目标：**标准 Nanbeige4.3-3B-Q4_K_M 权重文件不变，纯 CPU 下单 token decode 明显快于官方预编译版。**
> 本文先于本轮代码改动写成。后续结论以实测为准，不把本文的假设当结果。
>
> 执行状态（2026-12-29）：已按本文完成 profile、双布局 Q4_K、repack 分块调优、GDN 行块并行，
> 并追加达到 Qwen3.5 2B Q4 的 40 t/s 目标。最终数字、正确性证据和淘汰路线见
> [decode-afterburner-report.md](decode-afterburner-report.md)。

---

## 0. 已经知道什么

### 0.1 对照对象

| 项目 | 值 |
|---|---|
| 模型 | `D:\models\Nanbeige4.3-3B-GGUF\Nanbeige4.3-3B-Q4_K_M.gguf`（2.60 GiB，4.17B 参数） |
| 架构 | dense looped transformer，22 个物理层 x `num_loops=2`，物理层权重两次循环复用 |
| 官方预编译版 | GitHub nightly `b13762`，commit `5b90097e9`，CPU 后端自动选 `ggml-cpu-alderlake.dll` |
| 当前 afterburner | 上游 `4ce0974` + 本仓库 patch，clang 23.1.7，`GGML_NATIVE=ON`，CPU 后端单 DLL |
| 本机 | Intel Core Ultra 7 155H，16C/22T（6P + 8E + 2LPE），L3 24 MiB，32 GiB LPDDR5X |

### 0.2 官方/现有的 token 生成数据

本机历史实测如下（`-lm none -fa on -p 0/-p 512 -n 128/64 -r 1/3`，同模型同机器）：

| 版本 | tg128 最好成绩 | pp512 参考 |
|---|---:|---:|
| 官方 `b13762` | **9.88 t/s @ t=16**（t=8 8.46，t=12 9.22，t=22 9.79） | 92.35 t/s @ t=16 |
| 本仓库较旧提交 `aa17882` | 9.38 t/s @ t=16 | 85.47 t/s @ t=16 |
| 本仓库当前提交 `09c5a12`（增量重编） | 10.11 t/s @ t=16（与旧树同口径批次比较） | 92.04 t/s @ t=16 |

更早的 Xeon 对照（本仓库 README/`docs/cpu-model-benchmarks.md`）是：
官方 pp512 46.13 -> afterburner 51.04（+10.6%），tg64 4.71 -> 4.67（-0.9%）。
也就是说：**prefill 的改动已有可见收益，decode 至今没有一项可复现的明显胜利。**

本机 22 个逻辑线程：16 线程历史上最好，22 线程反而下降。官方和本仓库都表现为
每 token 约 10 t/s，说明当前都受同一种执行效率上限约束，不是"换个编译器"就能解决。

### 0.3 上一轮瓶颈判断需要重新检验

旧文档在 Xeon 上把 `MUL_MAT` 的 22.5 GB/s 当作机器上限，并推断 decode 完全受 DRAM 带宽限制。
这个推断不能直接搬到当前 LPDDR5X 笔记本：

- 22 个线程 / 16 个物理核、P/E 异构、L3 24 MiB，和 Xeon 12C/24T 差异很大。
- 若物理层权重在每个 token 被两个 loop 读两次，2.6 GiB 文件对应的每 token 权重流量
  小于 `2 x 2.6 GiB`（embedding/head 只过一次），大致在 4 GiB/token 量级；
  10 t/s 对应约 40 GB/s 的有效流量。LPDDR5X 6400 双通道理论值约 51.2 GB/s。
  **可能有 15%~25% 内存侧余量，也可能是 kernel 指令/调度成为新瓶颈；必须靠 profile 定。**
- 旧 profile（97.9% `MUL_MAT`、各类型 ~22.5 GB/s）是在另一台机器上取得，不能当本机结论。

因此本轮不预设"只能提 prefill"。先让 profile 回答：decode 的钱到底花在
带宽、指令、线程负载不均，还是每 token 固定开销上。

---

## 1. 约束与验收口径

### 1.1 不能动的

- 不改模型权重文件、不改量化类型（标准 Q4_K_M，GGUF 文件 SHA256 不变）。
- 不改模型结构、不剪层、不降 hidden size、不换 lm_head 精度。
- 不用"预计算答案 / 复用上次 token / 只算一部分 logits / 篡改计时"取得假加速。
- `llama-bench tg128` 的现有 workload 是**每步随机 token**，不是自回归采样文本。
  因此 n-gram 自投机不能在保持该 workload 含义的同时帮助它；raw TG 必须靠
  单 token forward 本身变快。投机解码另做真实生成口径，不能冒充 raw TG。

### 1.2 验收标准

1. **主指标**：`llama-bench -m <标准 GGUF> -lm none -fa on -p 0 -n 128 -t 16 -r ...`
   的 `tg128` 中位数，相对官方 `b13762` 同批 ABBA 明显提升。
   - 最低门槛：**+15%**（明显快，且大于已知 5%~10% 批次漂移）。
   - 争取目标：**+25%~+30%**（把有效的内存/核间吞吐余量挖出来）。
   - 必须至少在 12/16/22 三档线程上不出现大面积回退；最优线程可以改变，但要写清楚。
2. **端到端真实生成**：用确定性贪心生成同一组中英文 prompt，确认输出文本一致或差异可解释；
   对比 wall-clock 与 decode t/s。投机路线单独报告接受率与收益，不混进 raw TG。
3. **回归**：不劣化 prefill（pp512 相对当前版本不超过 -3%）；不把其他模型搞崩。
4. **可复现**：保留构建/运行命令、原始结果与代码 diff。

---

## 2. 魔改候选树（先便宜、后大胆；按证据逐层推进）

### 路线 A：先拆线程不均衡（最低成本，优先验证）

**假设 A**：现在 decode 的 `MUL_MAT` 沿用 `mm_chunks_per_thread = 4`。16 个 P/E 混合线程
静态分到粗粒度块，P 核做完后在 barrier 等 E/LPE 核。`-t 22` 比 `-t 16` 慢，可能是
块太粗 + 小核拖尾，而不是核心无用。

**做法**：
- 用 `GGML_OPPROF=1/2` 在本机采集 decode 每 op 的耗时与 `max/mean`，而不是抄旧数据。
- 测试 `ne11 == 1` 的 GEMV chunk 从 4 提到 8/16/32/64；prefill 的 16 不动，分别控制。
- 如果 chunk 仍不均，给 decode 的 `MUL_MAT` 加**工作窃取**或按核速权重的行列切分，
  让 P 核多领、E 核少领，所有核仍参与带宽贡献。
- 测试线程数 12/14/16/18/20/22；必要时测 Windows 亲和性，但不靠"只挑快核"。

**通过条件**：tg128 同批稳定 +5% 以上且无正确性变化；若只有噪声级收益，记录后转 B。

### 路线 B：让 decode 的量化 GEMV 内核少做无用功（主攻 raw TG）

**假设 B**：本机不是简单的 DRAM 上限；`q4_K`（约 61%）、`q6_K`（约 27%）、`q5_K`（约 6%）
的每元素解包指令和单行串行累加，在 16 个混合核上仍有明显 CPU 管线开销。
官方用 `alderlake.dll`、本地用 `-march=native`；本机 Clang 已定义 `__AVXVNNI__`，
但"有 VNNI 指令"不等于当前 GEMV 路径已经把它用在最热的内核上。

**做法**：
- 先写独立的 L2-resident vs DRAM-resident 微基准，测 q4_K/q6_K 的 cycles/elem 与
  有效 GB/s；确认瓶颈是内存还是解包。
- 检查实际走到的是 `repack.cpp` 的 repacked GEMV 还是通用 `vec_dot`；
  用 op profiler 的分派计数确认，不猜。
- 在 `repack.cpp` / `arch/x86/quants.c` 上做**专用 decode 内核**（保持 Q4_K_M 权重语义）：
  - 多输出行同时算（2/4 行），共享同一份 Q8_K 激活，打破单行 FMA 依赖链；
  - 更合理的 AVX-VNNI / AVX2 整数点积形态，减少 nibble 解包和 scale 应用；
  - 带距离的软件预取，避免多个线程同时把硬件预取器打爆；
  - 若本机支持 AVX-VNNI-INT8/INT16，用 CPUID 探测后提供运行时分派，不让老 CPU 崩溃。
- 任何新内核必须同时测 Q4_K/Q6_K 的量化和 dequant 数值误差；不能改变贪心输出。

**通过条件**：单独内核在微基准上明显快，并且整模型 tg128 同批至少 +8%；
如果只快微基准、整模型不快，就回滚，不拿微基准代替端到端。

### 路线 C：重排权重为更省指令的布局（仍用原 GGUF）

**假设 C**：GGUF 里的 Q4_K 块是给通用点积设计的；CPU repack 选择（`--repack 0/1`）
和 block 内字节顺序不一定最优。可以在加载时重排成 8x8/16x1 等更亲 SIMD 的布局。

**做法**：
- A/B `--repack 0` 与 `--repack 1`，确认实际启用的 tensor trait 与 GEMV 模板。
- 检查 `q4_K -> q8_K` 的 repack 布局；必要时新增一种仅供 CPU buffer 使用的
  `Q4_K` 预解包布局（存储字节数不变，模型文件不改），把解码常数和 scale
  位置固定到寄存器友好位置。
- 不碰 GGUF 的量化类型定义，不生成另一个模型；只在内存里转布局。

**通过条件**：权重体积不增加（或增加部分仍能跑在 L3/带宽预算内），
且 tg128 有独立于路线 B 的可测收益；否则记录后合入 B 的最优内核。

### 路线 D：内存路径和系统层（便宜，别漏掉）

**做法**：
- `-lm auto/mmap/mlock/none` 对照，检查 warmup 后是否仍有 page fault / 缺页；
- 大页/工作集锁定若系统允许则测；权限不允许就记录，不假装开启；
- 检查是否有散热降频、电源模式、后台编译/索引干扰；所有 A/B 用同一进程参数、交替顺序。

**通过条件**：只有可复现且在多次运行中方向一致的收益才保留；否则不写进结论。

### 路线 E：大胆路线 - looped Nanbeige 的"单 loop 自投机 + 完整目标模型验证"

**假设 E**：Nanbeige 每个 token 要把 22 个物理层权重跑两次。第一轮 loop 后的 hidden
state 也许已经足以预测不少后续 token；用**只跑 1 个 loop 的 Nanbeige（同一份权重）**
做 draft，再用完整 2-loop 目标模型一次验证多个 draft token。验证把 batch=1 GEMV
变成 batch=k GEMM，权重读一次摊到多个 token 上；若接受率足够，这是结构性加速，
而不是靠文本重复。

**做法**（放在 raw 路线有结果之后，避免分散）：
- 不改 GGUF：为 draft 上下文提供运行期"只跑前 n 个物理层 / 只跑 1 loop"的图配置，
  让它复用同一模型权重、独立 KV cache。
- 复用 `common/speculative.cpp` 的 draft-simple 接口或写专用的 greedy selftest 小工具；
  draft = 1 loop（必要时再试前 K 层、顶部几层提前退出），target = 完整 2 loops。
- 只在真实文本生成路径启用；`llama-bench` 随机 token raw TG 不启用。
- 记录：平均接受 token 数、每 verify batch 的耗时、总提速、输出与 baseline 的差异。

**通过条件**：真实生成 decode 中位 +20% 以上、接受率 >= 50% 才值得保留；
若接受率低或验证成本吃掉收益，明确判负并保留 ngram-lz 作为已有的通用自投机。

### 路线 F：其他 n-gram 自投机与 batch 化

已有 `ngram-lz`（4/6/9/12 阶后缀匹配）在重复文本上 +5%~30%（旧机器/旧模型数据）。
本机/本模型需要重新测，且必须用真实 prompt 口径。
方向：多阶索引、接受率门控、draft 长度自适应、把 draft 和路线 E 的 loop-draft 串联。
**注意**：它优化的是"真实生成吞吐"，不是每步随机 token 的 `llama-bench tg128`。

---

## 3. 执行顺序与决策门

1. **复现 + profile**：官方 `b13762`、当前 afterburner 同批 ABBA；采集 `GGML_OPPROF`
   分类型、分节点耗时和 `max/mean`；确认 build 的 ISA/后端。输出原始日志到 `docs/`。
2. **路线 A 实验**：只改 decode chunk/调度/线程；至少 2 轮 ABBA。若 +5% 以上，
   保留并继续叠加，不再动时转下一步。
3. **路线 B 微基准 + 内核原型**：先判别性微基准，再做专用 GEMV；微基准与整模型都过门才保留。
4. **路线 C/D 补漏**：repack/layout/内存选项；任何"默认参数"改动必须同样给官方可比的参数表。
5. **路线 E/F 真生成加速**：自投机原型、接受率测量、与 baseline 文本一致性。
6. **收口**：只留真实有收益的改动；同步 patch/README/benchmark 文档；
   最终给出官方 vs afterburner 同批原始表、代码 diff、复现命令。

每个阶段结束都写：**测量了什么、结果、假设是否成立、下一步。** 失败的方向也留在记录里。

---

## 4. 预计改动面（只是预估，不是承诺）

- `llama.cpp/ggml/src/ggml-cpu/repack.cpp`：decode chunk、工作窃取、专用 GEMV。
- `llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c` / 新 x86 内核：VNNI、多行、预取。
- `llama.cpp/ggml/src/ggml-cpu/ggml-cpu.c` / `ggml-cpu.cpp`：dispatch/threadpool/CPU feature。
- `llama.cpp/src/models/nanbeige.cpp` 与 `llama-context.cpp`/图参数：自投机的 loop 数运行期覆盖。
- `llama.cpp/common/speculative.cpp`、`common/ngram-lz.cpp`、`common/arg.cpp`：投机接口与参数。
- `patches/cpu-afterburner.patch`、`docs/`、`README.md`：最终改动记录和复现。

---

## 5. 先做的三个测量

在动生产代码之前，先回答：

1. 本机官方和 afterburner 的 `tg128` 差额是否稳定在噪声内？官方 t=16 到底多少？
2. 本机 decode 的 `MUL_MAT` 分类型时间、每 token 有效字节与实测 GB/s 是多少？
3. `max/mean` 最大的 decode 节点是谁？是内存、指令还是线程不均？

这三个答案决定 A/B/C 的优先级。之后每改一个东西都保留交替 A/B 原始输出。
