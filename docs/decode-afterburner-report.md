# CPU decode 魔改结果：Nanbeige 3B Q4、Qwen3.5 2B Q4 与 MiniCPM5-15B Q4

实施日期：2026-12-29。设计假设和淘汰标准先写在
[decode-afterburner-plan.md](decode-afterburner-plan.md)，本文只记录落地代码、实测结果和边界。

## 1. 结论

| 目标 | 官方默认 `b13762` | afterburner | 结果 |
|---|---:|---:|---:|
| Nanbeige4.3-3B-Q4_K_M `tg128` @ t=16 | 10.34 t/s | **13.51 t/s** | **+30.7%** |
| Nanbeige4.3-3B-Q4_K_M `tg128` @ t=18 | 10.79 t/s | **14.14 t/s** | **+31.0%** |
| Nanbeige4.3-3B-Q4_K_M `pp512` @ t=16 | 96.03 t/s | **97.66 t/s** | **+1.7%**（不退化） |
| Qwen3.5-2B-Q4_K_M `tg128` @ t=16（冷却后） | 35.97 t/s | **43.05 t/s** | **+19.7%**，高于 40 目标 |
| Qwen3.5-2B-Q4_K_M `tg128` @ t=16，官方 `--repack 0` | 43.34 t/s | 43.05 t/s | **约持平（-0.7%）** |
| MiniCPM5-15B-A2.5B-Q4_K_M `tg128` @ t=16（默认 1.5 GiB 预算） | 22.86 t/s | **29.39 t/s** | **+28.6%**（3D MoE 修复后） |
| MiniCPM5-15B-A2.5B-Q4_K_M `tg128` @ t=16（`DUAL_Q4K=1` 全额） | 22.86 t/s | 29.67 t/s | +29.8%（需要额外 6.55 GiB） |
| MiniCPM5-15B-A2.5B-Q4_K_M `tg128` @ t=16，官方 `--repack 0` | 28.60 t/s | 29.39 t/s | **+2.8%** |
| MiniCPM5-15B-A2.5B-Q4_K_M `pp512` @ t=16 | 137.15 t/s | **159.42 t/s** | **+16.2%** |

> `b13762` 的 commit 是 `5b90097e9`。本机 `D:\llama-official\bin` 中的官方
> Windows CPU x64 预编译版即这一版。上面的“官方默认”和 afterburner 均用同一模型、同一线程数、
> 同一命令 `-lm none -fa on -p 0 -n 128 -r 3`（`pp512` 用 `-p 512 -n 0 -r 2`）。
> 数值是 ABBA 或交错冷却测量的结果，原始输出在 `docs/bench/final-*.txt`。

**一句话机制**：官方默认给 Q4_K 权重启用的 CPU repack 布局，对 decode 的 Q4_K GEMV 是负优化
（实测约 37 GB/s，而原布局 `vec_dot_q4_K_q8_K` 可达 55~61 GB/s）；但 prefill 的 Q4_K GEMM
又确实需要 repack。afterburner 现在默认让 repacked 副本继续服务 prefill，并在
**最多 1.5 GiB 的额外内存预算内**保存原始 Q4_K 行给 decode；预算超出的张量不再复制，
退回单份 repacked 权重并走新的 AVX-VNNI GEMV 内核。模型文件、量化格式和公开 API 都不变。

## 2. 测量环境

| 项目 | 值 |
|---|---|
| CPU | Intel Core Ultra 7 155H，6P + 8E + 2LPE，16 核 22 线程，L3 24 MiB |
| 内存 | 32 GiB LPDDR5X（8 x 4 GiB，CPUID/WMI 报 7467 MT/s） |
| 系统 | Windows，当前电源方案“平衡” |
| 编译器 | Clang 23.1.7，x86_64，`-march=native`（AVX2 / AVX-VNNI / FMA） |
| 官方 | `D:\llama-official\bin`，b13762 / 5b90097e9，`ggml-cpu-alderlake.dll` |
| 源码 | 本仓库 `llama.cpp/`：上游 `4ce0974` + `patches/cpu-afterburner.patch` + 本轮改动 |
| 模型 A | `D:\models\Nanbeige4.3-3B-GGUF\Nanbeige4.3-3B-Q4_K_M.gguf`（2.60 GiB，4.17 B） |
| 模型 B | `D:\models\Qwen3.5-2B\Qwen3.5-2B-Q4_K_M.gguf`（1.18 GiB，1.88 B） |

注意：这台机器的绝对吞吐会随持续负载明显下降（Qwen 连续压测从约 43 掉到约 38~39 t/s）。
因此 `final-qwen-*` 是在每次运行前空闲冷却 40 秒后测量；Nanbeige 的 ABBA 是同一连续批次。
同一批次的官方/afterburner 对比是公平的；不要拿热态绝对值和冷态官方值混比。

## 3. 从 profile 得出的根因

### 3.1 Nanbeige：默认 repack 把 Q4_K decode 内核变慢了

在本机对 Nanbeige 的 `tg128` 做 `GGML_OPPROF=1`（`-t 16`，优化前）：

| 类型 | 占总时间 | 有效 src0 带宽 |
|---|---:|---:|
| Q4_K | 68.8% | **37.3 GB/s** |
| Q6_K | 21.4% | 54.0 GB/s |
| Q5_K | 5.4% | 50.4 GB/s |
| Q8_0 | 2.0% | 57.5 GB/s |

Q4_K 占三分之二以上时间，却只有其他类型约 2/3 的实得带宽。用 `--repack 0` 关闭全部 repack 后，
Q4_K 读到 **55.1 GB/s**，`tg128` 从约 9.5 升到约 12.3 t/s；但 `pp512` 从约 95 掉到 73 t/s。
结论：问题精确定位在 **Q4_K 的 repacked GEMV**，不是 DRAM 总带宽本身。

关掉 repack 后的 Q4_K 走 `ggml_vec_dot_q4_K_q8_K`，它与 repack 8x8 内核的输出布局、求和顺序
不同，但本身是上游已有、可信的路径。真正需要的是：prefill 继续用 repacked GEMM，decode 走原布局。

### 3.2 Qwen3.5 2B：同样的 Q4_K 问题 + 线程 tail

优化前本机 `GGML_OPPROF=1`（`-t 16`）：

| 类型 | 占总时间 | 有效带宽 |
|---|---:|---:|
| Q6_K | 36.9% | 56.8 GB/s |
| Q4_K | 36.8% | 53.8 GB/s |
| Q5_K | 14.9% | 53.5 GB/s |
| GATED_DELTA_NET | 3.3% | — |

Qwen3.5 没有 MoE；它包含 24 个物理层，其中每 4 层有一个全注意力，其余是 Gated DeltaNet
（状态 `S_v=128`、`H=16`、`K=1`、`T=1`、Q/K/V 为 F32）。Q/K/V 等投影的 Q4_K 权重在默认
repack 下同样吃亏。repack 的 decode 分块原来每线程只有 4 块，在 P/E 混合核上尾延迟大：
q5_K 的 barrier 等待一度占该算子 9.7%。

Qwen 的 40 t/s 门槛对应每 token 约 50 GB/s 有效权重流量（1.28 GB 模型 / 25 ms）。
decode 的 `MUL_MAT` 已经接近带宽上限，只能从“消除 q4_K repack 负优化、降低线程拖尾、
减少小算子同步”三个方向拿。

## 4. 最终落地的改动

### 4.1 双布局 Q4_K CPU 权重（`ggml/src/ggml-cpu/repack.cpp`）

- 对 x86 上会选中 `Q4_K 8x8` 的 tensor，repack 缓冲区仍按原流程写入 repacked 布局。
- `ggml_backend_cpu_repack_buffer_set_tensor` 额外把原始 Q4_K 数据复制进这个 tensor 自己的原始副本；
  副本按 64 字节对齐（行跨距 `GGML_PAD(row_bytes, 64)`），不修改 GGUF，也不改变量化值。
- `q4_K_8x8_dual_traits` 重写 `compute_forward`：
  - 当 `MUL_MAT` 且激活只有一个 token（`ne11==1 && ne12==1 && ne13==1`）、输入 F32、2D dense 时，
    走自定义 decode 路径：线程合力量化激活为 Q8_K，再按 16 行一块抢活，对每一行调用
    `ggml_vec_dot_q4_K_q8_K`，输出到原 dst；
  - 否则调用原来的 repacked `tensor_traits::compute_forward`（prefill GEMM 完全不变）。
- 额外内存：只对 Q4_K tensor 多一份原始权重。关闭开关：
  `GGML_CPU_DUAL_Q4K=0`。
- 双布局路径的 16 行分块可由 `GGML_Q4K_DUAL_CHUNK` 调整。

### 4.2 更细的 repack decode/GEMV 分块（同一个文件）

把 `tensor_traits::forward_mul_mat` 的动态工作块从
`ne11 > 3 ? 16 : 4`（prefill 16、decode 4）改成统一 **16 块/线程**。
这样 P 核/高频核做完一块后能继续抢活，而不是在 barrier 等 E 核/little 核。
可用 `GGML_MM_CHUNKS` 临时扫参，默认 16。

这在 Qwen 上单独把 `tg128` 从约 38.4 推到约 39.6 t/s；Nanbeige 的双布局 decode 本来就走
自己的 16 行分块，但其他 repack 类型和 prefill 也统一受益。

### 4.3 Gated DeltaNet 的 decode 行块并行（`ggml/src/ggml-cpu/ops.cpp`）

新增 `ggml_compute_forward_gated_delta_net_decode_f32`，仅在以下条件使用：

- `GATED_DELTA_NET` 的 `K==1`、`V->ne[2]==1`、`V->ne[3]==1`（单 token、单 seq decode）；
- 不是 replay（`src[6]==nullptr`）、`Q` 类型为 F32、`S_v <= 256`。

原来每个线程固定领一个 head（Qwen 的 H=16 正好 16 个单元），一个慢核就拉长整层；
现在把每个 head 的状态行再切成 16 行一块，总共 H * ceil(S_v/16) 个单元，用同一个
threadpool chunk 计数器动态领活。每个状态行在 L1 拷贝、scale、与 k/q 做点积、rank-1 更新后
写回 state 输出，计算顺序与原实现的逐行顺序相同。

实测 GDN 单节点从约 54 ms/64 graphs 降到约 33 ms/64 graphs；它把更多时间转移到随后的
状态 CPY（跨核 cache 迁移），所以端到端净收益小于节点数字，约 0.2~0.4 t/s。它是纯收益且
logits 与关闭快路径逐字节相同，因此保留。开关 `GGML_GDN_FAST=0`，块大小 `GGML_GDN_CHUNK`（默认 16）。

## 5. 性能原始表

### 5.1 Nanbeige（ABBA，`-r 3`，同批官方/afterburner）

`tg128` t=16：

| 轮次 | 官方 b13762 | afterburner |
|---|---:|---:|
| ABBA 1 | 10.43 ± 0.09 | 13.55 ± 0.04 |
| ABBA 2 | 10.24 ± 0.06 | 13.47 ± 0.12 |
| 平均 | **10.34** | **13.51**（+30.7%） |

`tg128` t=18：

| 轮次 | 官方 b13762 | afterburner |
|---|---:|---:|
| ABBA 1 | 10.91 ± 0.08 | 14.17 ± 0.06 |
| ABBA 2 | 10.67 ± 0.02 | 14.10 ± 0.12 |
| 平均 | **10.79** | **14.14**（+31.0%） |

`pp512` t=16（`-r 2`）：官方 96.03 ± 0.28，afterburner **97.66 ± 0.38**（+1.7%）。
这个结果说明双布局没有把 prefill 降回去（关闭 repack 而不做双布局时只有约 73 t/s）。

### 5.2 Qwen3.5 2B（`-t 16`，每次运行前冷却 40 s）

命令：`llama-bench -m <模型> -lm none -fa on -p 0 -n 128 -t 16 -r 3 -o md`。
官方 `--repack 0` 作为“官方最好 decode 配置”的参照：

| 轮次 | 官方默认 | 官方 `--repack 0` | afterburner |
|---|---:|---:|---:|
| 冷却轮 1 | 36.44 ± 0.15 | 43.11 ± 0.25 | **43.31 ± 0.20** |
| 冷却轮 2 | 35.50 ± 0.55 | 43.57 ± 0.33 | **42.78 ± 0.19** |
| 平均 | 35.97 | 43.34 | **43.05** |

结论：

- 对官方默认预编译版，afterburner **+19.7%**，达到并超过 40 t/s 的目标。
- 官方只要手动加 `--repack 0` 也能达到约 43 t/s（这条路线我们承认，不把它藏掉）。
  但那样会丢掉 prefill 的 repack GEMM，且不是官方默认行为；afterburner 的改动让默认行为
  自动取两边之长。Qwen 上 afterburner 与官方 `--repack 0` 的 decode 差额在噪声内（约 -0.7%）。
- 连续不冷却压测时 Qwen 会降到 38.4~39.6 t/s（热/频约束）；本机绝对 40+ 的测量需要冷态。
  Nanbeige 的百分比是默认 vs 默认，并有 ABBA 两次同向。

## 6. 正确性

量化权重量化值、模型文件、API 均未改动；没有做跳过输出、缓存答案、动态改 benchmark 等操作。

### 6.1 Nanbeige：双布局 vs 标准“只关闭 q4_K repack”的原始布局

临时构建了一个只让 Q4_K 不参与 repack、其余量化类型保持原样的对照版本
（仅用于验证，不是最终代码）。在 `docs/bench/ppl-input.txt` 上用
`llama-perplexity -c 128 -b 1 -ub 1 -t 16 --chunks 1 --save-all-logits`：

- 双布局构建与对照构建的 logits 文件大小均为 20,935,180 B，SHA256 **完全相同**
  （`a6bd366503bd7c8e6f49...`）；
- 两边最终 PPL 都为 **27.5039 ± 13.48178**（该小文本的 PPL 绝对值不重要，一致才重要）。

### 6.2 Qwen3.5 2B：双布局 vs `--no-repack`，GDN 快路径 vs 关闭快路径

同样 `-c 128 -b 1 -ub 1 --chunks 1 --save-all-logits`，文本 `docs/bench/ppl-input.txt`：

- 最终构建默认（双布局）与 `--no-repack` 的 logits 文件均为 31,289,356 B，SHA256 完全相同
  （`3dbc767f98809a5219664623...`），PPL 都是 **22.4201 ± 9.08746**；
- `GGML_GDN_FAST=0`（原版 GDN）与默认（行块并行 GDN）的 logits 文件也逐字节相同，SHA256 同上；
- 因此 Qwen 上两条新增路径在 b=1 下都是 bit-identical，不存在偷偷降低精度。

**边界**：真实生成里，prefill batch 用 repacked GEMM、decode 切到原布局，两种合法浮点累加顺序
可能让贪心 token 在极少数位置与“全 repack”官方不同（这与投机解码批量验证带来的分叉同类）。
它是数值顺序差，不是输出错误；如要求与官方逐 token 一样，可用 `--no-repack` 路径做文本对照。

## 6-A. MiniCPM5-15B-A2.5B Q4 的 3D MoE 修复（用户实测后追加）

用户提供的 `D:\models\MiniCPM5-234f995实测.md` 指出：默认双布局跑 MiniCPM5-15B-A2.5B
Q4 时在 `save_original()` 的 `GGML_ASSERT(size == rows * row_bytes)` 崩溃。已复现，
根因和修复如下。

### 根因

- `save_original()` 原来只按 `rows = tensor->ne[1]` 计算行数，只适用于 2D。MiniCPM5 的
  Q4_K 专家权重是 3D `{512, 2048, 160}`（160 个专家），`size` 必然包含 `ne[2]`；
  `rows = ne[1]` 的断言必然失败。
- 改成 `rows = ggml_nrows(tensor)` 后不再崩溃，但只修这一处还不够：`MUL_MAT_ID` 的
  MoE 路径原本不经过双布局的 `MUL_MAT` decode 分支，会继续走 repacked GEMV。
- 进一步看 MiniCPM5 的 MoE 形状：`MUL_MAT_ID` 的 `src1` 是 `(512,16,1,1)`，`ids` 是
  `(16,1,1,1)`；`src1` 有 **16 路输入**，不是单行。原快路径只接受 `src1->ne[1] == 1`，
  所以每 token 仍有 14 次 q4_K `MUL_MAT_ID` 退回 repack，既解释性能没有完全吃满，
  也解释 logits 与 `--no-repack` 不一致。

### 修复（`repack.cpp`）

1. `save_original()` 用 `ggml_nrows(tensor)`（含 `ne[1]*ne[2]*ne[3]`），按连续的 Q4_K 行复制；
   3D 张量按 `[expert][output_row]` 顺序保存。
2. `q4_K_8x8_dual_traits::compute_forward` 增加 `MUL_MAT_ID` 分支：
   - 仅单 token decode（`src1->ne[2]==src1->ne[3]==1`，`ids->ne[1..3]==1`，F32、I32 ids）；
   - 支持 `src1->ne[1]` 任意路数（Qwen3.5 是 1，MiniCPM5 是 16）；把所有 `ne11` 行
     输入量化为 Q8_K，第 `slot` 个专家槽用 `slot % ne11` 的 Q8_K 行；
   - 按 `(expert, output_row)` 块动态领活，每行仍调用标准 `ggml_vec_dot_q4_K_q8_K`；
   - `expert == -1` 的槽把对应输出清零；可选 `GGML_Q4K_DUAL_MMID=0` 关闭该分支。

profile（`GGML_OPPROF=1`，修复后 `-n 4`）确认 **`MUL_MAT_ID calls: generic=52 repack=0`**：
q4_K 的 MoE 调用已全部走原布局；`generic=52` 是 q6_K 的原有 generic 路径。

### MiniCPM5 结果与正确性

测量命令同上（`-t 16 -r 3`，官方 b13762 与 afterburner 同批）：

| 版本/口径 | tg128 @t16 | 相对官方默认 |
|---|---:|---:|
| 官方默认 | 22.86 t/s | — |
| afterburner 默认（1.5 GiB 预算 + MoE 快路径） | **29.39 ± 0.40 t/s** | **+28.6%** |
| afterburner `GGML_CPU_DUAL_Q4K=1`（全额双布局） | 29.60 / 29.73，平均 29.67 t/s | +29.8% |
| 官方 `--repack 0` | 28.60 t/s | +25.1% |
| afterburner `pp512`（官方 137.15） | **159.42 t/s** | **+16.2%** |

正确性：`llama-perplexity -c 128 -b 1 -ub 1 --chunks 1 --save-all-logits`，全额双布局
（`GGML_CPU_DUAL_Q4K=1`）与 `--no-repack` 的 logits 文件均为 16,451,596 B，SHA256 完全相同
（`978886cdd451e84e57bf643c...`）；两端最终 PPL 都是 **7.1170 ± 2.56395**。
修复前默认构建会崩；只修 `save_original`、未支持 16 路 `src1` 时 PPL 为 7.2873（与
7.1170 不同），说明当初的 logits 不一致确实来自退回 repack 的 14 次调用，而不是数值舍入。
默认 1.5 GiB 预算下 MiniCPM5 的部分专家不再复制、走 VNNI repacked 内核，PPL 为 7.3046；
这是两种合法权重布局之间的浮点求和顺序差。全额双布局（=1）才保证与 `--no-repack` 逐字节一致。

## 6-B. 内存副作用的修正：1.5 GiB 预算 + AVX-VNNI repacked GEMV

用户指出无条件双布局会在 MiniCPM5-15B 上额外复制约 6.55 GiB 的 Q4_K 权重，这不是小代价。
本轮把双布局从“默认全量复制”改成“**默认有硬上限的预算**”，并给单份 repacked 权重补了
一个 AVX-VNNI decode 内核作为零额外内存的后备路径。

### 6-B.1 权重体积与预算

按三个 GGUF 的 tensor 表统计 Q4_K 权重：

| 模型 | Q4_K 权重 | 全额双布局的额外内存 | 默认预算下 |
|---|---:|---:|---|
| Nanbeige4.3-3B Q4 | 1.255 GiB | 1.255 GiB | 全额双布局 |
| Qwen3.5-2B Q4 | 0.479 GiB | 0.479 GiB | 全额双布局 |
| MiniCPM5-15B-A2.5B Q4 | 6.552 GiB | 6.552 GiB | 最多 1.5 GiB，其余走 VNNI |

默认 `GGML_CPU_DUAL_Q4K` 为 auto：

- 未设置 / `auto`：每个 Q4_K 张量在 `GGML_Q4K_DUAL_BUDGET_MB` **默认 1536 MiB** 的预算内
  才分配原始行副本；超出预算的张量不复制，继续用 repacked 权重；
- `GGML_CPU_DUAL_Q4K=0`：完全关闭双布局，**零额外权重内存**，全部走单份 repacked 权重
  （有 AVX-VNNI 内核时）；
- `GGML_CPU_DUAL_Q4K=1`：不限额，给愿意付内存的机器保留原来的峰值速度。

**紧内存模型要手动收紧预算**：1.5 GiB 是硬上限，但不是“机器一定还有这么多余量”的保证。
Qwen3.6-35B-A3B、其它 30B 级 Q4 模型在 32 GiB 机器上经常已经接近内存上限，额外的
1.5 GiB 仍可能把本来刚好能塞下的模型推爆。工具**不会自动探测剩余内存/自动缩减预算**
（不做自动护栏）；加载这类模型前，应按模型文件和计划使用的 KV 上下文手动设置：

```powershell
# 越接近内存上限，预算越小；最安全是完全关闭
$env:GGML_Q4K_DUAL_BUDGET_MB = '256'   # 或 '0'
$env:GGML_CPU_DUAL_Q4K = '0'           # 零额外权重内存，走 VNNI 单布局
```

例如 32 GiB 机器上的 30B Q4（约 18–20 GiB 权重）建议从 `GGML_Q4K_DUAL_BUDGET_MB=256`
或 `0` 起步，并预留 KV cache / 计算缓冲区。显式设置 `GGML_Q4K_DUAL_BUDGET_MB` 时以用户
配置为准；`GGML_CPU_DUAL_Q4K=0/1` 也优先生效。

### 6-B.2 AVX-VNNI 单布局内核

新增 `ggml_gemv_q4_K_8x8_q8_K_vnni()`（`ggml/src/ggml-cpu/arch/x86/repack.cpp`），
直接对 repacked `Q4_Kx8` + `Q8_K` 做 `vpdpbusd` 整数点积。它不保存第二份权重，
prefill 仍走原来的 repacked GEMM；只在 decode 的 GEMV 选择新内核。
`GGML_Q4K_VNNI=0` 可退回旧 AVX2 内核做 A/B。

- 正确性：Qwen 上 VNNI 开/关的 `-b 1` logits 文件 SHA256 **完全相同**
  （`586dab3a6af1d98b70ffc0d9...`），两端 PPL 都是 22.1939（旧 repack 内核的输出不变）。
- 单份 repacked 权重（`GGML_CPU_DUAL_Q4K=0`，零额外内存）实测：
  - Qwen3.5-2B `tg128` @t16 冷态 **38.75 t/s**（官方默认 35.97；没再达到 40，但 +7.7%），
    热态约 37.95–38.97；
  - Nanbeige `tg128` @t16 **12.44 t/s**、@t18 **12.59 t/s**（官方默认 10.34/10.79，
    约 +20%/+17%），prefill 不受影响；
  - MiniCPM5-15B `tg128` @t16 **27.02 t/s**（官方默认 22.86，+18.2%），无崩溃。
- 这些单布局结果比全额双布局低约 8–13%，但仍明显高于旧 repack 内核和官方默认。
  如果目标是 Qwen 的 40 t/s 绝对门槛，仍需要 Qwen 的 0.48 GiB 原始副本预算；
  如果优先级是**零额外权重内存**，用 `GGML_CPU_DUAL_Q4K=0`，Qwen 会降到约 38.8 t/s。

默认 1.5 GiB 预算已实测覆盖 Nanbeige 与 Qwen 的完整 Q4_K（profile 中 q4_K 实得带宽仍为
59.69 / 55.32 GB/s，说明走的是原始行快路径）；MiniCPM5 只复制预算内的张量，默认结果为
**29.39 t/s（+28.6%）**，同时把最坏额外内存从 6.55 GiB 压到 1.5 GiB。

## 6-C. IQ2/IQ3 decode：修复 clang 的 vpgatherdq，超过 Qwen3.6 IQ2_M 官方基线（2026-12-29 深夜追加）

用户实测的 Qwen3.6-35B-A3B UD-IQ2_M（10.72 GiB）里，afterburner 原来 decode 16.62 t/s，
官方 nightly 20.11 t/s。该模型 IQ2_XXS 占 48.1% 字节，是这轮先优化的对象。

根因是 **clang 的 SLP 把 `ggml_vec_dot_iq2_xxs_q8_K` 里的标量表读取合成了 `vpgatherdq`**；
在这颗 CPU 上 gather 明显更慢。把 `iq2xxs_grid` / `keven_signs_q2xs` 的指针标为
`volatile` 阻止合并后，同线程扫描（t=8/12/16/22）decode 从
13.17 / 14.56 / 16.62 / 11.84 提升到 **16.37 / 17.06 / 18.46 / 12.93 t/s**；
t16 的 r3 复测为 **18.46 ± 0.51 t/s**。修复前后 logits 逐字节相同
（SHA `5a0813ccdc1cebd9362eaaa6...`），只改速度不改数值。

同一处理也应用到 IQ2_XS / IQ2_S 的 grid 读取；随后 IQ3_XXS / IQ3_S 也按同一招修了
grid 和 sign 表读取（`iq3xxs_grid` / `iq3s_grid`）。完成后同批 ABBA
`-p512 -n128 -t16 -r3`：

- 先 afterburner 后官方：**20.58 ± 0.58 vs 18.70 ± 0.16 t/s**
- 反序：官方 19.69 ± 0.67 vs **afterburner 22.67 ± 0.02 t/s**

两种顺序都超过官方，也都超过原报告里的官方基线 **20.11 ± 0.26 t/s**。
同批 pp512 约 109–112 vs 113–114（持平/略低，不算收益）；修复前/后 IQ3 的 logits
也逐字节相同（PPL 12.9552）。测量波动较大，按 ABBA 相对关系下结论。
完整过程、MSVC 对照和失败实验见
[iq2-xxs-decode-optimization.md](iq2-xxs-decode-optimization.md)。

## 7. 被淘汰的路线（按实测记录）

| 路线 | 结果 | 处理 |
|---|---|---|
| 强制 Q4_K repacked GEMV 改走 generic 标量 | Nanbeige 7.46 t/s（比 9.5 慢） | 回滚 |
| 全局跳过 q4_K repack | tg 12.45 / pp512 70 t/s（prefill 掉 26%） | 演化成双布局 |
| Q4_K 两行共享激活的 AVX2 内核 | Qwen 37.61 t/s（比 39.5 慢） | 回滚（未留代码） |
| 解码前预取下一行 8 条 cache line | Nanbeige 11.07 t/s（比 12.84 慢） | 回滚 |
| decode repack chunk 32 | Qwen 39.10 t/s（比 16 的 39.57 慢） | 保持 16 |
| 8 行 Q4_K 双布局 chunk | Qwen 38.32 t/s（比 16 行 39.57 慢） | 保持 16 |
| GDN + 状态 CPY 融合，直接写 cache | GDN 约 33->61 ms/64 graphs，CPY 36->11 ms，合计无净收益 | 回滚 |
| `-ffast-math -fno-finite-math-only` | Qwen 38.68 t/s，PPL 22.5140（变差） | 回滚 |
| x86 强制 Q5_K/Q6_K 8x8 repack | Qwen 24.07 t/s（严重回退） | 回滚 |
| CPU 亲和性 pin P/E/混合核 | 各组合都比 OS 调度慢 4~15% | 不启用 |
| `--poll 0/100`、`--prio 2/3` | 无稳定收益 | 不改默认 |

## 8. 复现

构建（已有 `build-clang` 时只需增量）：

```powershell
cmake --build D:\cpu-afterburner\llama.cpp\build-clang --target ggml-cpu -j 16
```

从干净树构建：

```bash
cd /d/cpu-afterburner
BUILD=/d/cpu-afterburner/llama.cpp/build-clang bash scripts/setup.sh
```

测量（用相同的官方/afterburner 参数）：

```powershell
$m = 'D:\models\Nanbeige4.3-3B-GGUF\Nanbeige4.3-3B-Q4_K_M.gguf'
D:\cpu-afterburner\llama.cpp\build-clang\bin\llama-bench.exe -m $m -lm none -fa on -p 0 -n 128 -t 16 -r 3
D:\llama-official\bin\llama-bench.exe -m $m -lm none -fa on -p 0 -n 128 -t 16 -r 3

$q = 'D:\models\Qwen3.5-2B\Qwen3.5-2B-Q4_K_M.gguf'
D:\cpu-afterburner\llama.cpp\build-clang\bin\llama-bench.exe -m $q -lm none -fa on -p 0 -n 128 -t 16 -r 3
# 对 Qwen，可在同一份官方二进制上再测一次官方最好的 decode 配置：
D:\llama-official\bin\llama-bench.exe -m $q -lm none -fa on -p 0 -n 128 -t 16 -r 3 --repack 0

# 零额外权重内存：关闭双布局，只保留单份 repacked 权重（走 VNNI GEMV）
$env:GGML_CPU_DUAL_Q4K = '0'
D:\cpu-afterburner\llama.cpp\build-clang\bin\llama-bench.exe -m $q -lm none -fa on -p 0 -n 128 -t 16 -r 3
```

回归：

```powershell
llama-perplexity.exe -m <模型> -f docs\bench\ppl-input.txt -c 128 -b 1 -ub 1 -t 16 `
  --chunks 1 --save-all-logits <输出.bin>
```

环境开关：

| 变量 | 默认 | 作用 |
|---|---:|---|
| `GGML_CPU_DUAL_Q4K` | auto | `0` = 关闭双布局（零额外权重内存，走单布局 VNNI）；`auto`/不设 = 预算内双布局；`1` = 不限额双布局 |
| `GGML_Q4K_DUAL_BUDGET_MB` | 1536 | auto 模式允许的额外原始权重内存上限（MiB） |
| `GGML_Q4K_DUAL_CHUNK` | 16 | 双布局 decode 每次领多少行 |
| `GGML_MM_CHUNKS` | 16 | repack 路径每线程动态块数 |
| `GGML_GDN_FAST` | 1 | 0 = 关闭 GDN 行块并行 |
| `GGML_GDN_CHUNK` | 16 | GDN 每次领多少状态行 |
| `GGML_Q4K_DUAL_MMID` | 1 | 0 = 关闭 MoE `MUL_MAT_ID` 的双布局快路径 |
| `GGML_Q4K_VNNI` | 1 | 0 = 退回旧 AVX2 repacked Q4_K GEMV（用于 A/B；新内核已是 VNNI） |

本轮源码改动为 `llama.cpp/ggml/src/ggml-cpu/repack.cpp`、
`llama.cpp/ggml/src/ggml-cpu/ops.cpp` 和 `llama.cpp/ggml/src/ggml-cpu/arch/x86/repack.cpp`
（以及更新后的 patch 记录）。
原始测量日志在 `docs/bench/final-*.txt`，模型文件和工作区外的模型路径不在仓库内。

## 9. 还没做 / 可以继续的方向

- Q4_K `vec_dot` 的 AVX-VNNI/AVX2 手写改版（本轮两行版失败，不代表单行 VNNI 没空间）；
- Qwen 的 GDN 行块与 state CPY 做 **同一组线程** 的 cache-aware 融合（本轮尝试的通用融合无净收益）；
- 对 Qwen3.5 的 MTP/自投机在真实生成上做收益评估（不混入 `llama-bench tg128` 的随机 token 口径）；
- 把双布局策略推广到更多 GPU/CPU 后端或模型架构前，先检查内存上限和相应 GEMV/GEMM 内核。
