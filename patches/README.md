# patch 说明

```
cpu-afterburner.patch     28 files changed, 2337 insertions(+), 186 deletions(-)   158 KB
```

> **源码已随仓库分发**（`llama.cpp/`，5,185 文件，不含上游 `docs/` 与 `models/`）。这份
> patch 现在是两件事：改动记录（review 用）+ 换上游版本时的重放工具。想确认那棵树没被
> 私自改过，跑 `scripts/verify-tree.sh`，它会要求「与基线不同的文件恰好是 patch 里声明的
> 那些」。下面"怎么自己验基线"那节仍然有用——它是那个脚本的原理，也是换新上游版本时的做法。

## 基线

| | |
|---|---|
| 上游 commit | `4ce0974e706b419540b3b3e94d08210963761654` |
| 日期 | 2026-12-28（官方 master 上真实存在） |
| patch 相对谁生成 | 上游该 commit 的 GitHub archive 工作树（去掉 `docs/`、`models/`） |
| 仓库源码树 | 上述工作树 + `cpu-afterburner.patch`，逐字节等价 |

当前上游基线是直接拿官方 archive 解压后生成的，不需要复刻任何本地快照。源码树里所有
文件的 blob 哈希都与上游一致（上游以 CRLF 提交的 4 个 vendor JS 文件与 9 个 Windows
脚本在 `.gitattributes` 里标了 `-text`，其余统一 LF）。

**别打在别的 commit 上**。上游 `ggml/src/ggml-cpu/` 每周都在重构，打不上时 `git apply`
报的位置会跟你说"某个不相干的函数对不上"，很容易误判成 patch 坏了。

## 怎么自己验基线（别看日期）

判据不是"哪个 commit 离得近"，而是 patch 自己写下的 `index <前像>..<后像>` 行 ——
前像就是这份 patch 认为你手上应有的文件内容。一个 commit 的这 28 个 blob 全对上，
它就是基线；差一天也不叫"接近"。

```bash
PIN=4ce0974e706b419540b3b3e94d08210963761654
awk '/^diff --git/{f=substr($3,3)} /^index /{h=$2; i=index(h,".."); print f, substr(h,1,i-1)}' \
    patches/cpu-afterburner.patch |
while read p h; do
    [ "$(git rev-parse "$PIN:$p" | cut -c1-7)" = "$h" ] || { echo "对不上: $p"; exit 1; }
done && echo "28/28 前像对上，这就是基线"
```

> ⚠️ 切 hash 必须用 `index(h,"..")`，**不能写 `split($2,a,"..")`**：awk 里 `".."` 是
> 正则"任意两个字符"，会把 hash 切成碎片，结果 0/28 全不匹配，让你误判基线错了。

**为什么不能拿"日期最接近"的 commit 顶替**：上游改动密集时，晚几周的 commit 上 patch
里的大部分文件都已被改过，而 `git apply` 经常只对少数文件报失败，其余带 offset 静默
通过——看着"只差一个 hunk，手改一下就行"，真实含义是"你在把旧改动往新代码上贴，大部分
文件没有任何人验证过"。基线必须按 blob 哈希认。

## 28 个文件，按主题分组

### A. MUL_MAT_ID 负载切分（decode +5.7% / prefill +18.3%）

| 文件 | 改动 |
|---|---|
| `ggml/src/ggml-cpu/repack.cpp` | `+129` 抢块调度：`MMID_DYNAMIC` 编译期开关、块网格对齐 `NB_COLS=8`、前缀和、跨专家领活 |
| `ggml/src/ggml-cpu/ggml-cpu.c` | generic / repack 两条路径的分派计数器（`g_opprof_mmid_*`） |

spec：`specs/mul-mat-id-load-balance.md`

> **MoE 模型才会走到这里**。dense 模型的 `MUL_MAT_ID` 调用数是 0，不会有任何变化。

### B. per-op profiler

| 文件 | 改动 |
|---|---|
| `ggml/src/ggml-cpu/ggml-cpu.c` | `+60` `GGML_OPPROF=1` 打表 / `=2` 单图逐节点 trace，含每线程耗时与启动偏斜 |

spec：`specs/op-profiler.md`

零开销（实测 19.29 vs 19.26 tok/s）。移植自 smolmaxxing，唯一平台改动是
`clock_gettime` → `ggml_time_us()`（MSVC 没有前者）。

### C. 自适应 flash attention（Spec 01）

| 文件 | 改动 |
|---|---|
| `include/llama.h` | `fa_kv_threshold` / `fa_max_tokens` 参数 |
| `common/common.h`、`common/arg.cpp`、`common/common.cpp` | `-fakv` / `--fa-kv-threshold` 命令行 |
| `src/llama-context.cpp`、`src/llama-cparams.h`、`src/llama-graph.cpp`、`src/llama-model.cpp` | 每个 decode step 按 KV 长度选 FA / legacy |

spec：`specs/fa-auto-adaptive.md`

一句话：CPU 上 FA 的退化速度比 legacy 快得多，所以 `n_kv <= 阈值` 用 FA，超了切 legacy。
运行时开关：`-fakv N`（0 = 一直 FA）。

### D. GQA 循环重排（Spec 02）

| 文件 | 改动 |
|---|---|
| `ggml/src/ggml-cpu/ops.cpp` | f16 attention kernel 里交换循环顺序：每个 K/V 行只读一次，再分给该 kv 组的所有 query head |

spec：`specs/fa-gqa-loop-reorder.md`

本机实测 KV 流量倍数：Qwen3-0.6B（GQA ratio 2）≈ 2.2，Qwen3-4B / glm-edge-4b（ratio 4）≈ 3.4。
重排后倍数降到 1。只对单行 decode 生效（`neq1 == 1 && neq3 == 1`），其余回落原 kernel。
运行时开关：`LLAMA_FA_GQA=0`。

### E. 量化 V 的 legacy attention（Spec 03）

| 文件 | 改动 |
|---|---|
| `ggml/include/ggml.h`、`ggml/src/ggml.c` | 新算子 `GGML_OP_MUL_MAT_TQ`（**追加在枚举尾部**，插中间会平移所有值） |
| `ggml/src/ggml-cpu/ops.h`、`ops.cpp` | kernel：decode 走 partials、prefill 走直接写 |
| `ggml/src/ggml-cpu/common.h` | `GGML_MUL_MAT_TQ_MAX_N 16`：两种模式的分界，wsize planner 与 kernel 共用同一个宏 |
| `ggml/src/ggml-cpu/ggml-cpu.c` | wsize 规划 |

spec：`specs/legacy-quant-v-op.md`

### F. TTS 图窗口优化（GEN_WAV）

| 文件 | 改动 |
|---|---|
| `tools/mtmd/models/models.h` | `mtmd_graph_qwen3tts_gen` 增加 `n_frames` 成员 |
| `tools/mtmd/models/qwen3tts-gen.cpp` | 用真实 `n_frames` 建张量，加 `GGML_ASSERT(n_frames > 0 && n_frames <= wav_tfm_swa)` |
| `tools/mtmd/mtmd-graph.cpp` | GEN_WAV 从 `codes` 数量推真实帧数传入图构建器 |
| `tools/mtmd/mtmd-subcontext.cpp` | 不再为窗口尾补齐 code-0 padding，也无需事后裁剪 |

spec：`specs/tts-gen-wav-window.md`

这是纯算力优化：短尾窗口原来要算满 `wav_tfm_swa` 帧，现在只算需要的。

### G. TTS 控制行与线程透传

| 文件 | 改动 |
|---|---|
| `tools/tts/tts.cpp` | 常驻循环与 `@spk=<path>` 切换 speaker 参考、`@seed=<n>` 重播种 sampler 与音频码 RNG；线程数透传给 mtmd |

spec：`specs/tts-resident-loop-and-control.md`

`@seed` 的用途是**让失败可复现**：固定 seed 会永远以同样方式失败，换 seed 重试才有意义。
`n_threads` 透传是性能修复——不透传的话 TTS 的 mtmd 侧拿不到你指定的线程数。

### H. 模型转换脚本

| 文件 | 改动 |
|---|---|
| `conversion/base.py` | `+5` 补一个 deepseek-coder-1.3b-base 的 tokenizer 哈希（与 6.7b 同构但 vocab 32000，哈希不同，上游列表没登记） |

### I. ngram-lz 自投机解码

| 文件 | 改动 |
|---|---|
| `common/ngram-lz.h`、`common/ngram-lz.cpp` | 新增：4/6/9/12 阶后缀索引、最长后向匹配、按匹配长度分级限长、低接受率门控 |
| `common/common.h`、`common/arg.cpp` | 新类型 `COMMON_SPECULATIVE_TYPE_NGRAM_LZ` 与 4 个命令行参数 |
| `common/speculative.cpp` | `common_speculative_impl_ngram_lz`、注册与优先级、`n_max` |
| `common/CMakeLists.txt` | 加入新源文件 |

spec：`specs/ngram-lz.md`

不依赖 draft 模型。混合 6 题上比 `ngram-simple` 高约 3.6 个百分点（+18.0% → +22.3%），
代码 prompt 从 −2.4% 变为 +9%~+15%。运行时开关：`--spec-type ngram-lz`。

### J. 稠密 prefill MUL_MAT 分块与 Q8_0 路径

| 文件 | 改动 |
|---|---|
| `ggml/src/ggml-cpu/repack.cpp` | 重排路径 `forward_mul_mat`：prefill 和 decode 都改为每线程 16 个动态块（原 decode 仅 4；默认 `GGML_MM_CHUNKS=16`），块边界仍对齐 `NB_COLS = 8` |
| `ggml/src/ggml-cpu/arch/x86/quants.c` | `ggml_vec_dot_q8_0_q8_0` AVX2 路径 4 个独立累加器展开，隐藏单块循环的 FMA 延迟 |
| `ggml/src/ggml-cpu/llamafile/sgemm.cpp` | Haswell 级 AVX2（无 AVX512）上 Q8_0×Q8_0 跳过 `tinyBLAS_Q0_AVX`，走 generic `vec_dot` 路径 |

核心基准：**Nanbeige4.3-3B-Q4_K_M**（dense，22 层 × 2 loops）。对照官方 CPU 预编译版
`b13792`（同上游 `4ce0974`）：pp512 **+10.6%**（46.13 → 51.04 t/s），tg64 持平
（4.71 → 4.67 t/s；decode 双方都顶在 ~22 GB/s 内存带宽上）。

分块数变化的依据：profile 显示 4 块/线程时 q4_K prefill 的线程耗时 max/median ≈ 1.15，
且单块权重工作集大于每核 L2；16 块/线程后 q4_K GEMM 有效算力 766 → ~860 GFLOP/s，
pp256 整图 barrier 等待从 ~14% 降到 ~5%。数据与命令见 `docs/cpu-model-benchmarks.md`。

### K. Q4_K 双布局 decode + GDN 行块并行（2026-12-29 晚）

| 文件 | 改动 |
|---|---|
| `ggml/src/ggml-cpu/repack.cpp` | Q4_K 8x8 tensor 在**默认 1.5 GiB 额外内存预算内**保存对齐的原始 Q4_K 行（`ggml_nrows()` 行，支持 3D 专家权重）；单 token `MUL_MAT` 和 `MUL_MAT_ID` 走原布局 `vec_dot_q4_K_q8_K`，prefill 仍走 repacked GEMM。开关 `GGML_CPU_DUAL_Q4K`（auto/0/1）、`GGML_Q4K_DUAL_BUDGET_MB`（默认 1536）、`GGML_Q4K_DUAL_CHUNK`（默认 16）、`GGML_Q4K_DUAL_MMID`（默认 1） |
| `ggml/src/ggml-cpu/arch/x86/repack.cpp` | 新 AVX-VNNI `Q4_Kx8 × Q8_K` GEMV 内核：单份 repacked 权重不复制时也快于旧 AVX2 内核；`GGML_Q4K_VNNI=0` 可回退 A/B |
| `ggml/src/ggml-cpu/arch/x86/quants.c` | IQ2_XXS / IQ2_XS / IQ2_S 与 IQ3_XXS / IQ3_S 的 AVX2 内核用 `volatile` 表指针阻止 clang SLP 合成 `vpgatherdq`；Qwen3.6 IQ2_M t16 ABBA **20.58 / 22.67 t/s** vs 官方 18.70 / 19.69，logits 逐字节不变 |
| `ggml/src/ggml-cpu/ops.cpp` | Gated DeltaNet 的单 token、`K=1`、单 seq F32 快路径：按状态行块（默认 16 行）动态领活，替代每线程固定一个 head；开关 `GGML_GDN_FAST`、`GGML_GDN_CHUNK` |

原因：本机官方默认 repack 路径上 Q4_K GEMV 只有约 37 GB/s，而原布局 `vec_dot_q4_K_q8_K`
可达 55~61 GB/s；但 repack 的 prefill GEMM 又明显更快，所以默认在预算内保留双份 CPU 权重；
超出预算（如 MiniCPM5 的 6.55 GiB Q4_K）则只用 repacked 权重 + VNNI 内核。

结果（Ultra 7 155H，同机官方 b13762 vs afterburner，ABBA）：
Nanbeige3B Q4 `tg128@t16` 10.34 → **13.51 t/s（+30.7%）**，`pp512@t16` 96.03 → **97.66 t/s**；
Qwen3.5-2B Q4 `tg128@t16` 冷态 35.97 → **43.05 t/s**（官方 `--repack 0` 43.34，约持平）。
MiniCPM5-15B-A2.5B Q4 `tg128@t16` 22.86 → **29.39 t/s（+28.6%，默认预算）**，`pp512@t16` 137.15 → **159.42 t/s**
（官方 `--repack 0` 28.60；3D 专家 `(ne0, ne1, n_expert)` 与 16 路 `src1` 的 MoE 路径均覆盖；
`GGML_CPU_DUAL_Q4K=1` 全额双布局时 29.67，但需额外 6.55 GiB）。
正确性：Nanbeige 双布局与“只关闭 q4_K repack”的对照逐 logits SHA256 完全相同；
Qwen 默认与 `--no-repack` 逐 logits 相同，GDN 快路径与原 GDN 逐 logits 相同；
MiniCPM5 全额双布局与 `--no-repack` 逐 logits 相同（PPL 7.1170）；默认预算模式 PPL 7.3046，
差异只来自部分专家改用无损的 repacked VNNI 布局（浮点求和顺序）。
额外内存：默认最多 1.5 GiB；`GGML_CPU_DUAL_Q4K=0` 为零额外权重内存，走 VNNI 单布局
（Qwen 约 38.8 t/s、Nanbeige 约 12.6 t/s、MiniCPM5 约 27.0 t/s）。
IQ2/IQ3 的 clang gather 修复：Qwen3.6-35B-A3B IQ2_M t16 decode ABBA
**20.58 / 22.67 t/s** vs 官方 18.70 / 19.69，超过原报告基线 20.11；完整数据见
`docs/iq2-xxs-decode-optimization.md`。
详见 `docs/decode-afterburner-report.md`。

生命周期修复（2026-12-29）：双布局对象现在登记在所属 repack buffer 上，`free_buffer` 时
逐个 `delete` 并把 `reserved_bytes` 归还预算；修复前重复 load/free 每进程会永久残留最多
1.5 GiB 原始权重副本并耗尽预算，后续模型静默退化为单布局。复现数据与修复验证见
`docs/q4k-dual-layout-lifecycle-leak.md`。

## 活跃开关一览

| 开关 | 类型 | 作用 |
|---|---|---|
| `MMID_DYNAMIC` | **编译期**（`repack.cpp` 顶部） | 0 = stock 静态切分，1 = 抢块（默认 1） |
| `MMID_DYNAMIC_CHUNKS` | 编译期 | 每线程切几块（默认 4；实测 2/4/8 在噪声内，收益来自跨专家领活而非切得细） |
| `LLAMA_FA_GQA=0` | 运行期 | 关掉 Spec 02 的 GQA 重排 |
| `-fakv N` | 运行期 | Spec 01 的 FA / legacy 分界（0 = 一直 FA） |
| `GGML_OPPROF=1` / `=2` | 运行期 | 打 per-op 表 / 单图逐节点 trace |
| `--spec-type ngram-lz` | 运行期 | 启用 ngram-lz 自投机（无需 draft 模型） |
| `--spec-ngram-lz-size-m N` | 运行期 | draft 最大长度，默认 48 |
| `--spec-ngram-lz-min-match N` | 运行期 | 最小总匹配长度，默认 4 |
| `--spec-ngram-lz-max-candidates N` | 运行期 | 每个 key 的候选位置数，默认 16 |
| `--spec-ngram-lz-gate 0\|1` | 运行期 | 低接受率自动暂停，默认 1 |
| `GGML_CPU_DUAL_Q4K=0\|1\|auto` | 运行期 | 0 = 关闭双布局（零额外权重内存，走 VNNI 单布局）；auto/不设 = 1.5 GiB 预算内双布局；1 = 不限额 |
| `GGML_Q4K_DUAL_BUDGET_MB=N` | 运行期 | auto 模式的额外原始 Q4_K 内存上限（MiB），默认 1536 |
| `GGML_Q4K_DUAL_CHUNK=N` | 运行期 | 双布局 decode 每块行数，默认 16 |
| `GGML_Q4K_DUAL_MMID=0` | 运行期 | 关闭 MoE `MUL_MAT_ID` 的 Q4_K 双布局快路径 |
| `GGML_Q4K_VNNI=0` | 运行期 | 退回旧 AVX2 repacked Q4_K GEMV（A/B 用；默认 VNNI） |
| `GGML_MM_CHUNKS=N` | 运行期 | repack 路径每线程动态块数，默认 16 |
| `GGML_GDN_FAST=0` | 运行期 | 关闭 Gated DeltaNet decode 行块并行 |
| `GGML_GDN_CHUNK=N` | 运行期 | GDN 每块状态行数，默认 16 |

⚠️ `MMID_DYNAMIC` **必须是编译期宏**：把同一段 stock 循环原样包进运行期 `if`（else 为空）
就掉 26%（19.26 → 14.32 tok/s）。`gemv<>` 是巨型模板，MSVC 一旦见它落在分支内就不再生成
同样的代码。这条踩过，见 `docs/pitfalls.md`。

## 这个 patch 不包含什么

- **`specs/quant-dot-efficiency.md` 描述的东西没有实现**。那份文档自述"草案，待审阅，
  未写任何生产代码"，只做了测量。放在 `specs/` 里是为了保留"量化点积是每元素指令成本
  受限"这个结论的来历，不代表仓库里有对应代码。
- **不含权重，不含题池，不含构建产物**。
- **不含上游代码**（上游源码已经在仓库的 `llama.cpp/` 里）。
