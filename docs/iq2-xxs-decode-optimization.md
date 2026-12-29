# IQ2_XXS decode：挡掉 clang 的 vpgatherdq

日期：2026-12-29。延续
[Qwen3.6-35B-A3B IQ2_M 实测](<D:/models/Qwen3.6-35B-A3B/实测数据-2026-12-29.md>)。

## 1. 结论

Qwen3.6-35B-A3B IQ2_M 的 17% 回退里，很大一部分是 **clang 的 SLP 把 IQ2_XXS 的标量
表读取自动合成了很慢的 `vpgatherdq`**，官方 MSVC nightly 没有这样做。
在 `ggml_vec_dot_iq2_xxs_q8_K`（以及同族的 IQ2_XS / IQ2_S）里把 grid/sign 表指针标成
`volatile`、阻止 clang 合成 gather 后，decode 恢复到接近官方：

| t16 口径 | afterburner 修复前 | afterburner 修复后 | 官方 nightly |
|---|---:|---:|---:|
| 用户报告 r3（p512+n128） | 16.62 ± 0.07 | **18.46 ± 0.51（本机 r3 复测）** | 20.11 ± 0.26（原报告） |
| 本机复测（r2–r3 波动） | 15.35–16.35 | **18.46–18.91** | 19.24 ± 0.06（本机 r2） |

按线程扫描（`-lm none -fa on -p 0 -n 128 -t 8,12,16,22 -r 2`）：

| threads | afterburner 修复前 | afterburner 修复后 | 官方修复前记录 |
|---:|---:|---:|---:|
| 8 | 13.17 | **16.37** | 15.90 |
| 12 | 14.56 | **17.06** | 18.92 |
| 16 | 16.62 | **18.46** | 20.11 |
| 22 | 11.84 | **12.93** | 12.78 |

官方一列来自用户的实测文档，afterburner 修复前也来自该文档；修复后为本机同一命令重测。
修复后 t8 已经反超官方，t16 仍差约 8%。

## 2. 根因：clang 把标量 table load 合成了 gather

`ggml_vec_dot_iq2_xxs_q8_K` 的 AVX2 内核每 32 个权重需要从 `iq2xxs_grid` 查 4 个 64-bit
权重，从 `keven_signs_q2xs` 查 4 个 sign mask。源码写的是标量数组索引 +
`_mm256_set_epi64x(...)`，但 clang 会把这 4 次相邻读取合并成一条
`vpgatherdq`（反汇编确认）；在这颗 Meteor Lake CPU 上 gather 比 4 次标量 load + insert 慢。

验证：

- **MSVC 版 afterburner**（同一份源码，`build-msvc-verify`）：t16 tg128 **18.68 t/s**，
  和官方 19.24 只差约 3%；clang 版同口径 16.28。说明 17% 里的绝大部分是编译器代码生成，
  不是线程调度。
- `-march=alderlake`、`-O2` 重编 `quants.c` 都只有 16.15 / 16.22，未改善。
- 手工改写 `_mm256_i32gather_epi64` 与 clang 的结果相同（16.07），也无效。
- 把 `maddubs + madd` 换成 `vpdpbusd + mullo`：16.28，噪声内。
- 把 generic `MUL_MAT_ID` 的动态切分小 chunk 打开（不改数学）：IQ2 节点墙钟从
  250ms/16 graphs 恶化到 417ms/16 graphs，t16 掉到 13.7，回退。
- `GGML_CPU_TILED_MM_FORCE=1` 让 IQ2_M 走 tiled 内核：tg128 只有 5.35，回退。

## 3. 修复

文件：`llama.cpp/ggml/src/ggml-cpu/arch/x86/quants.c`。

在 `ggml_vec_dot_iq2_xxs_q8_K` 的 `#if defined(__AVX2__)` 分支里：

```c
// clang SLP turns these scalar table loads into slow vpgatherdq on this CPU
const volatile uint64_t * signs64 = (const volatile uint64_t *) keven_signs_q2xs;
const volatile uint64_t * grid64  = (const volatile uint64_t *) iq2xxs_grid;
```

并把 `iq2xxs_grid[...]` / `signs64[...]` 的读取改为 `grid64[...]` / `signs64[...]`。
`volatile` 阻止 clang 合并 load，语义仍是读取同一张只读常量表。
同样的处理应用到同族 `ggml_vec_dot_iq2_xs_q8_K` 和 `ggml_vec_dot_iq2_s_q8_K` 的
`iq2xs_grid` / `iq2s_grid` 读取（当前 Qwen3.6 IQ2_M 只用 IQ2_XXS，XS/S 改动未单独实测）。
IQ3 内核未动，按用户要求下一轮再试。

## 4. 正确性

同一模型、同一输入：

```powershell
llama-perplexity -m Qwen3.6-35B-A3B-UD-IQ2_M.gguf -f docs\bench\ppl-input.txt `
  -c 128 -b 1 -ub 1 -t 16 --chunks 1 --save-all-logits out.bin
```

- 修复前 clang 版 logits 文件 SHA256：`5a0813ccdc1cebd9362eaaa6...`
- 修复后 clang 版 logits 文件 SHA256：`5a0813ccdc1cebd9362eaaa6...`
- 两者 **逐字节相同**（31,289,356 B），说明 volatile 只影响速度，不改数值。
- 官方 nightly 的 logits 有 3305 字节与 afterburner 不同（编译器和上游基线差），
  两边最终 PPL 都报 12.9552；修复前/后相对官方没有新增数值差异。

## 5. 复现

```powershell
cmake --build llama.cpp\build-clang --target ggml-cpu -j 16
llama-bench.exe -m D:\models\Qwen3.6-35B-A3B\Qwen3.6-35B-A3B-UD-IQ2_M.gguf `
  -lm none -fa on -p 0 -n 128 -t 8,12,16,22 -r 2
```

原始输出：`docs/bench/final-qwen36-iq2fix-sweep.txt`、`final-qwen36-iq2fix-t16-r3.txt`、
`qwen36-ab-msvc-t16.txt`、`qwen36-ab-baseline-t16.txt`。

## 6. IQ3 复用：目标达成，超过官方基线

IQ2_XXS 修好后，`MUL_MAT_ID iq3_xxs` 成为剩余最大单项（约 16% 时间），它的 AVX2 内核
同样用 `_mm256_set_epi32(iq3xxs_grid[...])` 拼 8 个 grid 值，clang 也会合成
`vpgatherdq`。按同一招把 `iq3xxs_grid` / `iq3s_grid` 指针标为 `volatile`，并给
`signs64` 也加同样的处理；不改 IQ3 的数学、不增加权重内存。

完整命令：`llama-bench -lm none -fa on -p 512 -n 128 -t 16 -r 3`
（Intel Core Ultra 7 155H，32 GiB）。ABBA 交错两对结果：

| 顺序 | afterburner tg128 | 官方 nightly tg128 |
|---|---:|---:|
| A 后 B（先 afterburner，后官方） | **20.58 ± 0.58** | 18.70 ± 0.16 |
| 反序（先官方，后 afterburner） | **22.67 ± 0.02** | 19.69 ± 0.67 |

两者都超过官方；也超过用户原报告里的官方基线 **20.11 ± 0.26**（afterburner 两轮为
20.58 和 22.67）。同批 pp512 为 112.37 vs 112.83、109.44 vs 114.48，基本持平/略低，
不把 prefill 算作收益。测得波动较大（本机同配置 19～22.7 都有出现），结论以 ABBA
相对关系为准。原始输出：`docs/bench/final2-qwen36-*.txt`。

正确性：IQ3 修复后再次跑 `-b 1` perplexity logits，SHA256 仍为
`5a0813ccdc1cebd9362eaaa68dc9496a...`，与 IQ2 修复前/后完全一致；PPL 仍是 12.9552。
这三处 `volatile` 都只影响 clang 的 load 合并，不改任何数值。
