# CPU 推理速度与 ngram-lz 效果记录

> 测量使用实验室树（上游 `dd3417b` + ngram-lz）。本仓库树现已更新到上游 `4ce0974` + 同一 patch，
> 模型行为与相对收益结论一致；绝对 tok/s 受机器状态影响，跨批次会有 5~10% 漂移。

记录本机（Xeon E5-2673 v3）上各量化模型的 **token 生成速度**，以及 `ngram-lz`
自投机解码在不同模型上的收益。所有数据为 2026-12-08 实测。

## 1. 测试环境

| 项目 | 值 |
|---|---|
| CPU | Intel Xeon E5-2673 v3，12C/24T，Haswell（AVX2/FMA） |
| 内存 | 31.9 GB DDR3L ECC 双通道，实测带宽 21.93 GB/s |
| 编译 | clang 23.1.7，`GGML_NATIVE=ON`，Release |
| llama.cpp | lab 分支 `brutal`（上游 `dd3417b` + ngram-lz） |

**llama-bench**：`-lm none -fa on -p 0 -n 128/256 -r 3`
**server 对照**：`llama-server -lm none -fa on -c 4096 -np 1 -t 8 --min-p 0`，
`temperature 0, top_k 1, seed 42`，每 prompt 生成 128 token。

> 机器单次测量波动约 ±5~10%，异常偏低的单次运行（例如某次 base 只有 3.04 t/s）已复测排除；
> 表中相对值取多次运行中方向一致的结果。代码题只有 128 token，方差更大。

## 2. 原始解码速度（llama-bench）

| 模型 | 量化 | 参数 | 文件大小 | t=8 | t=12 | t=24 |
|---|---|---|---|---|---|---|
| MiniCPM5-2B | Q4_K_M | 2.52B | 1.46 GB | 14.88 | 14.99 | — |
| Qwen3.5-4B | Q4_K_M | 4.21B | 2.55 GB | 6.77 | 6.83 | 6.18 |
| Qwen3-8B | Q4_K_M | 8.19B | 5.02 GB | 4.72 | 4.80 | — |
| MiniCPM5-15B-A2.5B | Q4_K_M | 14.9B (A2.5B) | 8.49 GB | 12.29 | — | 10.74 |
| MiniCPM5-15B-A2.5B | Q8_0 | 14.9B (A2.5B) | 14.87 GB | 7.79 | — | 6.47 |
| gpt-oss-20B | MXFP4 | 20.9B (A3.6B) | 11.28 GB | 8.51 | 8.38 | 7.57 |
| **Qwen3.6-35B-A3B** | **UD-Q2_K_XL** | **34.66B (A3B)** | **12.28 GB** | **8.72** | **8.34** | **6.79** |
| **Qwen4-35B-A3B**（分片版） | **UD-IQ2_XXS** | **56.38B (A3B)** | **23.39 GB** | **6.89** | 3.82* | — |
| Qwen4-35B-A3B（noPLE） | IQ2_XXS | 35.88B (A3B) | 11.82 GB | 7.46 | 7.22 | 5.89 |

\* 分片版 23.4 GB 权重在 32 GB 内存上跑 12 线程时不稳定（stddev 1.76 t/s），建议 t=8。

所有模型都贴着内存带宽上限：生成速度 ≈ 21.93 GB/s ÷ 每 token 活跃权重字节数。
MoE 模型（A3B / A2.5B）虽然文件大，但每 token 只读少量专家，速度明显高于同体积 dense 模型。

## 3. ngram-lz 效果

混合集 = 6 个任务（解释、代码、长文转表格、长文摘要、数学推理、创意写作），共 768 token；
代码题 = 128 token。

| 模型 | base 混合 | ngram-simple | **ngram-lz** | LZ 相对 | 接受率 | 代码题 base → lz |
|---|---|---|---|---|---|---|
| MiniCPM5-2B Q4 | 15.11 | 14.70（−2.7%） | **15.98** | **+5.8%** | 52.1% | 14.20 → 16.45（+15.8%） |
| Qwen3.5-4B Q4 | 6.746 | 6.750（+0.1%） | **7.275** | **+7.8%** | 47.9% | 6.770 → 6.845（+1.1%） |
| Qwen3-8B Q4 | 4.871 | 4.281（−12.1%） | 4.820 | −1.0% | 25.6% | 4.335 → 4.412（+1.8%） |
| MiniCPM5-15B-A2.5B Q4 | 13.37 | 15.78（+18.0%） | **16.35** | **+22.3%** | 78.8% | 11.90 → 13.00（+9.3%） |
| gpt-oss-20B MXFP4 | 8.482 | 8.206（−3.3%） | 8.463 | −0.2% | 34.5% | 8.276 → 8.752（+5.8%） |
| **Qwen3.6-35B-A3B Q2_K_XL** | 9.068 | — | **9.516** | **+4.9%** | 66.7% | 9.109 → 9.222（+1.2%） |
| **Qwen4-35B-A3B IQ2_XXS（分片）** | 5.849 | — | **6.868** | **+17.4%** | 40.4% | 6.929 → 6.917（0%） |

说明：

- 分片版 Qwen4 的 server base（5.85 t/s）低于 llama-bench（6.89 t/s），与 23.4 GB 权重
  在内存中的压力有关；相对收益仍按同一次运行的 base/lz 对比。
- **Qwen4-35B-A3B（noPLE，单文件）不可用**：输出是
  `GPT-3577 Million Moonstone-3977 Fast-R1-Lite...` 这类退化重复文本，
  ngram-lz 会利用这个循环拿到 90.9% 接受率和 +50% 的假收益，数据无参考价值，已排除。
  同一模型的分片版（带 PLE）输出正常，用分片版数据。
- `Ternary-Bonsai-2-9B / 2.5-27B`（PTQ1_0）无法加载：
  `gguf_init_from_reader: failed to read tensor info`，属于私有三元量化类型，未纳入测试。

## 4. 结论

1. **速度**：本机所有模型都是 DRAM 带宽瓶颈。35B-A3B 在 Q2 量化下仍有 8.7 t/s
   （Qwen3.6）和 6.9 t/s（Qwen4 分片），明显高于同体积 dense 模型。
2. **收益与接受率强相关**：接受率 >40% 时 LZ 稳定正收益（+5%~+22%）；
   25%~35% 时基本打平；`ngram-simple` 在多个模型上是负收益（最差 −12.1%）。
3. **模型差异**：MiniCPM 系列推理输出重复度高，收益最大（15B 上 +22%）；
   Qwen3.5-4B / Qwen3.6-35B 中等（+5%~+8%）；Qwen3-8B 与 gpt-oss 基本中性。
4. 35B 两兄弟的定位：Qwen3.6-35B-A3B（12.3GB，8.7 t/s）是本机大模型里速度最好的；
   Qwen4 分片版更大（23.4GB，6.9 t/s），内存压力明显，12 线程会掉速。

## 5. 复现命令

```bash
# 构建（本仓库）
bash scripts/setup.sh

# 原始速度
./build/bin/llama-bench -m <model.gguf> -lm none -fa on -p 0 -n 128 -t 8,12,24 -r 3

# 投机对照：同一 prompt 分别起两个 server，读 /completion 返回的 timings
./build/bin/llama-server -m <model.gguf> -lm none -fa on -c 4096 -np 1 -t 8 \
    --min-p 0 --port 8080
./build/bin/llama-server -m <model.gguf> -lm none -fa on -c 4096 -np 1 -t 8 \
    --min-p 0 --spec-type ngram-lz --port 8081
```

批量对照脚本（`bench-spec-set.ps1`）在测量机上，未随仓库分发；它做的是循环
「起 server → 发 `/completion` → 记录 `timings.predicted_per_second` 与
`draft_n/draft_n_accepted` → 杀进程」，可以直接按上面的命令复刻。

模型路径（测量机）：

- `D:\llm_models\Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`
- `D:\llm_models\Qwen4-35B-A3B-UD-IQ2_XXS\UD-IQ2_XXS\Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf`
  （llama.cpp 会自动加载第二片）
- `D:\llm_models\Qwen4-35B-A3B-UD-IQ2_XXS\Qwen4-35B-A3B-noPLE.gguf`（输出退化，不推荐）
