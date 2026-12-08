# ngram-lz：多阶后缀匹配的 CPU 自投机解码

> 状态：**已实现**，本仓库 `llama.cpp/` 已包含
> 基线：`e351231` + 本仓库 patch
> 适用：**不依赖 draft 模型**，纯 CPU；对重复型/结构化文本收益最大

---

## 0. 一句话

内置 `ngram-simple` 只按单个 n 阶 key 精确查找，命中率低、且长 draft 经常整段被拒。
`ngram-lz` 同时索引 4/6/9/12 阶 key，用「最长后向匹配」挑 draft 来源，并按匹配长度
限制 draft 长度；实测 CPU 上比 `ngram-simple` 多 **3~8 个百分点**，代码场景从负收益变为
**+9%**。

---

## 1. 为什么不用 draft 模型

先在 Xeon E5-2673 v3 上试了 MiniCPM5-2B 作为 15B 目标模型的 draft：

| 配置 | 生成速度 | 接受率 |
|---|---|---|
| 无投机 | 12.67 t/s | — |
| 2B draft | 4.84 t/s | 60% |

2B draft 每步要读 1.45 GB 权重（`-lm none`），验证收益完全被 draft 成本吃掉。
所以这条路在本机直接出局，转向「从上下文自己找草稿」。

---

## 2. 算法

### 2.1 索引

对 history 的每个位置建立 4/6/9/12 阶 key：

```
key = FNV1a(tokens[i .. i+size)) | (size << 56)
index[key] -> 最近 N 个起点（默认 16）
```

短 key 提高命中率，长 key 提高可靠性。候选表只保留最近 N 个，避免历史噪声。

### 2.2 查询

当前采样 token `last` 加上它之前 `key-1` 个 token 组成查询 key：

```
query = history[n-key+1 .. n) + last
```

命中后逐 token 校验，再从命中位置向前做后向扩展，得到总匹配长度 `total`
（包含 `last`）。

### 2.3 选择与长度

候选打分 `total * 1e6 + pos`：最长匹配优先，同长取更近的位置。
draft 从命中位置之后复制，长度上限：

| 总匹配长度 | draft 上限 |
|---|---|
| `< 5` | 4 |
| `< 7` | 8 |
| `< 10` | 12 |
| 其余 | `size_m` |

并且**永不超过 `size_m`**——框架按 `n_max = size_m` 分配 draft 缓冲，超出会触发
`0xc0000409`（栈保护），这个坑踩过。

### 2.4 门控

连续 5 轮接受的 draft 比例 < 25% 时，暂停投机 32 个 decode step，然后重试。
用途是防止开放式文本上「投了没人要」的纯亏损。可用 `--spec-ngram-lz-gate 0` 关闭。

---

## 3. 集成

| 文件 | 改动 |
|---|---|
| `common/ngram-lz.h` / `.cpp` | 新增：索引、查询、draft 生成（约 165 行） |
| `common/common.h` | `COMMON_SPECULATIVE_TYPE_NGRAM_LZ`、`common_params_speculative_ngram_lz` |
| `common/speculative.cpp` | `common_speculative_impl_ngram_lz`，注册、优先级、n_max |
| `common/arg.cpp` | 4 个命令行参数 |
| `common/CMakeLists.txt` | 加入新源文件 |

### 命令行

```
--spec-type ngram-lz
--spec-ngram-lz-size-m N          最大 draft 长度（默认 48）
--spec-ngram-lz-min-match N       最小总匹配长度（默认 4）
--spec-ngram-lz-max-candidates N  每个 key 保留的候选数（默认 16）
--spec-ngram-lz-gate 0|1          低接受率自动暂停（默认 1）
```

建议起手：

```bash
llama-server -m model.gguf -lm none -fa on -t 8 --min-p 0 \
    --spec-type ngram-lz
```

---

## 4. 实测（Q4_K_M，MiniCPM5-15B-A2.5B，Xeon E5-2673 v3）

测试口径：`-lm none -fa on -c 4096 -np 1 -t 8 --min-p 0`，`temperature 0, top_k 1`，
每 prompt 128 token，取两轮聚合。机器测量噪声约 ±5%。

| prompt 集 | 无投机 | ngram-simple | ngram-lz | 接受率 |
|---|---|---|---|---|
| 混合 6 题（解释/代码/长文复制/摘要/推理/创作） | 13.37 | 15.78（+18.0%） | **16.35（+22.3%）** | 78.8% |
| 代码（写 Python 函数） | 11.90~12.55 | 11.61（−2.4%） | 13.00~14.38（**+9%~+15%**） | 81.3% |
| 数学推理 + 创意写作 | 13.44 | — | 17.41（**+29.6%**） | 100% |

Q8_0 同一集合：8.29 → 8.68（**+4.7%**，接受率 57.2%）。
Q8 收益小是因为每 token 权重读取成本更高，验证批次的相对开销更大。

本仓库树（`e351231`）用 gpt-oss-20b-MXFP4 冒烟：8.41 → 8.59（+2.2%，接受率 36.5%），
功能正常；绝对数值取决于模型与文本重复度。

---

## 5. 已知边界

- 收益与文本重复度强相关：复制、改写、推理、结构化输出收益大；开放式创作收益小。
- 投机输出与基线在约 250 字符后可能出现分叉。`ngram-simple` 同样如此，原因是批量
  验证改变了浮点计算顺序，不是 draft 逻辑错误。
- 历史 index 在 `begin()` 时按 prompt 重建，跨请求不保留；多轮对话靠 prompt 本身携带。
- 门控阈值目前是编译期常量（25% / 5 轮 / 32 步），没有做成参数。

---

## 6. 复现

```bash
# 构建
bash scripts/setup.sh

# 服务端对照（同一 prompt，开/关投机）
llama-server -m model.gguf -lm none -fa on -t 8 --min-p 0 --port 8080
llama-server -m model.gguf -lm none -fa on -t 8 --min-p 0 --port 8081 --spec-type ngram-lz
```
