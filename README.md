# cpu-afterburner

**一台 CPU 上跑 LLM 推理和 TTS 的 llama.cpp，改到没有免费的性能可捡为止。**

加力燃烧不换发动机——往尾喷管里再注一次油，让同样的引擎多出推力。
这个仓库干的是同一件事：**不换模型、不改架构、不动量化方案**，只改执行层
（切分、循环顺序、图宽度），把已有的算力榨干。

---

## 这是什么

**一棵 clone 下来就能编译的源码树，外加一份"我们到底改了什么"的 patch。**

```
llama.cpp/                     5,185 文件 —— 上游 4ce0974 + 本 patch 的结果
patches/cpu-afterburner.patch  28 files, +2326 / -177,  154 KB —— 改动本身
scripts/setup.sh               cmake 配置 + 编译（不联网、不打 patch）
scripts/verify-tree.sh         校验这棵树 = 基线 + patch，逐字节
```

两份都留的理由不同：源码树解决"拿到就能编"，patch 解决"改动永远看得见"。

**为什么源码进仓库了**：先前只发 patch，代价是别人必须先弄到那个精确的上游 commit。
而 README 里那个 hash 曾是错的（一个不存在的 commit），陌生人照着做只会 404；
退一步"找个日期最接近的"，当时 patch 里的 20 个文件有 17 个已被上游改过，
`git apply` 只报 2 个失败、其余静默错位。**可运行性不该依赖一个外部 commit 恰好还在。** 所以现在源码随仓库走，
patch 保留为可读的改动记录，`verify-tree.sh` 负责证明两者仍等价。

## 快速开始

```bash
git clone https://github.com/whymycompilefail/cpu-afterburner
cd cpu-afterburner
bash scripts/setup.sh              # 构建到 llama.cpp/build/
```

多个项目共用一份构建产物：

```bash
BUILD=/d/shared-llama-build bash scripts/setup.sh
```

**不联网，不打 patch**——源码就在 `llama.cpp/` 里。

Windows 上需要 VS 工具链环境：在「x64 Native Tools Command Prompt for VS」里跑，
或先 `call "…\VC\Auxiliary\Build\vcvars64.bat"`。`INCLUDE` / `LIB` 为空时会挂在
`fatal error C1083: 无法打开 stdbool.h`——那个报错看起来像源码问题，其实是环境变量没设。

**编译器优先用 clang**，`scripts/setup.sh` 会自动检测（PATH 或默认安装目录
`C:\Program Files\LLVM`）。同一份源码、同一台机器
（Xeon E5-2673 v3，`GGML_NATIVE=ON`）实测，MSVC 的 `/O2` 不做 FMA 收缩，GEMM 明显吃亏：

| 项目 | clang | MSVC | 差异 |
|---|---|---|---|
| Q4_K_M prefill pp512 @t24 | 75.68 t/s | 66.75 t/s | **+13.4%** |
| Q8_0 prefill pp512 @t24 | 60.83 t/s | 57.28 t/s | **+6.2%** |
| decode tg128 | 12.29 t/s | 12.13 t/s | +1.3% |

decode 是内存带宽瓶颈，两家编译器基本打平；瓶颈在 GEMM 的 prefill 才拉开差距。
想强制指定编译器：`CC=… CXX=… bash scripts/setup.sh`。

想确认这棵树没被动过手脚（例如有人往 `llama.cpp/` 里塞了没记录的改动）：

```bash
bash scripts/verify-tree.sh
```

它会去上游取 `4ce0974` 的树（只取 tree，不下载文件内容），然后按 blob 哈希比对，
要求「与基线不同的文件恰好是 patch 里那 28 个」。这个脚本存在的意义是防止
**源码副本静默腐化**——这正是当初不敢把源码放进仓库的理由，现在用一条命令解决。

---

## 改了什么

> 当前核心基准模型：**Nanbeige4.3-3B-Q4_K_M**（dense，22 物理层 × 2 loops，4.17B 参数）。
> 对照组为官方 CPU 预编译版。2026-12-29 的本机（Ultra 7 155H）ABBA：
> Nanbeige `tg128 @t16` **10.34 -> 13.51 t/s（+30.7%）**，`pp512 @t16` 96.03 -> 97.66 t/s；
> Qwen3.5-2B Q4 `tg128 @t16` 冷态 **43.05 t/s**（官方默认 35.97），达到 40 t/s 目标。
> MiniCPM5-15B-A2.5B Q4 `tg128 @t16` **22.86 -> 29.39 t/s（+28.6%，默认 1.5 GiB 预算）**，`pp512` 137.15 -> 159.42 t/s。
> 双布局默认有 **1.5 GiB 额外内存预算**；超出预算的张量走单份 repacked 权重的 AVX-VNNI GEMV。
> **紧内存模型请手动收紧预算**：30B 级 Q4 在 32 GiB 机器上接近上限时，设
> `GGML_Q4K_DUAL_BUDGET_MB=256` 或 `0`（或 `GGML_CPU_DUAL_Q4K=0`）；工具不自动探测剩余内存。
> 要零额外权重内存，设 `GGML_CPU_DUAL_Q4K=0`（Qwen 约 38.8 t/s、Nanbeige 约 12.6 t/s）。
> 数据、正确性回归和复现命令见 [docs/decode-afterburner-report.md](docs/decode-afterburner-report.md)；
> 更早的 `b13792`/Xeon 与多模型记录见 [docs/cpu-model-benchmarks.md](docs/cpu-model-benchmarks.md)。

| 主题 | 效果 | spec |
|---|---|---|
| **双布局 Q4_K：prefill 用 repack，decode 走原布局 vec_dot** | Nanbeige tg128 **+30.7~31.0%**（同批 ABBA），pp512 不退化；Qwen3.5-2B Q4 decode 冷态 **42.8~43.3 t/s**，高于 40 目标 | [decode-afterburner-report.md](docs/decode-afterburner-report.md) |
| **repack 解码分块 4 -> 16 + Gated DeltaNet 行块并行** | Qwen3.5-2B 冷态 43.05 t/s；GDN logits 与原路径逐字节一致 | [decode-afterburner-report.md](docs/decode-afterburner-report.md) |
| **3D MoE 专家权重的双布局支持** | MiniCPM5-15B Q4 `tg128 @t16` 22.86 -> **29.39 t/s（+28.6%）**，pp512 +16.2%；全额双布局时 29.67 且逐 logits 与 `--no-repack` 一致 | [decode-afterburner-report.md](docs/decode-afterburner-report.md) |
| **双布局 1.5 GiB 内存预算 + AVX-VNNI repacked GEMV** | 默认不再无限复制；Nanbeige/Qwen 仍可全额双布局，MiniCPM5 额外内存 6.55 -> 至多 1.5 GiB 且 tg128 约 29.4 t/s；零额外内存时 VNNI 单布局仍高于官方默认 | [decode-afterburner-report.md](docs/decode-afterburner-report.md) |
| **IQ2_XXS/XS/S decode：挡掉 clang 合成的 gather** | Qwen3.6-35B-A3B IQ2_M t16 decode 16.62 -> **18.46 t/s（+11%）**；t8 16.37 已略超官方 15.90；修复前后 logits 逐字节相同 | [iq2-xxs-decode-optimization.md](docs/iq2-xxs-decode-optimization.md) |
| **双布局生命周期回收** | 模型释放时删除原始权重副本并归还预算；修复前同进程重复 load/free 永久残留最多 1.5 GiB 并使后续模型退化为单布局 | [q4k-dual-layout-lifecycle-leak.md](docs/q4k-dual-layout-lifecycle-leak.md) |
| **prefill MUL_MAT 分块 + Q8_0 路径（Xeon 旧记录）** | Nanbeige 4.3 3B Q4：pp512 **+10.6%**，tg 持平（本轮 Q4_K 双布局后 decode 已另行提速） | [cpu-model-benchmarks](docs/cpu-model-benchmarks.md) |
| **MUL_MAT_ID 负载切分** | decode **+5.7%** / prefill **+18.3%** | [mul-mat-id-load-balance](specs/mul-mat-id-load-balance.md) |
| **per-op profiler** | 零开销，随时能看钱花在哪 | [op-profiler](specs/op-profiler.md) |
| 自适应 flash attention | 按 KV 长度在 FA / legacy 间切 | [fa-auto-adaptive](specs/fa-auto-adaptive.md) |
| GQA 循环重排 | KV 流量倍数 2.2~3.4 → 1 | [fa-gqa-loop-reorder](specs/fa-gqa-loop-reorder.md) |
| 量化 V 的 legacy attention | 新算子 `GGML_OP_MUL_MAT_TQ` | [legacy-quant-v-op](specs/legacy-quant-v-op.md) |
| TTS 图按真实帧数构建 | 尾窗不再为 padding 付算力 | [tts-gen-wav-window](specs/tts-gen-wav-window.md) |
| TTS 常驻循环 + 控制行 | 去掉每次调用的启动税 | [tts-resident-loop-and-control](specs/tts-resident-loop-and-control.md) |
| **ngram-lz 自投机解码** | 重复型负载 decode **+5%~30%**（随接受率），无需 draft 模型 | [ngram-lz](specs/ngram-lz.md) |

这里没有一项是"换个更快的库"或者"用更好的量化"。每一项都是**测量指出来之后才动的**，
而且每项都留下了可以被别人重跑的对照：测量条件写在对应 spec 里，
跨模型（2B ~ 56B）的原始速度与相对收益见 [docs/cpu-model-benchmarks.md](docs/cpu-model-benchmarks.md)。

> 当前源码树已同步到上游 `4ce0974e706b419540b3b3e94d08210963761654`；`specs/` 里的
> 性能数字是最早在 `e351231` 上实测的设计记录，功能与实现含义保持不变。

---

## 唯一一个值得看的数字，和它的三个版本

`MUL_MAT_ID` 那项，同一批交替 A/B：

| 口径 | 数字 |
|---|---|
| `tg128` @t=14，短上下文 bench | 18.82 → 19.90（**+5.7%**，4/4 轮单向） |
| `pp512` @t=14 | 49.55 → 58.64（**+18.3%**，4/4 轮单向） |
| 各自最优线程数（stock@16 vs dyn@18） | decode **+8.0%**，prefill **+22.9%** |

然后是端到端：54 题批处理，墙钟 **683 s → 638 s（−6.6%）**。
但同一批的**真实请求 decode 是 18.46 → 18.34，持平**。

**这三件事不是一回事，不能互相替代。** 短上下文 bench 测的是纯 decode；
真实请求里长上下文的 KV 读取把 decode 收益摊平了；墙钟那 45 秒几乎全来自 prefill。

所以准确的说法是：**这笔收益主要在 prefill，不在 decode。**
如果只想要"生成快一点"，这个 patch 给你的比你期望的少。

---

## 为什么会失衡（机制，不是玄学）

MoE 的 decode 里，每个 token 路由到不同专家。stock 的实现把 `(专家, 行)` 空间
静态切成连续片段、一线程一段——但**每个专家分到的 token 数本来就不均匀**。
分到小专家的线程几微秒就干完，然后站在屏障上等；分到大专家的线程跑到底。

profiler 给出的证据：`MUL_MAT_ID` 的 `max/mean = 1.173`（关键路径白等 17%），
而同一个线程池上 head 那个 615 MB 的单节点是 **1.002**——**不是线程池坏了，是切分策略不适配**。

改成抢块后 `1.030`。收益来自**跨专家领活**而不是切得更细：
粒度 2 / 4 / 8 三档全在噪声内。

---

## 被推翻的结论

这个仓库的技术判断里，有一半是"想错了然后实测打回来"的。列在这里，免得别人重走：

| 曾经的结论 | 现状 |
|---|---|
| "decode 每 token 只能拿到约 31 GB/s，等的是内存" | **错**。head 单 op 实测 **62~66 GB/s**。瓶颈是**每元素解包指令成本**，不是带宽——省 47% 字节只换来 6% 速度就是证据 |
| "减字节 = 线性提速" | **错**。实得带宽随 B/elem 从 41.8 掉到 22.8，压缩反而降低效率 |
| "把 head 量化到 Q4 能省 28% 每 token 字节" | 只值 **+1.2% ~ +6.4%**。Q4_0 解包要 `shuffle_epi8` 查表，省下的字节被指令吃回去 |
| "动态切分比静态慢 5%" | **错**。那是运行期 `if` 包装的产物（−26%），不是动态切分本身 |
| "切得越细越好" | **错**。2/4/8 噪声内，收益来源是跨专家领活 |
| "应该避开那 8 个慢核" | **错**。只用 12 个快核是最差配置，比 18 线程低 13%。慢核照样贡献带宽 |
| "多加点线程总没错" | **错**。stock 下 t=22 掉 17%；抢块后最优点才上移到 18 |

`specs/quant-dot-efficiency.md` 里那份"q5_0 追上 q8_0 就能 +25%"是**草案、从未实现**。
留在那里是因为它记录了"每元素指令成本才是瓶颈"这个结论的来历，不代表仓库有对应代码。

---

## 和其他仓库的关系

这个仓库是**唯一真源**，另外三个项目都从这里取 llama.cpp：

| 项目 | 用途 |
|---|---|
| [cpu-only-ai-tuber](https://github.com/whymycompilefail/cpu-only-ai-tuber) | 本地虚拟主播（LLM + TTS 主链路） |
| AlterVox | 全 CPU 语音管线（ASR → 情感 → TTS） |
| [cpu-intern](https://github.com/whymycompilefail/cpu-intern) | 代码修复流水线（本地小模型 + 云端升级） |

早期这三个仓库各自收编了一份 llama.cpp，其中两份几乎全同（99% 的文件是同一个上游），
只有 4 个文件版本不同，**且差异全是旧的那份落后**。现在收拢到这里，谁也不许再扁平化一份进去。

用法：clone 本仓库，让各项目的 `LLAMA_DIR` 指向这里的 `llama.cpp`，构建一次共用。

---

## 不含什么

- **不含权重**。模型自己去 HuggingFace 找。
- **不含构建产物**（`llama.cpp/build/` 被忽略）。
- **不含 `llama.cpp/{docs,models}/`**：前者是文档图片，后者是 140 个测试用 vocab gguf
  （75 MB 二进制）。这两块删掉不影响编译，`verify-tree.sh` 里对它们单独放行。
- **不含那个"51 题的分数"**。那属于 cpu-intern，且依赖不公开的题池，
  在这里引用它等于不可复现的主张。

## License

MIT。`llama.cpp/` 是上游 llama.cpp 的副本（同为 MIT，见 `llama.cpp/LICENSE`），
我们的改动是 `patches/cpu-afterburner.patch` 里那 28 个文件。
移植部分（profiler）来自 smolmaxxing（同为 MIT），已在对应 spec 中标注。
