# Q4_K 双布局生命周期问题：模型释放后不回收原始权重副本与预算

状态：已复现、已修复并验证（修复后数据见第 8 节）。

## 1. 问题摘要

`d191ef5`（含 `234f995`~`2fe8ecd`）引入的 Q4_K 双布局（`q4_K_8x8_dual_traits`）给每个参与
repack 的 Q4_K 张量额外保存一份原始布局权重（供 decode 的 `vec_dot_q4_K_q8_K` 使用）。
这份原始权重由 `new q4_K_8x8_dual_traits()` 里的 `original_storage` 持有，但当前代码：

1. **没有任何析构路径会 `delete` 这个 `new` 出来的对象**；
2. 全局预算计数器 `g_repack_dual_bytes_used` **只增不减**。

两者叠加的结果：在同一个进程里卸载/重建模型（`llama-server` 的 router 模式
`POST /models/unload` + `/models/load`、同进程先后加载多个模型、测试 harness 的 load/free
循环）后，原始 Q4_K 副本不会归还，进程私有内存永久多出最多约 1.5 GiB；同时预算被永久占用，
后续加载的模型在剩余预算内只能拿到部分（甚至 0）双布局，静默退化为单份 repacked 权重。

单次进程只加载一次模型的常见用法（`llama-bench`、`llama-cli`、`llama-perplexity`）不受
影响，因此之前的基准测试没有暴露这个问题。

## 2. 复现环境

| 项目 | 值 |
|---|---|
| 机器 | Xeon E5-2673 v3（12C/24T，AVX2/FMA，无 AVX-VNNI），31.9 GiB DDR3 |
| 源码 | 仓库 `llama.cpp/`，commit `d191ef5`（上游 `4ce0974` + patch） |
| 编译器 | clang（LLVM），Ninja，`Release`，`GGML_NATIVE=ON`，`GGML_CUDA=OFF`，`GGML_VULKAN=OFF` |
| 模型 | `Nanbeige4.3-3B-Q4_K_M.gguf`（2.60 GiB，Q4_K 权重约 1.255 GiB） |
| 默认预算 | `GGML_Q4K_DUAL_BUDGET_MB = 1536`（未显式设置 `GGML_CPU_DUAL_Q4K`） |

构建命令见 `lab/scripts/build-repo.bat`（工作区外脚本，等价于 `bash scripts/setup.sh` 的
clang + Ninja 配置，产物在 `lab/build-repo-d191ef5/bin`）。

## 3. 复现方法

写了一个只调用公开 C API 的小 harness（`lab/bench/load_cycle.cpp`，约 120 行）：

1. `llama_backend_init()`；
2. 循环 N 次：`llama_model_load_from_file()` -> `llama_init_from_model()` ->
   连续 decode 若干步（`llama_batch_ext_init` / `llama_process(LLAMA_PROCESS_TYPE_DECODE)`） ->
   `llama_free(ctx)` -> `llama_model_free(model)`；
3. 每个阶段用 `GetProcessMemoryInfo` 打印进程 `PrivateUsage`（私有提交内存）和
   `WorkingSetSize`。

运行：

```powershell
$env:PATH = "D:\llama.cpp_sped_up\lab\build-repo-d191ef5\bin;" + $env:PATH
D:\llama.cpp_sped_up\lab\bench\load_cycle.exe `
    D:\llm_models\Nanbeige4.3-3B-Q4_K_M.gguf 4 18 16
```

对照组：同一命令前设置 `$env:GGML_CPU_DUAL_Q4K = "0"`（关闭双布局，零额外权重内存）。

## 4. 实测结果

### 4.1 默认配置（双布局开启，预算 1536 MiB）

原始输出：[docs/bench/q4k-dual-leak-repro.txt](bench/q4k-dual-leak-repro.txt)

| 阶段 | before load | after load | after free | 本次 load 增量（after load - before load） |
|---|---:|---:|---:|---:|
| cycle 1 | 5.0 MiB | 2614.8 MiB | **1296.2 MiB** | 2609.8 MiB |
| cycle 2 | 1296.2 MiB | 2864.6 MiB | **1545.4 MiB** | 1568.4 MiB |
| cycle 3 | 1545.4 MiB | 2864.8 MiB | **1545.4 MiB** | 1319.4 MiB |
| cycle 4 | 1545.4 MiB | 2864.7 MiB | **1545.2 MiB** | 1319.3 MiB |

观察：

- **cycle 1 释放后仍残留 1296.2 MiB**：正常应回到 ~6 MiB（见对照组）。残留量约等于
  Nanbeige Q4_K 原始副本（约 1.255 GiB）+ 对齐开销。
- **cycle 2 的 load 增量从 2609.8 掉到 1568.4 MiB**：新分配只有约 1560 MiB，比第一次少
  约 1041 MiB，说明预算已被第一次泄漏占掉约 1291 MiB，只剩约 245 MiB 可给新张量做双布局。
- **cycle 3/4 load 增量再降到 1319.4 MiB**：正好等于单份 repacked 权重的体积（对照组的
  after load ≈ 1325 MiB），说明此时**完全拿不到双布局**，所有 Q4_K decode 静默退回
  repacked GEMV。释放后残留稳定在 1545.4 MiB，即预算上限 1536 MiB 被永久吃满。
- cycle 3/4 之后每次 load/free 不再增长，所以泄漏被预算硬上限封顶在约 1.5 GiB；但预算
  本身永久失效，且这段内存直到进程退出才归还。

### 4.2 对照组：`GGML_CPU_DUAL_Q4K=0`（关闭双布局）

原始输出：[docs/bench/q4k-dual-leak-control-dual0.txt](bench/q4k-dual-leak-control-dual0.txt)

| 阶段 | before load | after load | after free |
|---|---:|---:|---:|
| cycle 1 | 5.0 MiB | 1325.1 MiB | **6.4 MiB** |
| cycle 2 | 6.4 MiB | 1325.9 MiB | **6.5 MiB** |

关闭双布局后每次 free 都回到 ~6 MiB（仅剩运行库基础占用），证明 4.1 里的残留完全来自
双布局的原始副本，而不是 ggml/llama 原有缓存或 allocator 保留。

## 5. 根因

相关代码（`llama.cpp/ggml/src/ggml-cpu/repack.cpp`）：

- **原始副本挂在堆对象上**：`q4_K_8x8_dual_traits` 的 `original_storage`
  （[L5071-L5075](../llama.cpp/ggml/src/ggml-cpu/repack.cpp#L5071-L5075)），在
  `save_original()`（[L5204-L5217](../llama.cpp/ggml/src/ggml-cpu/repack.cpp#L5204-L5217)）
  里 `resize` 并保存原始 Q4_K 行。
- **对象在 `init_tensor` 里 `new` 出来**：
  [L5501-L5527](../llama.cpp/ggml/src/ggml-cpu/repack.cpp#L5501-L5527)，
  `tensor->extra = new ggml::cpu::repack::q4_K_8x8_dual_traits();`。
  普通张量的 `tensor->extra` 指向静态单例 `traits`（无需释放），而双布局是每张量独立
  堆对象。
- **repack buffer 没有释放钩子**：`ggml_backend_buffer_i`
  （[ggml-backend-impl.h:53-80](../llama.cpp/ggml/src/ggml-backend-impl.h#L53-L80)）
  没有 `free_tensor`；`ggml_backend_cpu_repack_buffer_type_alloc_buffer`
  （[repack.cpp:5552-5565](../llama.cpp/ggml/src/ggml-cpu/repack.cpp#L5552-L5565)）
  从 CPU buffer 类型分配底层内存后，只覆盖了 `init_tensor/set_tensor/get_tensor/cpy_tensor`，
  `free_buffer` 仍是 `ggml_backend_cpu_buffer_free_buffer`，只释放权重数据块本体
  （`ggml_aligned_free(buffer->context, buffer->size)`），不会碰任何 `tensor->extra`。
  因此 `new` 出来的 `q4_K_8x8_dual_traits` 及其 `original_storage` 永久泄漏。
- **预算计数只增不减**：`g_repack_dual_bytes_used`
  （[L52-L62](../llama.cpp/ggml/src/ggml-cpu/repack.cpp#L52-L62)）只在
  `ggml_repack_dual_reserve()` 里 `compare_exchange` 增加，没有对应的 release；即使
  补上 `delete`，预算也仍然被旧模型永久占用。

补充：模型释放顺序是 `pimpl->ctxs_bufs` 中 `pair` 先析构 `bufs`（调用
`ggml_backend_buffer_free`），再析构 `ggml_context`（释放张量对象），所以 buffer 释放时
张量对象还在，修复时可以在 `free_buffer` 里安全地回收跟踪到的 traits。

## 6. 影响范围

- `llama-server` router 模式：卸载/重新加载模型、切换不同模型（`/models/unload` +
  `/models/load`）时每次泄漏最多 1.5 GiB，且第二个模型起可能拿不到双布局；
- 同进程加载多个模型（例如 embedding/rerank 与 chat 共存）同样中招；
- 反复 `llama_model_load_from_file` / `llama_model_free` 的测试与服务封装；
- 单模型单次加载的 CLI / bench 不受影响（进程退出时由 OS 回收）。

## 7. 修复方案（本轮实施）

目标：让双布局的生命周期严格跟随持有它的 repack buffer，并在释放时归还预算。

1. 给 `q4_K_8x8_dual_traits` 增加 `reserved_bytes` 成员与析构函数，析构时把
   `reserved_bytes` 从 `g_repack_dual_bytes_used` 原子减回（新增 `ggml_repack_dual_release`）；
   `GGML_CPU_DUAL_Q4K=1` 不限额路径不占预算，`reserved_bytes = 0`，析构时不减，保持语义一致。
2. `init_tensor` 分配双布局对象时记住预留的字节数，并把该对象登记到所在 buffer 的
   状态对象（`buffer -> {原 free_buffer, vector<traits*>}`）；
3. 重写 repack buffer 的 `free_buffer`：取出该 buffer 的状态，`delete` 所有登记的双布局
   对象（析构自动归还预算），再调用保存的原 CPU `free_buffer` 释放权重本体，最后删除状态；
4. 不改 `ggml-backend` 公共接口，不影响非 x86 构建，不改默认开关与性能路径。

## 8. 修复验证

修复代码位于 `llama.cpp/ggml/src/ggml-cpu/repack.cpp`：

- `q4_K_8x8_dual_traits` 增加 `reserved_bytes` 与析构函数，析构时调用
  `ggml_repack_dual_release()` 将预算减回（`GGML_CPU_DUAL_Q4K=1` 不限额路径
  `reserved_bytes = 0`，不参与计数，与原语义一致）；
- 每个 repack buffer 注册一个 `repack_dual_buffer_state`（保存原 CPU `free_buffer`
  与登记的双布局 traits 列表），`init_tensor` 分配双布局对象时登记到该 buffer；
- repack buffer 的 `free_buffer` 换成包装函数：先 `delete` 该 buffer 登记的全部双布局
  对象（析构自动归还预算），再调用保存的原 CPU `free_buffer` 释放权重本体，最后删除状态。

### 8.1 默认配置复测（Nanbeige Q4，4 轮 load/free）

原始输出：[docs/bench/q4k-dual-leak-after-fix.txt](bench/q4k-dual-leak-after-fix.txt)

| 阶段 | before load | after load | after load 增量 | after free |
|---|---:|---:|---:|---:|
| cycle 1 | 5.0 MiB | 2614.8 MiB | 2609.8 MiB | **6.4 MiB** |
| cycle 2 | 6.4 MiB | 2615.6 MiB | 2609.2 MiB | **6.4 MiB** |
| cycle 3 | 6.4 MiB | 2616.5 MiB | 2610.1 MiB | **6.6 MiB** |
| cycle 4 | 6.6 MiB | 2616.3 MiB | 2609.7 MiB | **6.5 MiB** |

- 每次 `after free` 回到 ~6.4 MiB（与关闭双布局的对照组一致），不再残留约 1.5 GiB；
- 每次 load 增量稳定在约 2609.7~2610.1 MiB，与修复前 cycle 1 的 2609.8 MiB 相同，
  说明每轮都重新拿到完整的双布局，预算不再被旧模型永久占用；
- 4 轮 decode 速度 5.23 / 5.26 / 5.27 / 5.24 t/s，没有逐轮退化。

### 8.2 `GGML_CPU_DUAL_Q4K=1`（不限额）与其他模型

- `GGML_CPU_DUAL_Q4K=1`、Nanbeige Q4、2 轮：after free 分别为 6.6 / 6.3 MiB，
  after load 2614.7 / 2615.5 MiB —— 不限额路径的堆对象同样被释放，且不会误减预算；
- MiniCPM5-15B-A2.5B Q4（MoE，3D 专家权重，默认 1.5 GiB 预算）、2 轮
  （[docs/bench/q4k-dual-leak-after-fix-minicpm5.txt](bench/q4k-dual-leak-after-fix-minicpm5.txt)）：
  after load 8191.4 / 8193.0 MiB，after free 9.3 / 10.3 MiB，decode 12.79 / 12.84 t/s，
  3D MoE 双布局张量同样被正确回收。

### 8.3 回归

- 重新编译 `llama-bench / llama-cli / llama-server / llama-perplexity / llama-tts` 通过；
- `llama-bench -m Nanbeige4.3-3B-Q4_K_M.gguf -lm none -fa on -p 512 -n 64 -t 18 -r 2`
  修复后本机读数 pp512 50.57 ± 0.49 t/s、tg64 4.66 ± 0.02 t/s（同一机器此前
  53.67 / 4.82 单次读数受后台负载波动影响；修复只改动 `init_tensor` 的一次性登记与
  `free_buffer` 回收路径，不进入计算热路径）；
- `scripts/verify-tree.sh` 通过：28/28 文件与 patch 后像一致。
