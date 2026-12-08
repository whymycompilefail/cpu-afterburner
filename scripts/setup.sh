#!/usr/bin/env bash
# 编译本仓库自带的 llama.cpp。
#
#   bash scripts/setup.sh                      # 构建目录 llama.cpp/build
#   BUILD=/d/build-cpu bash scripts/setup.sh    # 构建目录放别处（多个项目共用）
#
# 源码就在 llama.cpp/ 里：**不用联网，不用 clone 上游，不用打 patch**。
# 这棵树 = 上游 e351231（2026-09-25）+ patches/cpu-afterburner.patch，逐字节等价。
# 想自己核这件事（而不是信这句话），跑 scripts/verify-tree.sh。
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$HERE/llama.cpp"
BUILD="${BUILD:-$SRC/build}"

[ -f "$SRC/CMakeLists.txt" ] || {
    echo "找不到源码树: $SRC" >&2
    echo "它应该随仓库一起来。如果你是下载 zip 或用了 sparse-checkout，确认 llama.cpp/ 在里面。" >&2
    exit 2
}

# 编译器：clang 优先。同一份源码、同一台机器实测（GGML_NATIVE=ON）：
#   Q4_K_M prefill pp512 +13.4%，Q8_0 prefill +6.2%，decode 基本持平。
# MSVC 的 /O2 不做 FMA 收缩，瓶颈在 GEMM 的 prefill 上明显吃亏。
# 想强制指定：CC=gcc CXX=g++ bash scripts/setup.sh
CC_OPT=()
if [ -z "${CC:-}" ]; then
    if command -v clang >/dev/null 2>&1 && command -v clang++ >/dev/null 2>&1; then
        CC=clang
        CXX=clang++
    elif [ -x "/c/Program Files/LLVM/bin/clang.exe" ]; then
        # Windows 默认安装位置不在 PATH 里，直接指过去
        CC="/c/Program Files/LLVM/bin/clang"
        CXX="/c/Program Files/LLVM/bin/clang++"
    else
        echo "提示：没找到 clang，退回 CMake 默认编译器（Windows 上是 MSVC，prefill 慢 6~13%）。"
    fi
fi
if [ -n "${CC:-}" ]; then
    CC_OPT=("-DCMAKE_C_COMPILER=$CC" "-DCMAKE_CXX_COMPILER=${CXX:-$CC}")
fi

# Windows 上最大的坑：MSVC 的 INCLUDE / LIB 只在「x64 Native Tools Command Prompt」
# 或 vcvars64.bat 里才有。clang 也用同一套 VS 头文件和链接器，所以两者都需要。
# 在普通 shell 里直接 cmake 会挂在
#   ggml.h(211) fatal error C1083: 无法打开 stdbool.h
# 报错位置看起来像源码问题，其实是环境变量没设。
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    if [ -z "${INCLUDE:-}" ]; then
        echo "错误：INCLUDE 为空 —— 当前不是 VS 工具链环境。" >&2
        echo "      clang 和 MSVC 都要用 VS 的头文件与链接器。请先执行：" >&2
        echo '       call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"' >&2
        exit 2
    fi
    ;;
esac

echo "=== 配置 ($SRC -> $BUILD, 编译器 ${CC:-默认})"
# GGML_NATIVE=ON 是故意的：让编译器按本机 CPU 生成指令。关掉能跑但会慢一截，
# 然后你会以为是 patch 没用。GGML_AVX_VNNI 保持默认关（见 docs/pitfalls.md）。
cmake -S "$SRC" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    ${CC_OPT[@]+"${CC_OPT[@]}"} \
    -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
    -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=OFF

echo "=== 编译"
# llama-tts 一定要编：TTS 那 4 个文件的改动只有这个 target 会走到。
cmake --build "$BUILD" --target llama-server llama-bench llama-tts -j

echo
echo "=== 完成。产物在 $BUILD/bin/"
echo "    llama-server  —— LLM 推理"
echo "    llama-tts     —— Qwen3-TTS 合成（@spk= / @seed= 控制行）"
echo
echo "    想看瓶颈：GGML_OPPROF=1 ./llama-server ... （退出时打 per-op 表）"
