#!/bin/bash
# ============================================
# 音频方言识别测试项目 - 快速启动脚本 (uv)
# ============================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 加载共用环境变量
source "$SCRIPT_DIR/env.sh"

echo "============================================"
echo "  音频方言识别测试工具 (FunASR)"
echo "  模型: Fun-ASR-Nano / Fun-ASR-MLT-Nano"
echo "============================================"
echo ""

# 检查 uv
if ! command -v uv &> /dev/null; then
    echo "错误: 未找到 uv，请先运行 bash setup_env.sh 安装环境"
    exit 1
fi

# 确保依赖已安装
echo "检查依赖..."
uv sync --quiet

# 创建必要目录
mkdir -p audio_files results logs

# 检查 GPU
echo "检查 GPU 状态..."
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
    echo ""
else
    echo "  未检测到 nvidia-smi，将使用 CPU 推理（速度较慢）"
    echo ""
fi

# 检查音频目录
AUDIO_COUNT=$(find audio_files -type f \( -name "*.wav" -o -name "*.mp3" -o -name "*.flac" -o -name "*.ogg" -o -name "*.m4a" -o -name "*.aac" \) 2>/dev/null | wc -l | tr -d ' ')
echo "音频文件目录: $SCRIPT_DIR/audio_files"
echo "找到音频文件: $AUDIO_COUNT 个"
echo ""

if [ "$AUDIO_COUNT" -eq 0 ]; then
    echo "提示: 请先将待测试的音频文件放入 audio_files/ 目录中"
    echo "支持格式: .wav .mp3 .flac .ogg .m4a .aac"
    echo ""
    echo "放入文件后，运行:"
    echo "  uv run python run_test.py"
else
    echo "开始运行测试..."
    echo ""
    uv run python run_test.py "$@"
fi
