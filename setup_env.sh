#!/bin/bash
# ============================================
# 开发机器环境部署脚本 (基于 uv)
#
# 功能:
#   1. 安装 uv（如果未安装）
#   2. 使用 uv 安装 Python 3.10+（自动管理）
#   3. 检查系统环境（CUDA、GPU）
#   4. 使用 uv 同步依赖
#   5. 下载模型权重
#   6. 验证安装
#
# 用法:
#   bash setup_env.sh
# ============================================

set -e

# 加载共用环境变量（PATH、虚拟环境路径、镜像源等）
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo ""
echo "============================================"
echo "  音频方言识别测试工具 - 环境部署 (uv)"
echo "============================================"
echo ""

# ============================================
# 第1步: 安装/检查 uv
# ============================================
echo -e "${YELLOW}[1/6] 检查 uv 包管理器...${NC}"

if command -v uv &> /dev/null; then
    UV_VERSION=$(uv --version 2>&1)
    echo -e "  ${GREEN}✓${NC} 已检测到 uv: $UV_VERSION"
else
    echo "  uv 未检测到，正在安装..."
    if curl -LsSf https://astral.sh/uv/install.sh | sh; then
        export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

        if command -v uv &> /dev/null; then
            UV_VERSION=$(uv --version 2>&1)
            echo -e "  ${GREEN}✓${NC} 安装成功: $UV_VERSION"
        else
            echo -e "  ${RED}✗ uv 安装路径未找到，请手动将 ~/.local/bin 加入 PATH${NC}"
            exit 1
        fi
    else
        echo -e "  ${RED}✗ uv 下载失败（网络或 SSL 问题）${NC}"
        echo -e "  ${YELLOW}提示: 请尝试手动安装: curl -LsSf https://astral.sh/uv/install.sh | sh${NC}"
        exit 1
    fi
fi
echo ""

# ============================================
# 第2步: 安装 Python 3.10（uv 管理）
# ============================================
echo -e "${YELLOW}[2/6] 准备 Python 3.10 环境...${NC}"

# 检查系统 Python 版本
SYS_PYTHON_VER=""
if command -v python3 &> /dev/null; then
    SYS_PYTHON_VER=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>/dev/null || echo "")
fi

if [ -n "$SYS_PYTHON_VER" ]; then
    echo -e "  系统 Python: $SYS_PYTHON_VER"
fi

# 用 uv 安装 Python 3.10（如果系统版本不满足要求）
echo "  使用 uv 安装/确认 Python 3.10..."
uv python install 3.10
echo -e "  ${GREEN}✓${NC} Python 3.10 已就绪（由 uv 管理）"
echo ""

# ============================================
# 第3步: 检查 CUDA/GPU 环境
# ============================================
echo -e "${YELLOW}[3/6] 检查 CUDA/GPU 环境...${NC}"

DRIVER_VER=""
# 检查 GPU & 驱动
if command -v nvidia-smi &> /dev/null; then
    DRIVER_VER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ')
    echo -e "  ${GREEN}✓${NC} GPU 信息:"
    nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader | while read line; do
        echo "    $line"
    done

    # 检查驱动版本是否支持现代 PyTorch CUDA
    DRIVER_MAJOR=$(echo "$DRIVER_VER" | cut -d. -f1)
    if [ "$DRIVER_MAJOR" -lt 520 ] 2>/dev/null; then
        echo ""
        echo -e "  ${YELLOW}⚠ 驱动版本 $DRIVER_VER 较旧${NC}"
        echo -e "  ${YELLOW}  PyTorch 2.x GPU 加速需要驱动 >= 520（CUDA 11.8+）${NC}"
        echo -e "  ${YELLOW}  当前将以 CPU 模式运行，仍可正常测试，但速度较慢${NC}"
        echo ""
        echo -e "  ${YELLOW}  如需 GPU 加速，请升级驱动:${NC}"
        echo -e "  ${YELLOW}    sudo apt install nvidia-driver-535  (Ubuntu/Debian)${NC}"
        echo -e "  ${YELLOW}    sudo yum install nvidia-driver-535  (CentOS/RHEL)${NC}"
    else
        echo -e "  ${GREEN}✓${NC} 驱动版本 $DRIVER_VER 支持 GPU 加速"
    fi
else
    echo -e "  ${YELLOW}⚠${NC} 未检测到 nvidia-smi，将以 CPU 模式运行"
fi

# 检查 CUDA toolkit
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version 2>&1 | grep "release" | awk '{print $6}' | tr -d ',')
    echo -e "  ${GREEN}✓${NC} CUDA Toolkit: $CUDA_VERSION"
fi
echo ""

# ============================================
# 第4步: 使用 uv 同步依赖
# ============================================
echo -e "${YELLOW}[4/6] 使用 uv 安装依赖...${NC}"
echo -e "  虚拟环境路径: ${UV_PROJECT_ENVIRONMENT}"
echo -e "  缓存路径: ${UV_CACHE_DIR}"

uv sync --python 3.10 --link-mode copy

echo -e "  ${GREEN}✓${NC} 依赖安装完成"
echo ""

# ============================================
# 第5步: 下载模型权重
# ============================================
echo -e "${YELLOW}[5/6] 下载模型权重...${NC}"
echo "  模型将通过 ModelScope 自动下载并缓存"
echo ""

uv run python << 'PYEOF'
import sys

def download_and_verify(model_id, model_name):
    """下载模型并验证 FunASRNano 能正确加载"""
    print(f"  [{model_name}] 下载模型: {model_id}")
    try:
        from modelscope import snapshot_download
        local_path = snapshot_download(model_id)
        print(f"  [{model_name}] 本地路径: {local_path}")
    except Exception as e:
        print(f"  ✗ {model_name} 下载失败: {str(e)}")
        return False

    try:
        from modelscope import snapshot_download
        local_path = snapshot_download(model_id)
        print(f"  [{model_name}] 本地路径: {local_path}")
    except Exception as e:
        print(f"  ✗ {model_name} 下载失败: {str(e)}")
        return False

    try:
        from funasr.models.fun_asr_nano.model import FunASRNano  # noqa: F401
        from funasr import AutoModel
        model = AutoModel(model=local_path, trust_remote_code=True, device="cpu", disable_update=True)
        print(f"  ✓ {model_name} 验证成功")
        del model
    except Exception as e:
        print(f"  ⚠ {model_name} 加载验证失败: {str(e)}")

    return True

print("")
success = True

if not download_and_verify("FunAudioLLM/Fun-ASR-Nano-2512", "Fun-ASR-Nano"):
    success = False
print("")
if not download_and_verify("FunAudioLLM/Fun-ASR-MLT-Nano-2512", "Fun-ASR-MLT-Nano"):
    success = False

if not success:
    print("\n  模型下载失败，请检查网络后重试")
    sys.exit(1)

print("\n  所有模型准备完成！")
PYEOF

if [ $? -ne 0 ]; then
    echo -e "  ${RED}✗ 模型下载过程中出现错误${NC}"
    echo "  请检查网络连接后重新运行: bash setup_env.sh"
    exit 1
fi

echo -e "  ${GREEN}✓${NC} 模型权重就绪"
echo ""

# ============================================
# 第6步: 验证安装 & 初始化目录
# ============================================
echo -e "${YELLOW}[6/6] 验证安装 & 初始化目录...${NC}"

# 创建目录
mkdir -p audio_files results logs

# 验证核心包
uv run python << 'PYEOF'
import sys
print(f"  ✓ Python {sys.version.split()[0]}")

# 检查 torch
try:
    import torch
    gpu_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if gpu_available else 0
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else "N/A"
    print(f"  ✓ PyTorch {torch.__version__}")
    if gpu_available:
        print(f"  ✓ CUDA 可用: {gpu_count} GPU(s) - {gpu_name}")
    else:
        print(f"  ⚠ CUDA 不可用，将以 CPU 模式运行（仍可正常测试）")
except ImportError:
    print("  ✗ PyTorch 未安装")

# 检查 funasr
try:
    import funasr
    print(f"  ✓ FunASR {funasr.__version__}")
except ImportError:
    print("  ✗ FunASR 未安装")

# 检查 librosa
try:
    import librosa
    print(f"  ✓ librosa {librosa.__version__}")
except ImportError:
    print("  ✗ librosa 未安装")

# 检查 yaml
try:
    import yaml
    print(f"  ✓ PyYAML 已安装")
except ImportError:
    print("  ✗ PyYAML 未安装")
PYEOF

echo -e "  ${GREEN}✓${NC} 目录结构已初始化"
echo ""

# ============================================
# 完成
# ============================================
echo "============================================"
echo -e "  ${GREEN}✓ 环境部署完成！${NC}"
echo "============================================"
echo ""
echo "接下来的步骤:"
echo ""
echo "  1. 将音频文件放入 audio_files/ 目录"
echo "     支持格式: .wav .mp3 .flac .ogg .m4a .aac"
echo ""
echo "  2. 运行测试:"
echo "     uv run python run_test.py"
echo ""
echo "  3. 查看结果:"
echo "     ls results/"
echo "     cat results/*.json"
echo ""
echo "  可选参数:"
echo "     uv run python run_test.py --audio-dir /path/to/audio"
echo "     uv run python run_test.py --output-dir /path/to/output"
echo ""
