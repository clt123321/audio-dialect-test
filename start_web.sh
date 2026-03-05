#!/bin/bash
# ============================================
# 启动 Web 服务 (Gradio)
# ============================================

# 确保脚本在当前目录执行
cd "$(dirname "$0")"

# 加载共用环境变量
source "$(dirname "$0")/env.sh"

# 确保能找到当前目录下的模块
export PYTHONPATH=$PYTHONPATH:$(pwd)

echo "正在启动音频方言识别 Web 服务..."
# 按照 KML 平台配置，锁定 20067 端口
export GRADIO_SERVER_PORT=20067
echo "访问地址: http://0.0.0.0:$GRADIO_SERVER_PORT"

# 设置环境变量，提升在反向代理下的稳定性
export GRADIO_ALLOW_CORS=true
export GRADIO_SERVER_NAME="0.0.0.0"

# 使用 uv 运行 app.py
uv run python app.py
