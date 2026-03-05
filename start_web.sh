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

# 按照 KML 平台配置，锁定 20067 端口
export GRADIO_SERVER_PORT=20067

echo "正在检查端口 $GRADIO_SERVER_PORT 是否被占用..."
# 尝试杀掉占用该端口的旧进程（兼容没有 ss/netstat 的环境）
# 20067 的十六进制是 4E63
OLD_PID=$(grep ":4E63" /proc/net/tcp 2>/dev/null | awk '{print $10}' | head -n 1)
if [ -n "$OLD_PID" ] && [ "$OLD_PID" != "0" ]; then
    echo "发现旧进程 PID: $OLD_PID，正在清理..."
    kill -9 "$OLD_PID" 2>/dev/null || true
    sleep 2
fi

# 兜底：根据脚本名清理
pkill -f "python app.py" || true
sleep 1

echo "正在启动音频方言识别 Web 服务..."
echo "访问地址: http://0.0.0.0:$GRADIO_SERVER_PORT"

# 设置环境变量，提升在反向代理下的稳定性
export GRADIO_ALLOW_CORS=true
export GRADIO_SERVER_NAME="0.0.0.0"

# 使用 uv 运行 app.py
uv run python app.py
