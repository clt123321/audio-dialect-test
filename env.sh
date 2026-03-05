#!/bin/bash
# ============================================
# 项目共用环境变量（被所有脚本 source 引用）
# ============================================

# uv 工具路径
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# 虚拟环境放在本地磁盘（避免 Ceph/NFS 网络存储的性能问题）
export UV_PROJECT_ENVIRONMENT="/tmp/audio-dialect-test-venv"
export UV_CACHE_DIR="/tmp/uv-cache"
export UV_LINK_MODE=copy

# 使用国内 PyPI 镜像（内网环境访问官方源可能超时）
export UV_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
