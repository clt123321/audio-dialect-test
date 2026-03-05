# 音频方言识别测试工具

## 项目简介
本工具用于自动化评估和对比不同语音识别模型（特别是 FunASR 模型）的表现。支持命令行批量测试和 Web 界面交互测试。

## 目录结构
- `run_test.py`: 命令行批量测试脚本
- `model_inference.py`: 核心推理逻辑
- `app.py`: Web 应用（Gradio）
- `config.yaml`: 配置文件（模型、路径等）
- `setup_env.sh`: 环境部署脚本
- `start_web.sh`: Web 服务启动脚本

## 环境准备

### 1. 安装依赖
```bash
# 自动安装环境和下载模型
bash setup_env.sh
```

### 2. 启动 Web 服务 (交互式测试)
```bash
# 启动 Gradio 前端
bash start_web.sh
```
启动后访问 `http://localhost:7860`，上传音频即可对比 `Fun-ASR-Nano` 和 `Fun-ASR-MLT-Nano` 的识别结果。

### 3. 命令行批量测试
```bash
# 将音频放入 audio_files/ 目录后运行
uv run python run_test.py
```
结果将保存在 `results/` 目录。
