import gradio as gr
import logging
import sys
import yaml
from pathlib import Path
from model_inference import AudioDialectTranslator

# 设置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# 全局变量存储模型
models = {}

def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    if not Path(config_path).exists():
        logger.error(f"配置文件 {config_path} 不存在")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def init_models():
    """初始化所有配置的模型"""
    global models
    config = load_config()
    
    # 筛选我们需要对比的两个特定模型
    target_models = ["Fun-ASR-Nano", "Fun-ASR-MLT-Nano"]
    
    for model_config in config.get("models", []):
        name = model_config.get("name")
        # 如果配置中有别名或包含特定关键词，我们可以灵活匹配
        # 这里假设 config.yaml 中的 name 包含 "Fun-ASR-Nano" 或 "Fun-ASR-MLT-Nano"
        if any(target in name for target in target_models):
            logger.info(f"正在初始化模型: {name} ...")
            try:
                # 实例化翻译器
                translator = AudioDialectTranslator(model_config)
                models[name] = translator
                logger.info(f"模型 {name} 加载成功")
            except Exception as e:
                logger.error(f"模型 {name} 加载失败: {e}")

def transcribe_audio(audio_path):
    """
    处理上传的音频文件
    """
    if not audio_path:
        return "请上传音频文件", "请上传音频文件"
    
    results = []
    # 我们期望按顺序返回两个模型的结果：Fun-ASR-Nano 和 Fun-ASR-MLT-Nano
    # 为了确定的顺序，我们显式指定查找键
    # 注意：需确保 config.yaml 中的 name 字段与此匹配，或者包含这些字符串
    
    # 查找 Fun-ASR-Nano 的模型
    nano_model = next((m for name, m in models.items() if "Fun-ASR-Nano" in name and "MLT" not in name), None)
    # 查找 Fun-ASR-MLT-Nano 的模型
    mlt_model = next((m for name, m in models.items() if "Fun-ASR-MLT-Nano" in name), None)
    
    target_instances = [nano_model, mlt_model]
    
    outputs = []
    
    for model in target_instances:
        if model is None:
            outputs.append("模型未加载或配置错误")
            continue
            
        try:
            # 调用 transcribe 方法
            # model_inference.py 中的 transcribe 返回一个 dict
            res = model.transcribe(audio_path)
            
            if res.get("error"):
                outputs.append(f"识别出错: {res['error']}")
            else:
                text = res.get("transcription", "")
                time_cost = res.get("inference_time_seconds", 0)
                outputs.append(f"{text}\n\n(耗时: {time_cost}s)")
        except Exception as e:
            logger.error(f"推理异常: {e}")
            outputs.append(f"系统错误: {str(e)}")
            
    return outputs[0], outputs[1]

# 初始化模型
print("正在启动服务并加载模型，请稍候...")
init_models()

# 创建 Gradio 界面
with gr.Blocks(title="音频方言识别对比测试") as demo:
    gr.Markdown("""
    # 🎙️ 音频方言识别对比测试
    
    上传一段音频，对比 **Fun-ASR-Nano** 与 **Fun-ASR-MLT-Nano** 两个模型的识别结果。
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(type="filepath", label="上传或录制音频")
            submit_btn = gr.Button("开始识别", variant="primary")
        
        with gr.Column(scale=1):
            with gr.Group():
                gr.Markdown("### Fun-ASR-Nano-2512 结果")
                output_nano = gr.Textbox(label="识别文本", lines=5, show_label=False)
            
            with gr.Group():
                gr.Markdown("### Fun-ASR-MLT-Nano-2512 结果")
                output_mlt = gr.Textbox(label="识别文本", lines=5, show_label=False)

    submit_btn.click(
        fn=transcribe_audio,
        inputs=audio_input,
        outputs=[output_nano, output_mlt]
    )

if __name__ == "__main__":
    import os
    # 按照 KML 平台预期，锁定 20067 端口
    port = int(os.environ.get("GRADIO_SERVER_PORT", "20067"))
    
    print(f"Gradio 正在启动，监听端口: {port}")
    
    demo.queue().launch(
        server_name="0.0.0.0", 
        server_port=port,
        show_error=True,
        root_path=os.environ.get("GRADIO_ROOT_PATH", ""),
        allowed_paths=["./"]
    )
