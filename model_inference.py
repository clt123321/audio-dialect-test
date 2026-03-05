"""
模型推理模块
负责加载 FunASR 多模态模型并对音频文件进行方言识别/翻译

支持模型:
  - Fun-ASR-Nano-2512
  - Fun-ASR-MLT-Nano-2512
"""

import logging
import time
import traceback
import sys
import os
from pathlib import Path
from typing import Optional

import torch
from funasr import AutoModel

# 针对 Fun-ASR-Nano-2512 的特殊处理：
# 1. 该模型已内置在 funasr 1.3.1+ 中，但由于内部 bug，import ctc 容易失败
# 2. 我们通过补全 sys.path 并手动 import 来触发类注册
try:
    import funasr
    funasr_path = os.path.dirname(funasr.__file__)
    nano_path = os.path.join(funasr_path, "models", "fun_asr_nano")
    if os.path.exists(nano_path) and nano_path not in sys.path:
        sys.path.append(nano_path)
    from funasr.models.fun_asr_nano.model import FunASRNano  # noqa: F401
except Exception as e:
    # 这里不需要打印到 logger，因为 logger 还没初始化完，用 print 或直接 ignore
    pass

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)


def resolve_device(device: str) -> str:
    """
    解析设备配置，CUDA 不可用时自动回退到 CPU

    Args:
        device: 配置中的设备字符串，如 "cuda:0", "cpu", "auto"

    Returns:
        实际使用的设备字符串
    """
    if device == "cpu":
        return "cpu"

    if not torch.cuda.is_available():
        logger.warning(
            f"配置设备为 {device}，但 CUDA 不可用（驱动版本过低或未安装），自动回退到 CPU"
        )
        return "cpu"

    # 检查指定的 GPU 编号是否存在
    if device.startswith("cuda:"):
        gpu_id = int(device.split(":")[1])
        if gpu_id >= torch.cuda.device_count():
            logger.warning(
                f"GPU {gpu_id} 不存在（共 {torch.cuda.device_count()} 个），回退到 cuda:0"
            )
            return "cuda:0"

    return device


class AudioDialectTranslator:
    """音频方言翻译器 - 使用 FunASR 模型识别方言并转为文本"""

    def __init__(self, model_config: dict):
        """
        初始化翻译器

        Args:
            model_config: 单个模型的配置字典
        """
        self.model_config = model_config
        self.model_name = model_config["name"]
        self.inference_config = model_config.get("inference", {})
        self.vad_config = model_config.get("vad", {})
        self.model = None
        self.actual_device = None
        self._load_model()

    def _load_model(self):
        """加载 FunASR 模型"""
        model_dir = self.model_config["model_dir"]
        device = self.model_config.get("device", "cuda:0")
        trust_remote_code = self.model_config.get("trust_remote_code", True)

        # 自动检测并回退设备
        self.actual_device = resolve_device(device)

        logger.info(f"正在加载模型: {self.model_name} ({model_dir})")
        logger.info(f"设备: {self.actual_device}" + (f" (配置为 {device})" if self.actual_device != device else ""))

        start_time = time.time()

        # 根据是否启用 VAD 加载模型
        vad_enabled = self.vad_config.get("enabled", False)

        if vad_enabled:
            vad_model = self.vad_config.get("vad_model", "fsmn-vad")
            max_seg_time = self.vad_config.get("max_single_segment_time", 30000)
            logger.info(f"启用 VAD: {vad_model}, 最大分段时长: {max_seg_time}ms")

            self.model = AutoModel(
                model=model_dir,
                trust_remote_code=trust_remote_code,
                vad_model=vad_model,
                vad_kwargs={"max_single_segment_time": max_seg_time},
                device=self.actual_device,
                disable_update=True,
            )
        else:
            self.model = AutoModel(
                model=model_dir,
                trust_remote_code=trust_remote_code,
                device=self.actual_device,
                disable_update=True,
            )

        load_time = time.time() - start_time
        self.model_load_time = round(load_time, 2)
        logger.info(f"模型 {self.model_name} 加载完成，耗时: {load_time:.2f}秒")

    def transcribe(self, audio_path: str) -> dict:
        """
        对单个音频文件进行方言识别

        Args:
            audio_path: 音频文件路径

        Returns:
            包含识别结果和耗时的字典
        """
        result = {
            "audio_file": str(audio_path),
            "file_name": Path(audio_path).name,
            "model_name": self.model_name,
            "transcription": "",
            "error": None,
            "inference_time_seconds": 0.0,
        }

        try:
            logger.info(f"[{self.model_name}] 正在处理: {Path(audio_path).name}")

            # 构建 generate 参数
            # 注意：某些模型在 VAD 模式下对 input 是 list 还是 str 非常敏感，单个文件建议直接传路径
            generate_kwargs = {
                "input": audio_path,
                "cache": {},
                "batch_size": self.inference_config.get("batch_size", 1),
            }

            # 针对 FunASR 1.3.1 的 Bug 修复：开启 VAD 时禁用内部合并，防止 KeyError: 0
            if self.vad_config.get("enabled", False):
                generate_kwargs["merge_vad"] = False

            # 添加可选参数
            language = self.inference_config.get("language")
            if language and language != "auto":
                generate_kwargs["language"] = language

            hotwords = self.inference_config.get("hotwords", [])
            if hotwords:
                generate_kwargs["hotwords"] = hotwords

            itn = self.inference_config.get("itn")
            if itn is not None:
                generate_kwargs["itn"] = itn

            # 推理计时
            start_time = time.time()
            try:
                res = self.model.generate(**generate_kwargs)
            except Exception as e:
                # 针对 FunASR 1.3.1 内部的 KeyError: 0 或其他 VAD 导致的崩溃进行彻底重试
                if self.vad_config.get("enabled", False):
                    logger.warning(f"[{self.model_name}] VAD 推理失败 ({type(e).__name__}: {e})，尝试禁用 VAD 模式重试...")
                    fallback_kwargs = {
                        "input": audio_path,
                        "cache": {},
                        "batch_size": 1,
                    }
                    # 继承原有的关键参数，但剔除 VAD 相关
                    if language and language != "auto":
                        fallback_kwargs["language"] = language
                    if hotwords:
                        fallback_kwargs["hotwords"] = hotwords
                    if itn is not None:
                        fallback_kwargs["itn"] = itn
                    
                    res = self.model.generate(**fallback_kwargs)
                else:
                    raise e
            
            inference_time = time.time() - start_time

            # 提取识别文本 (兼容多种返回格式，并支持合并多段 VAD 结果)
            transcription = ""
            if isinstance(res, list) and len(res) > 0:
                # 检查是否为多段 VAD 结果列表 (merge_vad=False 时的格式)
                if all(isinstance(item, dict) and "text" in item for item in res):
                    transcription = "".join([item.get("text", "") for item in res])
                else:
                    item = res[0]
                    if isinstance(item, dict):
                        transcription = item.get("text", "")
                    else:
                        transcription = str(item)
            elif isinstance(res, dict):
                transcription = res.get("text", "")

            result["transcription"] = transcription.strip()
            result["inference_time_seconds"] = round(inference_time, 4)

            logger.info(
                f"[{self.model_name}] 完成: {Path(audio_path).name} | "
                f"耗时: {inference_time:.2f}s | "
                f"结果: {transcription.strip()[:80]}..."
            )

        except Exception as e:
            logger.error(
                f"[{self.model_name}] 处理失败: {Path(audio_path).name} | "
                f"错误类型: {type(e).__name__} | 错误: {str(e)}\n"
                f"完整堆栈:\n{traceback.format_exc()}"
            )
            result["error"] = str(e)

        return result

    def batch_transcribe(self, audio_paths: list) -> list:
        """
        批量处理音频文件

        Args:
            audio_paths: 音频文件路径列表

        Returns:
            结果列表
        """
        results = []
        total = len(audio_paths)

        for idx, audio_path in enumerate(audio_paths, 1):
            logger.info(f"[{self.model_name}] [{idx}/{total}] 开始处理...")
            result = self.transcribe(audio_path)
            result["index"] = idx
            results.append(result)

        return results
