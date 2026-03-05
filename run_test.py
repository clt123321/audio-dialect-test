"""
音频方言识别测试主脚本

功能:
  1. 批量读取音频文件
  2. 依次使用多个 FunASR 模型进行方言识别
  3. 记录每条音频的处理时间
  4. 对比多模型结果，保存为 JSON 和 CSV 格式

用法:
  uv run python run_test.py
  uv run python run_test.py --config custom_config.yaml
  uv run python run_test.py --audio-dir /path/to/audio --output-dir /path/to/output
"""

import argparse
import csv
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import yaml

from model_inference import AudioDialectTranslator

# ============================================
# 日志配置
# ============================================
def setup_logging(log_dir: str = "./logs"):
    """配置日志系统"""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = Path(log_dir) / f"test_run_{timestamp}.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logging.getLogger(__name__)


# ============================================
# 工具函数
# ============================================
def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def scan_audio_files(input_dir: str, supported_formats: list) -> list:
    """
    扫描目录中的音频文件

    Args:
        input_dir: 音频文件目录
        supported_formats: 支持的音频格式列表

    Returns:
        排序后的音频文件路径列表
    """
    audio_dir = Path(input_dir)
    if not audio_dir.exists():
        raise FileNotFoundError(f"音频目录不存在: {input_dir}")

    audio_files = []
    for fmt in supported_formats:
        audio_files.extend(audio_dir.glob(f"*{fmt}"))
        # 也搜索大写扩展名
        audio_files.extend(audio_dir.glob(f"*{fmt.upper()}"))

    # 去重并排序
    audio_files = sorted(set(audio_files))
    return [str(f) for f in audio_files]


def save_results_json(all_model_results: dict, output_path: str):
    """保存所有模型结果为 JSON 格式"""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_model_results, f, ensure_ascii=False, indent=2)


def save_results_csv(all_model_results: dict, output_path: str):
    """
    保存所有模型结果为 CSV 格式
    每个音频一行，包含所有模型的识别结果和耗时
    """
    if not all_model_results.get("models"):
        return

    model_names = [m["model_name"] for m in all_model_results["models"]]

    # 构建表头
    fieldnames = ["index", "file_name", "audio_file"]
    for name in model_names:
        fieldnames.append(f"{name}_transcription")
        fieldnames.append(f"{name}_time(s)")
        fieldnames.append(f"{name}_error")

    # 构建行数据：以第一个模型的结果数量为基准
    first_model_results = all_model_results["models"][0]["results"]
    rows = []

    for i, first_result in enumerate(first_model_results):
        row = {
            "index": first_result.get("index", i + 1),
            "file_name": first_result["file_name"],
            "audio_file": first_result["audio_file"],
        }
        # 填充每个模型的结果
        for model_data in all_model_results["models"]:
            name = model_data["model_name"]
            if i < len(model_data["results"]):
                r = model_data["results"][i]
                row[f"{name}_transcription"] = r.get("transcription", "")
                row[f"{name}_time(s)"] = r.get("inference_time_seconds", "")
                row[f"{name}_error"] = r.get("error", "")
            else:
                row[f"{name}_transcription"] = ""
                row[f"{name}_time(s)"] = ""
                row[f"{name}_error"] = ""
        rows.append(row)

    with open(output_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def compute_model_summary(model_name: str, results: list, model_load_time: float) -> dict:
    """计算单个模型的汇总统计"""
    successful = [r for r in results if r["error"] is None]
    failed = [r for r in results if r["error"] is not None]
    inference_times = [r["inference_time_seconds"] for r in successful]

    return {
        "model_name": model_name,
        "total_files": len(results),
        "successful": len(successful),
        "failed": len(failed),
        "model_load_time_seconds": model_load_time,
        "total_inference_time_seconds": round(sum(inference_times), 4) if inference_times else 0,
        "avg_inference_time_seconds": round(
            sum(inference_times) / len(inference_times), 4
        ) if inference_times else 0,
        "min_inference_time_seconds": round(min(inference_times), 4) if inference_times else 0,
        "max_inference_time_seconds": round(max(inference_times), 4) if inference_times else 0,
    }


# ============================================
# 主流程
# ============================================
def run_test(config: dict, logger: logging.Logger):
    """
    运行测试主流程：依次测试所有配置的模型

    Args:
        config: 配置字典
        logger: 日志记录器
    """
    # 1. 扫描音频文件
    audio_config = config["audio"]
    audio_files = scan_audio_files(
        audio_config["input_dir"],
        audio_config["supported_formats"],
    )

    if not audio_files:
        logger.warning(f"未在 {audio_config['input_dir']} 中找到音频文件！")
        logger.info(f"支持的格式: {audio_config['supported_formats']}")
        sys.exit(1)

    logger.info(f"找到 {len(audio_files)} 个音频文件")
    for f in audio_files:
        logger.info(f"  - {Path(f).name}")

    # 2. 依次测试每个模型
    models_config = config["models"]
    all_model_data = []
    total_start = time.time()

    for model_idx, model_config in enumerate(models_config, 1):
        model_name = model_config["name"]
        logger.info("")
        logger.info("=" * 60)
        logger.info(f"[{model_idx}/{len(models_config)}] 开始测试模型: {model_name}")
        logger.info(f"  模型路径: {model_config['model_dir']}")
        logger.info(f"  设备: {model_config.get('device', 'cuda:0')}")
        logger.info(f"  语言: {model_config.get('inference', {}).get('language', '中文')}")
        logger.info(f"  VAD: {'启用' if model_config.get('vad', {}).get('enabled') else '关闭'}")
        logger.info("=" * 60)

        # 加载模型
        try:
            translator = AudioDialectTranslator(model_config)
        except Exception as e:
            logger.error(f"模型 {model_name} 加载失败: {str(e)}")
            all_model_data.append({
                "model_name": model_name,
                "model_dir": model_config["model_dir"],
                "summary": {
                    "model_name": model_name,
                    "error": f"模型加载失败: {str(e)}",
                },
                "results": [],
            })
            continue

        # 批量推理
        results = translator.batch_transcribe(audio_files)

        # 汇总统计
        summary = compute_model_summary(
            model_name, results, translator.model_load_time
        )

        # 打印汇总
        logger.info("")
        logger.info(f"--- {model_name} 测试结果汇总 ---")
        logger.info(f"  总文件数: {summary['total_files']}")
        logger.info(f"  成功: {summary['successful']}")
        logger.info(f"  失败: {summary['failed']}")
        logger.info(f"  模型加载耗时: {summary['model_load_time_seconds']}秒")
        logger.info(f"  总推理耗时: {summary['total_inference_time_seconds']}秒")
        logger.info(f"  平均推理耗时: {summary['avg_inference_time_seconds']}秒")
        logger.info(f"  最短推理耗时: {summary['min_inference_time_seconds']}秒")
        logger.info(f"  最长推理耗时: {summary['max_inference_time_seconds']}秒")

        # 打印失败项
        failed = [r for r in results if r["error"] is not None]
        if failed:
            logger.warning(f"  失败文件:")
            for r in failed:
                logger.warning(f"    - {r['file_name']}: {r['error']}")

        all_model_data.append({
            "model_name": model_name,
            "model_dir": model_config["model_dir"],
            "summary": summary,
            "results": results,
        })

        # 释放模型显存
        del translator
        logger.info(f"模型 {model_name} 已释放")

    total_time = time.time() - total_start

    # 3. 总体汇总
    logger.info("")
    logger.info("=" * 60)
    logger.info("全部模型测试完成！")
    logger.info(f"  测试模型数: {len(models_config)}")
    logger.info(f"  测试音频数: {len(audio_files)}")
    logger.info(f"  总耗时: {total_time:.2f}秒")
    logger.info("=" * 60)

    # 4. 构建输出数据
    output_data = {
        "test_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_seconds": round(total_time, 2),
        "audio_count": len(audio_files),
        "model_count": len(models_config),
        "models": all_model_data,
    }

    # 5. 保存结果
    output_config = config["output"]
    output_dir = Path(output_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = output_config.get("file_prefix", "dialect_test")

    if output_config.get("save_json", True):
        json_path = output_dir / f"{prefix}_{timestamp}.json"
        save_results_json(output_data, str(json_path))
        logger.info(f"JSON 结果已保存: {json_path}")

    if output_config.get("save_csv", True):
        csv_path = output_dir / f"{prefix}_{timestamp}.csv"
        save_results_csv(output_data, str(csv_path))
        logger.info(f"CSV 结果已保存: {csv_path}")

    return output_data


# ============================================
# 入口
# ============================================
def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="音频方言识别测试工具（FunASR 多模型对比）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="配置文件路径 (默认: config.yaml)",
    )
    parser.add_argument(
        "--audio-dir",
        type=str,
        default=None,
        help="音频文件目录 (覆盖配置文件中的设置)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="结果输出目录 (覆盖配置文件中的设置)",
    )
    return parser.parse_args()


def main():
    # 设置日志
    logger = setup_logging()

    # 解析参数
    args = parse_args()

    # 加载配置
    config_path = args.config
    if not Path(config_path).exists():
        logger.error(f"配置文件不存在: {config_path}")
        sys.exit(1)

    logger.info(f"加载配置文件: {config_path}")
    config = load_config(config_path)

    # 命令行参数覆盖配置
    if args.audio_dir:
        config["audio"]["input_dir"] = args.audio_dir
    if args.output_dir:
        config["output"]["output_dir"] = args.output_dir

    # 打印配置概览
    logger.info("配置概览:")
    logger.info(f"  音频目录: {config['audio']['input_dir']}")
    logger.info(f"  输出目录: {config['output']['output_dir']}")
    logger.info(f"  待测试模型数: {len(config['models'])}")
    for m in config["models"]:
        logger.info(f"    - {m['name']} ({m['model_dir']})")

    # 运行测试
    run_test(config, logger)


if __name__ == "__main__":
    main()
