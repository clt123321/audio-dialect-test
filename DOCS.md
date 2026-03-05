# Fun-ASR 模型参数说明文档

本说明文档针对项目中使用的 `Fun-ASR-Nano` 和 `Fun-ASR-MLT-Nano` 模型参数进行调查和解释。

## 1. 核心推理参数 (Inference Parameters)

| 参数名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `language` | String | 目标识别语言。MLT 版本支持 31 种语言（如 `中文`、`英文`、`粤语`、`日文`等）。设置正确的语言可以大幅降低误报率（如防止方言被识别为外语）。 |
| `itn` | Boolean | 逆文本标准化 (Inverse Text Normalization)。设为 `true` 时，会将口语化的表达转换为书面形式（例如：“三点钟” -> “3:00”）。 |
| `hotwords` | List | 热词列表。可以传入特定领域的词汇（如产品名、人名、专业术语），提高这些词在识别中的权重。 |
| `batch_size` | Integer | 推理批大小。默认为 1。在 GPU 资源充足时增加该值可提高批量测试效率。 |

## 2. VAD 配置 (Voice Activity Detection)

VAD 用于检测音频中的有效语音片段，并对长音频进行自动切分。

| 参数名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `enabled` | Boolean | 是否启用 VAD。**强烈建议对超过 30 秒的音频开启此功能**，以防止模型产生幻觉（重复输出乱码）并降低内存消耗。 |
| `vad_model` | String | VAD 模型名称。默认使用 `fsmn-vad`，这是 FunASR 推荐的高效轻量级 VAD。 |
| `max_single_segment_time` | Integer | 单个切片的最大时长（毫秒）。默认 30000 (30秒)。 |

## 3. 模型加载配置 (Model Loading)

| 参数名 | 类型 | 说明 |
| :--- | :--- | :--- |
| `device` | String | 运行设备。如 `cuda:0` (显卡) 或 `cpu`。 |
| `trust_remote_code` | Boolean | 是否信任远程代码。由于 Nano 系列模型已内置于 `funasr` 库，建议设为 `false` 以避免因网络问题导致的加载失败。 |
| `disable_update` | Boolean | 禁用版本检查。设为 `true` 可以防止在内网环境下因无法连接 GitHub 检查更新而导致的启动卡顿。 |

## 4. 常见问题排查建议

*   **识别为外语/乱码**：检查 `language` 参数是否锁定为 `中文`；同时检查音频质量（是否有长背景音或底噪），建议开启 `vad`。
*   **重复幻觉**：如果音频最后出现了大量重复的词（如你之前遇到的日语重复），通常是由于 `vad: enabled: false` 导致的，开启 VAD 可解决。
