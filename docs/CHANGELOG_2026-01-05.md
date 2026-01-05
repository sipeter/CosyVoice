# CosyVoice 改进工作记录

**日期**: 2026年1月5日  
**分支**: sipeter_change  
**目标**: 将整合包的 Python310 环境和预训练模型与最新 GitHub 源码结合使用

---

## 一、项目背景

将 FunAudioLLM/CosyVoice 整合包中的：
- `Python310/` 完整 Python 环境
- `pretrained_models/` 预训练模型（Fun-CosyVoice3-0.5B, SenseVoiceSmall, wetext）
- `third_party/Matcha-TTS/` 依赖库

与 GitHub 最新源码的 `cosyvoice/` 核心代码结合，实现功能增强和 API 服务。

---

## 二、解决的问题

### 2.1 模块导入问题

**问题**: `ModuleNotFoundError: No module named 'cosyvoice'`

**原因**: Python 路径未包含项目根目录

**解决方案**: 在 `webui.py` 和 `api.py` 开头添加：
```python
import sys
import os
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)
```

---

### 2.2 模型路径问题

**问题**: 程序尝试从 ModelScope 下载模型，而非使用本地已有模型

**原因**: 默认 `model_dir` 参数指向云端路径

**解决方案**: 修改 `CosyVoice` 初始化时的默认模型路径：
```python
model_dir = "pretrained_models/FunAudioLLM/Fun-CosyVoice3-0.5B"
```

---

### 2.3 Matcha-TTS 子模块问题

**问题**: `.git` 文件格式错误导致子模块无法识别

**解决方案**: 从整合包复制完整的 `third_party/Matcha-TTS/` 目录

---

### 2.4 WebUI 重写

基于整合包的 `webui.py` 进行重写，适配新版源码 API：

**主要功能**:
- ✅ ASR 自动识别参考音频文本（使用 SenseVoiceSmall）
- ✅ 说话人音色保存与加载
- ✅ PyTorch 内存优化（Flash Attention）
- ✅ 日志优化（减少冗余输出）
- ✅ 中文文本规范化（wetext）

**关键修复 - embedding 格式问题**:

整合包保存的 `spk2info.pt` 使用 **zero_shot 格式**：
```python
{
    "prompt_text": "...",
    "speech_feat": tensor,
    "speech_token": tensor,
    "llm_embedding": tensor,
    "flow_embedding": tensor
}
```

而非 SFT 格式的单一 `embedding` 字段。

**解决方案**: 使用 `inference_zero_shot` 配合 `zero_shot_spk_id` 参数：
```python
for chunk in cosyvoice.inference_zero_shot(
    text, 
    '', '',  # prompt_text 和 prompt_speech 留空
    zero_shot_spk_id=spk_id,
    stream=False
):
    yield chunk
```

---

### 2.5 音频显示问题

**问题**: Gradio 音频组件显示为直线而非波形

**原因**: `streaming=True` 和 `autoplay=True` 参数导致

**解决方案**: 
```python
gr.Audio(sources=None, label="合成音频")  # 移除 streaming 和 autoplay
```

---

### 2.6 API 服务开发

创建 `api.py`，提供 RESTful API 服务：

**端点列表**:

| 端点 | 方法 | 功能 |
|------|------|------|
| `/speakers` | GET | 获取所有已注册说话人列表 |
| `/upload_audio` | POST | 上传参考音频（返回临时文件名） |
| `/register_speaker` | POST | 注册新说话人（保存音色） |
| `/synthesize` | POST | 上传参考音频合成（兼容模式） |
| `/synthesize_by_spk` | POST | 使用已注册说话人合成 |
| `/synthesize_by_filename` | POST | 使用临时上传音频合成 |
| `/synthesize_get` | GET | GET 方式合成（方便测试） |
| `/speakers/{spk_id}` | DELETE | 删除已注册说话人 |

**CosyVoice3 特殊处理**:
```python
# 自动添加 endofprompt 标签
if hasattr(cosyvoice.frontend, 'speech_token_size'):
    if '<|endofprompt|>' not in text:
        text = text + '<|endofprompt|>'
```

---

### 2.7 启动脚本

创建 `run_api.bat`:
```batch
@echo off
cd /d "%~dp0"
call Python310\python.exe api.py
pause
```

---

## 三、当前文件结构

```
CosyVoice/
├── webui.py          # 重写的 WebUI（Gradio）
├── api.py            # 新增 API 服务（FastAPI）
├── run.bat           # WebUI 启动脚本
├── run_api.bat       # API 启动脚本
├── speakers/         # 保存的说话人音色
├── temp_audio/       # 临时上传音频
├── Python310/        # 完整 Python 环境
├── pretrained_models/
│   ├── FunAudioLLM/Fun-CosyVoice3-0.5B/
│   ├── SenseVoiceSmall/
│   └── pengzhendong/wetext/
├── third_party/
│   └── Matcha-TTS/
└── cosyvoice/        # 核心源码
```

---

## 四、已知限制

1. **Swagger UI 音频播放**: 无法在 Swagger UI 中直接播放生成的音频（可下载后播放）
2. **ASR 首次加载**: SenseVoice 模型首次加载较慢（约 10-20 秒）

---

## 五、后续计划：支持语音包生成工具

### 5.1 背景

`语音包生成工具_main.py` 是一个调用 TTS API 生成百度地图语音包的工具，当前基于 **IndexTTS** 的 API 设计。

### 5.2 API 调用差异

| 特性 | IndexTTS | CosyVoice（当前） |
|------|----------|-------------------|
| 接口路径 | `/synthesize` | `/synthesize` ✅ |
| 参考音频上传 | ✅ `reference_audio` | ✅ `reference_audio` |
| 合成文本 | ✅ `text` | ✅ `text` |
| prompt 文本 | ❌ 不需要 | ⚠️ **需要** `prompt_text` |

**核心差异**: IndexTTS 不需要 prompt 文本，CosyVoice 需要。

### 5.3 推荐方案：修改 CosyVoice API 兼容 IndexTTS

**原则**: 不修改语音包生成工具，仅修改 CosyVoice API

**实现思路**:
1. 将 `prompt_text` 参数改为**可选**（默认空字符串）
2. 当 `prompt_text` 为空时，调用 **SenseVoice ASR** 自动识别参考音频内容
3. 使用识别结果作为 prompt 进行合成

**代码改动示意**:
```python
@app.post("/synthesize")
async def synthesize(
    text: str = Form(...),
    reference_audio: UploadFile = File(...),
    prompt_text: str = Form("")  # 改为可选
):
    # 保存上传的参考音频
    audio_path = save_uploaded_file(reference_audio)
    
    # 关键：如果没有提供 prompt_text，自动 ASR 识别
    if not prompt_text.strip():
        prompt_text = recognize_audio(audio_path)  # 使用 SenseVoice
    
    # 后续合成逻辑...
```

### 5.4 优势

1. **零改动**: 语音包生成工具无需任何修改
2. **向后兼容**: 保留手动指定 prompt 的能力
3. **统一体验**: 两个 TTS 服务对外接口完全一致
4. **技术可行**: 项目已集成 SenseVoice ASR

### 5.5 待办事项

- [ ] 在 `api.py` 的 `/synthesize` 接口添加 ASR 自动识别逻辑
- [ ] 将 `prompt_text` 参数设为可选（默认空字符串）
- [ ] 测试与语音包生成工具的兼容性
- [ ] （可选）添加 API 参数 `auto_asr=true/false` 控制是否自动识别

---

## 六、参考资料

- [CosyVoice GitHub](https://github.com/FunAudioLLM/CosyVoice)
- [SenseVoice GitHub](https://github.com/FunAudioLLM/SenseVoice)
- 整合包来源：FanCosyVoice 整合包

---

*文档生成时间: 2026-01-05*
