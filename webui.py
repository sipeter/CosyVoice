# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu, Liu Yue)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import sys
import os

# 将当前目录加入 Python 模块搜索路径
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import logging
import warnings

# 减少日志刷屏
logging.getLogger("torch").setLevel(logging.ERROR)
logging.getLogger("gradio").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("asyncio").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

warnings.filterwarnings("ignore")

import torch

# 设置PyTorch使用内存高效的注意力
torch.backends.cuda.enable_flash_sdp(True)  # 启用Flash Attention（如果可用）
torch.backends.cuda.enable_mem_efficient_sdp(True)  # 启用内存高效注意力
torch.backends.cuda.enable_math_sdp(True)  # 启用数学后端

os.environ["TOKENIZERS_PARALLELISM"] = "false"  # 防止 tokenizer 多进程冲突
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

import argparse
import gradio as gr
import numpy as np
import torchaudio
import random
import librosa

sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))
from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.file_utils import logging
from cosyvoice.utils.common import set_all_random_seed


def check_environment():
    """检查运行环境"""
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    print(f"CUDA版本: {torch.version.cuda}")
    print(f"GPU数量: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"当前GPU: {torch.cuda.get_device_name(0)}")
    # 检查Flash Attention支持
    try:
        import flash_attn
        print("Flash Attention已安装")
    except:
        print("Flash Attention未安装")


check_environment()


inference_mode_list = ['预训练音色', '3s极速复刻', '跨语种复刻', '自然语言控制']
instruct_dict = {'预训练音色': '1. 选择预训练音色\n2. 点击生成音频按钮',
                 '3s极速复刻': '1. 选择prompt音频文件，或录入prompt音频，注意不超过30s，若同时提供，优先选择prompt音频文件\n2. 输入prompt文本\n3. 点击生成音频按钮',
                 '跨语种复刻': '1. 选择prompt音频文件，或录入prompt音频，注意不超过30s，若同时提供，优先选择prompt音频文件\n2. 点击生成音频按钮',
                 '自然语言控制': '1. 选择预训练音色\n2. 输入instruct文本\n3. 点击生成音频按钮'}
stream_mode_list = [('否', False), ('是', True)]
max_val = 0.8


def generate_seed():
    seed = random.randint(1, 100000000)
    return {
        "__type__": "update",
        "value": seed
    }


def change_instruction(mode_checkbox_group):
    return instruct_dict[mode_checkbox_group]


def update_speaker():
    """更新音色下拉列表"""
    spk_list = cosyvoice.list_available_spks()
    print(f"可用音色: {spk_list}")
    return gr.update(choices=spk_list, value=spk_list[0] if spk_list else '')


def save_speaker(speaker_name, prompt_text, prompt_wav_upload):
    """保存音色"""
    if speaker_name == '':
        gr.Warning('音色名称文本为空，您是否忘记输入音色名称了？')
        return gr.update()
    if prompt_text == '':
        gr.Warning('prompt文本为空，您是否忘记输入prompt文本？')
        return gr.update()
    if prompt_wav_upload is None or prompt_wav_upload == '':
        gr.Warning('请选择prompt音频文件')
        return gr.update()
    print("正在生成音色...")
    cosyvoice.add_zero_shot_spk(prompt_text, prompt_wav_upload, speaker_name)
    cosyvoice.save_spkinfo()
    gr.Info('音色保存成功')
    print("音色保存成功")
    return update_speaker()


def generate_audio(tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, instruct_text,
                   seed, stream, speed):
    """生成音频"""
    prompt_wav = prompt_wav_upload if prompt_wav_upload is not None else None

    # 自然语言控制模式验证
    if mode_checkbox_group in ['自然语言控制']:
        if instruct_text == '':
            gr.Warning('您正在使用自然语言控制模式, 请输入instruct文本')
            yield (cosyvoice.sample_rate, default_data)
            return
        if prompt_wav is None:
            gr.Warning('您正在使用自然语言控制模式, 请提供prompt音频')
            yield (cosyvoice.sample_rate, default_data)
            return
        if prompt_text != '':
            gr.Info('您正在使用自然语言控制模式, prompt文本会被忽略')

    # 跨语种复刻模式验证
    if mode_checkbox_group in ['跨语种复刻']:
        if prompt_wav is None:
            gr.Warning('您正在使用跨语种复刻模式, 请提供prompt音频')
            yield (cosyvoice.sample_rate, default_data)
            return
        if instruct_text != '':
            gr.Info('您正在使用跨语种复刻模式, instruct文本会被忽略')
        gr.Info('您正在使用跨语种复刻模式, 请确保合成文本和prompt文本为不同语言')

    # 3s极速复刻和跨语种复刻的共同验证
    if mode_checkbox_group in ['3s极速复刻', '跨语种复刻']:
        if prompt_wav is None:
            gr.Warning('prompt音频为空，您是否忘记输入prompt音频？')
            yield (cosyvoice.sample_rate, default_data)
            return
        if torchaudio.info(prompt_wav).sample_rate < prompt_sr:
            gr.Warning('prompt音频采样率{}低于{}'.format(torchaudio.info(prompt_wav).sample_rate, prompt_sr))
            yield (cosyvoice.sample_rate, default_data)
            return

    # 预训练音色模式验证
    if mode_checkbox_group in ['预训练音色']:
        if instruct_text != '' or prompt_wav is not None or prompt_text != '':
            gr.Info('您正在使用预训练音色模式，prompt文本/prompt音频/instruct文本会被忽略！')
        if sft_dropdown == '':
            gr.Warning('没有可用的预训练音色！')
            yield (cosyvoice.sample_rate, default_data)
            return

    # 3s极速复刻模式验证
    if mode_checkbox_group in ['3s极速复刻']:
        if prompt_text == '':
            gr.Warning('prompt文本为空，您是否忘记输入prompt文本？')
            yield (cosyvoice.sample_rate, default_data)
            return
        if instruct_text != '':
            gr.Info('您正在使用3s极速复刻模式，预训练音色/instruct文本会被忽略！')

    # 执行推理
    if mode_checkbox_group == '预训练音色':
        logging.info('get sft inference request')
        set_all_random_seed(seed)
        # 预训练音色：通过 zero_shot_spk_id 参数使用保存的音色
        for i in cosyvoice.inference_zero_shot(tts_text, '', '', zero_shot_spk_id=sft_dropdown, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())

    elif mode_checkbox_group == '3s极速复刻':
        logging.info('get zero_shot inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())

    elif mode_checkbox_group == '跨语种复刻':
        logging.info('get cross_lingual inference request')
        set_all_random_seed(seed)
        for i in cosyvoice.inference_cross_lingual(tts_text, prompt_wav, stream=stream, speed=speed):
            yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())

    else:  # 自然语言控制
        logging.info('get instruct inference request')
        set_all_random_seed(seed)
        # 新版源码：使用 inference_instruct2（CosyVoice2/3）或 inference_instruct（CosyVoice1）
        if hasattr(cosyvoice, 'inference_instruct2'):
            for i in cosyvoice.inference_instruct2(tts_text, instruct_text, prompt_wav, stream=stream, speed=speed):
                yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())
        else:
            for i in cosyvoice.inference_instruct(tts_text, sft_dropdown, instruct_text, stream=stream, speed=speed):
                yield (cosyvoice.sample_rate, i['tts_speech'].numpy().flatten())


def main():
    with gr.Blocks() as demo:
        gr.Markdown("### 代码库 [CosyVoice](https://github.com/FunAudioLLM/CosyVoice) \
                    预训练模型 [Fun-CosyVoice3-0.5B](https://www.modelscope.cn/models/FunAudioLLM/Fun-CosyVoice3-0.5B-2512)")
        gr.Markdown("#### 请输入需要合成的文本，选择推理模式，并按照提示步骤进行操作")

        tts_text = gr.Textbox(label="输入合成文本", lines=1, value="我是通义实验室语音团队全新推出的生成式语音大模型，提供舒适自然的语音合成能力。")
        with gr.Row():
            mode_checkbox_group = gr.Radio(choices=inference_mode_list, label='选择推理模式', value=inference_mode_list[0])
            instruction_text = gr.Text(label="操作步骤", value=instruct_dict[inference_mode_list[0]], scale=2)
            sft_dropdown = gr.Dropdown(choices=sft_spk, label='选择预训练音色', value=sft_spk[0] if sft_spk else '', scale=15)
            stream = gr.Radio(choices=stream_mode_list, label='是否流式推理', value=stream_mode_list[0][1])
            speed = gr.Number(value=1, label="速度调节(仅支持非流式推理)", minimum=0.5, maximum=2.0, step=0.1)
            with gr.Column(scale=1):
                seed_button = gr.Button(value="\U0001F3B2")
                seed = gr.Number(value=0, label="随机推理种子")

        with gr.Row():
            prompt_wav_upload = gr.Audio(sources=["upload", "microphone"], type='filepath', label='选择prompt音频文件，注意采样率不低于16khz')

        prompt_text = gr.Textbox(label="输入prompt文本", lines=1, placeholder="请输入prompt文本，需与prompt音频内容一致，上传音频后可自动识别...", value='')
        instruct_text = gr.Textbox(label="输入instruct文本", lines=1, placeholder="请输入instruct文本.", value='')

        generate_button = gr.Button("生成音频")
        audio_output = gr.Audio(sources=None, label="合成音频")

        # 音色保存功能
        with gr.Row():
            speaker_name = gr.Textbox(label="保存预训练音色", lines=1, placeholder="请输入音色名称.", value='')
            speaker_button = gr.Button("保存音色")

        # 事件绑定
        speaker_button.click(fn=save_speaker, queue=False, inputs=[speaker_name, prompt_text, prompt_wav_upload], outputs=[sft_dropdown])
        seed_button.click(fn=generate_seed, queue=False, inputs=[], outputs=seed)
        generate_button.click(fn=generate_audio, queue=False,
                              inputs=[tts_text, mode_checkbox_group, sft_dropdown, prompt_text, prompt_wav_upload, instruct_text,
                                      seed, stream, speed],
                              outputs=[audio_output])
        mode_checkbox_group.change(fn=change_instruction, inputs=[mode_checkbox_group], outputs=[instruction_text])

        # ASR 自动识别 prompt 音频内容
        prompt_wav_upload.change(fn=asr_generate, queue=False, inputs=prompt_wav_upload, outputs=prompt_text)

    demo.queue(max_size=4, default_concurrency_limit=1)
    demo.launch(server_name='0.0.0.0', ssl_verify=False, server_port=args.port, inbrowser=True, share=False, show_error=True)


# ==================== ASR 模型相关 ====================
sense_voice_small = None


def load_asr_model():
    """加载 SenseVoiceSmall ASR 模型"""
    global sense_voice_small
    asr_model_path = "./pretrained_models/SenseVoiceSmall"
    if not os.path.exists(asr_model_path):
        print(f"ASR模型不存在: {asr_model_path}，跳过加载，prompt文本需手动输入")
        return False
    try:
        import funasr
        print("正在加载ASR模型：SenseVoiceSmall")
        sense_voice_small = funasr.AutoModel(
            model=asr_model_path,
            trust_remote_code=False,
            remote_code="./model.py",
            vad_kwargs={"max_single_segment_time": 30000},
        )
        print("ASR模型加载成功")
        return True
    except Exception as e:
        print(f"ASR模型加载失败: {e}，prompt文本需手动输入")
        return False


def asr_generate(path: str) -> str:
    """自动识别音频内容"""
    if path is None or path == "":
        return ""
    if sense_voice_small is None:
        return ""
    try:
        from funasr.utils.postprocess_utils import rich_transcription_postprocess
        res = sense_voice_small.generate(
            input=path,
            cache={},
            language="auto",
            use_itn=True,
            batch_size_s=60,
            merge_vad=False,
            merge_length_s=15,
            ban_emo_unk=False
        )
        text = rich_transcription_postprocess(res[0]["text"])
        return text
    except Exception as e:
        print(f"ASR识别失败: {e}")
        return ""


# ==================== 主程序入口 ====================
def load_webui(args):
    """加载 WebUI"""
    global prompt_sr, default_data, sft_spk, cosyvoice

    # 设置 wetext 路径
    wetext_path = './pretrained_models/pengzhendong/wetext'
    if os.path.exists(wetext_path):
        os.environ['WETEXT'] = wetext_path

    # 加载 TTS 模型
    print(f"正在加载TTS模型：{args.model_dir}")
    cosyvoice = AutoModel(model_dir=args.model_dir)

    # 加载 ASR 模型
    load_asr_model()

    # 获取可用音色
    sft_spk = cosyvoice.list_available_spks()
    if len(sft_spk) == 0:
        sft_spk = ['']
    print(f"可用音色: {sft_spk}")

    prompt_sr = 16000
    default_data = np.zeros(cosyvoice.sample_rate)
    main()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',
                        type=int,
                        default=8000)
    parser.add_argument('--model_dir',
                        type=str,
                        default='pretrained_models/FunAudioLLM/Fun-CosyVoice3-0.5B',
                        help='local path or modelscope repo id')
    args = parser.parse_args()
    load_webui(args)
