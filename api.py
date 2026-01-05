# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
# Modified by sipeter for API service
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
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("asyncio").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.WARNING)
logging.getLogger("huggingface_hub").setLevel(logging.WARNING)

warnings.filterwarnings("ignore")

import torch

# 设置PyTorch使用内存高效的注意力
torch.backends.cuda.enable_flash_sdp(True)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"

sys.path.append('{}/third_party/Matcha-TTS'.format(ROOT_DIR))

from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, JSONResponse, StreamingResponse
from pydantic import BaseModel
from typing import Optional, List
import tempfile
import hashlib
import uuid
import io
import numpy as np
import argparse
import uvicorn
import torchaudio

from cosyvoice.cli.cosyvoice import AutoModel
from cosyvoice.utils.file_utils import logging as cosyvoice_logging
from cosyvoice.utils.common import set_all_random_seed


# ==================== 全局变量 ====================
cosyvoice = None
app = FastAPI(
    title="CosyVoice API",
    description="CosyVoice 语音合成 API 服务",
    version="1.0.0"
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 确保目录存在
os.makedirs("prompts", exist_ok=True)


# ==================== 请求模型 ====================
class SynthesizeBySpkRequest(BaseModel):
    """使用已保存音色合成"""
    text: str
    spk_id: str
    speed: float = 1.0
    seed: int = 0


class SynthesizeByFilenameRequest(BaseModel):
    """使用已上传音频文件合成"""
    text: str
    filename: str
    prompt_text: str
    speed: float = 1.0
    seed: int = 0


class RegisterSpeakerRequest(BaseModel):
    """注册音色"""
    spk_id: str
    filename: str
    prompt_text: str


# ==================== 工具函数 ====================
def audio_to_bytes(audio_data: np.ndarray, sample_rate: int) -> bytes:
    """将音频数据转换为 WAV 字节"""
    audio_tensor = torch.from_numpy(audio_data).unsqueeze(0)
    buffer = io.BytesIO()
    torchaudio.save(buffer, audio_tensor, sample_rate, format="wav")
    buffer.seek(0)
    return buffer.read()


def create_audio_response(audio_bytes: bytes, filename: str = "output.wav") -> Response:
    """创建音频响应，支持 Swagger UI 播放和下载"""
    return Response(
        content=audio_bytes,
        media_type="audio/wav",
        headers={
            "Content-Disposition": f"inline; filename={filename}",
            "Content-Length": str(len(audio_bytes)),
        }
    )


def generate_audio_stream(text: str, spk_id: str = None, prompt_text: str = None, 
                          prompt_wav: str = None, speed: float = 1.0, seed: int = 0):
    """生成音频的核心函数"""
    set_all_random_seed(seed)
    
    # CosyVoice3 需要 <|endofprompt|> 标记
    if '<|endofprompt|>' not in text:
        tts_text = f'<|endofprompt|>{text}'
    else:
        tts_text = text
    
    if spk_id and spk_id in cosyvoice.list_available_spks():
        # 使用已保存的音色
        for result in cosyvoice.inference_zero_shot(
            tts_text, '', '', zero_shot_spk_id=spk_id, stream=False, speed=speed
        ):
            yield result['tts_speech'].numpy().flatten()
    elif prompt_wav:
        # 使用参考音频
        # prompt_text 也需要标记
        if prompt_text and '<|endofprompt|>' not in prompt_text:
            prompt_text_with_tag = f'<|endofprompt|>{prompt_text}'
        else:
            prompt_text_with_tag = prompt_text or ''
        for result in cosyvoice.inference_zero_shot(
            tts_text, prompt_text_with_tag, prompt_wav, stream=False, speed=speed
        ):
            yield result['tts_speech'].numpy().flatten()
    else:
        raise ValueError("必须提供 spk_id 或 prompt_wav")


# ==================== API 端点 ====================

@app.get("/")
async def root():
    """API 根路径"""
    return {
        "service": "CosyVoice API",
        "version": "1.0.0",
        "endpoints": {
            "GET /speakers": "获取可用音色列表",
            "POST /upload_audio": "上传参考音频",
            "POST /register_speaker": "注册新音色",
            "POST /synthesize": "使用上传的音频合成语音",
            "POST /synthesize_by_spk": "使用已保存音色合成语音",
            "GET /synthesize_get": "GET方式合成语音",
        }
    }


@app.get("/speakers")
async def get_speakers():
    """获取可用音色列表"""
    speakers = cosyvoice.list_available_spks()
    return {
        "code": 0,
        "message": "success",
        "data": {
            "speakers": speakers,
            "count": len(speakers)
        }
    }


@app.post("/upload_audio")
async def upload_audio(audio: UploadFile = File(...)):
    """
    上传参考音频文件
    
    - 文件会以 MD5 哈希值命名保存到 prompts 目录
    - 返回保存的文件名，后续可用于合成
    """
    content = await audio.read()
    md5_hash = hashlib.md5(content).hexdigest()
    
    file_extension = os.path.splitext(audio.filename)[1]
    if not file_extension:
        file_extension = ".wav"
    
    new_filename = f"{md5_hash}{file_extension}"
    save_path = os.path.join("prompts", new_filename)
    
    with open(save_path, "wb") as f:
        f.write(content)
    
    return {
        "code": 0,
        "message": "success",
        "data": {
            "filename": new_filename,
            "path": save_path
        }
    }


@app.post("/register_speaker")
async def register_speaker(request: RegisterSpeakerRequest):
    """
    注册新音色
    
    - 需要先上传音频文件获取 filename
    - 提供音色名称 spk_id 和 prompt_text
    """
    prompt_audio_path = os.path.join("prompts", request.filename)
    
    if not os.path.exists(prompt_audio_path):
        raise HTTPException(status_code=404, detail=f"音频文件 {request.filename} 不存在")
    
    if request.spk_id == '':
        raise HTTPException(status_code=400, detail="音色名称不能为空")
    
    if request.prompt_text == '':
        raise HTTPException(status_code=400, detail="prompt_text 不能为空")
    
    try:
        cosyvoice.add_zero_shot_spk(request.prompt_text, prompt_audio_path, request.spk_id)
        cosyvoice.save_spkinfo()
        
        return {
            "code": 0,
            "message": "音色注册成功",
            "data": {
                "spk_id": request.spk_id,
                "speakers": cosyvoice.list_available_spks()
            }
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"音色注册失败: {str(e)}")


@app.post("/synthesize", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
async def synthesize(
    prompt_audio: UploadFile = File(...),
    text: str = Form(...),
    prompt_text: str = Form(...),
    speed: float = Form(1.0),
    seed: int = Form(0)
):
    """
    使用上传的参考音频合成语音
    
    - prompt_audio: 参考音频文件
    - text: 要合成的文本
    - prompt_text: 参考音频对应的文本
    - speed: 语速 (0.5-2.0)
    - seed: 随机种子
    
    返回: audio/wav 格式的音频文件
    """
    # 保存上传的临时音频
    temp_audio_path = os.path.join(tempfile.gettempdir(), f"{uuid.uuid4()}.wav")
    
    try:
        content = await prompt_audio.read()
        with open(temp_audio_path, "wb") as f:
            f.write(content)
        
        # 检查采样率
        audio_info = torchaudio.info(temp_audio_path)
        if audio_info.sample_rate < 16000:
            raise HTTPException(
                status_code=400, 
                detail=f"音频采样率 {audio_info.sample_rate} 低于 16000Hz"
            )
        
        # 合成音频
        audio_segments = []
        for segment in generate_audio_stream(
            text=text,
            prompt_text=prompt_text,
            prompt_wav=temp_audio_path,
            speed=speed,
            seed=seed
        ):
            audio_segments.append(segment)
        
        if not audio_segments:
            raise HTTPException(status_code=500, detail="音频合成失败")
        
        # 合并音频段
        audio_data = np.concatenate(audio_segments)
        audio_bytes = audio_to_bytes(audio_data, cosyvoice.sample_rate)
        
        return create_audio_response(audio_bytes)
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"合成失败: {str(e)}")
    finally:
        if os.path.exists(temp_audio_path):
            os.unlink(temp_audio_path)


@app.post("/synthesize_by_spk", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
async def synthesize_by_spk(request: SynthesizeBySpkRequest):
    """
    使用已保存的音色合成语音
    
    - text: 要合成的文本
    - spk_id: 音色名称
    - speed: 语速 (0.5-2.0)
    - seed: 随机种子
    
    返回: audio/wav 格式的音频文件
    """
    if request.spk_id not in cosyvoice.list_available_spks():
        raise HTTPException(
            status_code=404, 
            detail=f"音色 '{request.spk_id}' 不存在，可用音色: {cosyvoice.list_available_spks()}"
        )
    
    try:
        audio_segments = []
        for segment in generate_audio_stream(
            text=request.text,
            spk_id=request.spk_id,
            speed=request.speed,
            seed=request.seed
        ):
            audio_segments.append(segment)
        
        if not audio_segments:
            raise HTTPException(status_code=500, detail="音频合成失败")
        
        audio_data = np.concatenate(audio_segments)
        audio_bytes = audio_to_bytes(audio_data, cosyvoice.sample_rate)
        
        return create_audio_response(audio_bytes)
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"合成失败: {str(e)}")


@app.post("/synthesize_by_filename", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
async def synthesize_by_filename(request: SynthesizeByFilenameRequest):
    """
    使用已上传的音频文件合成语音
    
    - text: 要合成的文本
    - filename: prompts 目录中的音频文件名
    - prompt_text: 参考音频对应的文本
    - speed: 语速 (0.5-2.0)
    - seed: 随机种子
    
    返回: audio/wav 格式的音频文件
    """
    prompt_audio_path = os.path.join("prompts", request.filename)
    
    if not os.path.exists(prompt_audio_path):
        raise HTTPException(status_code=404, detail=f"音频文件 {request.filename} 不存在")
    
    try:
        audio_segments = []
        for segment in generate_audio_stream(
            text=request.text,
            prompt_text=request.prompt_text,
            prompt_wav=prompt_audio_path,
            speed=request.speed,
            seed=request.seed
        ):
            audio_segments.append(segment)
        
        if not audio_segments:
            raise HTTPException(status_code=500, detail="音频合成失败")
        
        audio_data = np.concatenate(audio_segments)
        audio_bytes = audio_to_bytes(audio_data, cosyvoice.sample_rate)
        
        return create_audio_response(audio_bytes)
        
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"合成失败: {str(e)}")


@app.get("/synthesize_get")
async def synthesize_get(
    text: str = Query(..., description="要合成的文本"),
    spk_id: str = Query(..., description="音色名称"),
    speed: float = Query(1.0, description="语速 (0.5-2.0)"),
    seed: int = Query(0, description="随机种子")
):
    """
    GET 方式合成语音（使用已保存音色）
    
    适合简单的调用场景，直接返回音频流
    """
    if spk_id not in cosyvoice.list_available_spks():
        return JSONResponse(
            status_code=404,
            content={
                "code": 1,
                "message": f"音色 '{spk_id}' 不存在",
                "available_speakers": cosyvoice.list_available_spks()
            }
        )
    
    try:
        audio_segments = []
        for segment in generate_audio_stream(
            text=text,
            spk_id=spk_id,
            speed=speed,
            seed=seed
        ):
            audio_segments.append(segment)
        
        if not audio_segments:
            return JSONResponse(
                status_code=500,
                content={"code": 1, "message": "音频合成失败"}
            )
        
        audio_data = np.concatenate(audio_segments)
        audio_bytes = audio_to_bytes(audio_data, cosyvoice.sample_rate)
        
        audio_stream = io.BytesIO(audio_bytes)
        return StreamingResponse(audio_stream, media_type="audio/wav")
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"code": 1, "message": f"合成失败: {str(e)}"}
        )


@app.delete("/speakers/{spk_id}")
async def delete_speaker(spk_id: str):
    """
    删除音色
    
    注意：删除后需要重启服务才能生效（或重新加载 spk2info.pt）
    """
    if spk_id not in cosyvoice.list_available_spks():
        raise HTTPException(status_code=404, detail=f"音色 '{spk_id}' 不存在")
    
    try:
        del cosyvoice.frontend.spk2info[spk_id]
        cosyvoice.save_spkinfo()
        
        return {
            "code": 0,
            "message": f"音色 '{spk_id}' 已删除",
            "data": {
                "speakers": cosyvoice.list_available_spks()
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"删除失败: {str(e)}")


# ==================== 启动入口 ====================
def load_model(model_dir: str):
    """加载模型"""
    global cosyvoice
    
    # 设置 wetext 路径
    wetext_path = './pretrained_models/pengzhendong/wetext'
    if os.path.exists(wetext_path):
        os.environ['WETEXT'] = wetext_path
    
    print(f"正在加载TTS模型：{model_dir}")
    cosyvoice = AutoModel(model_dir=model_dir)
    
    speakers = cosyvoice.list_available_spks()
    print(f"模型加载完成，可用音色: {speakers}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CosyVoice API Server")
    parser.add_argument('--port', type=int, default=8000, help='服务端口')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='服务地址')
    parser.add_argument('--model_dir', type=str, 
                        default='pretrained_models/FunAudioLLM/Fun-CosyVoice3-0.5B',
                        help='模型目录')
    args = parser.parse_args()
    
    # 加载模型
    load_model(args.model_dir)
    
    # 启动服务
    print(f"\n{'='*60}")
    print(f"CosyVoice API 服务启动")
    print(f"地址: http://{args.host}:{args.port}")
    print(f"文档: http://127.0.0.1:{args.port}/docs")
    print(f"{'='*60}\n")
    
    uvicorn.run(app, host=args.host, port=args.port)
