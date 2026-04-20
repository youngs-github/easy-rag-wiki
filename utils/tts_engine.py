"""语音合成模块

使用MiniMax T2V接口生成语音，支持开关配置。
"""

import os
import time
import requests
from typing import Optional

from config.settings import settings


class TTSEngine:
    """T2V语音合成引擎"""

    def __init__(self):
        self.api_url = settings.OPENAI_T2V_URL
        self.model = settings.OPENAI_T2V_MODEL
        self.api_key = settings.OPENAI_T2V_KEY

    def synthesize(self, text: str, output_dir: str = None) -> Optional[dict]:
        """生成语音

        Args:
            text: 待合成文本
            output_dir: 输出目录

        Returns:
            {"audio_path": str, "duration": float} 或失败返回None
        """
        if not settings.ENABLE_T2V:
            print("语音合成未启用（ENABLE_T2V=false）")
            return None

        if not text:
            return None

        output_dir = output_dir or os.path.join(settings.DATA_DIR, "audio")
        os.makedirs(output_dir, exist_ok=True)

        # 生成文件名
        timestamp = int(time.time())
        output_path = os.path.join(output_dir, f"tts_{timestamp}.mp3")

        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }

            payload = {
                "model": self.model,
                "text": text,
                "voice_setting": {
                    "voice_id": "female-chengshu",
                    # "voice_id": "male-qn-qingse",
                },
                "output_format": "url",
            }

            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=60,
            )
            response.raise_for_status()

            # 处理响应
            content_type = response.headers.get("Content-Type", "")
            duration = 0.0

            # 尝试从响应中提取时长
            if "audio" in content_type or "octet-stream" in content_type:
                with open(output_path, "wb") as f:
                    f.write(response.content)
                # 粗略估算时长：MP3 128kbps ≈ 16KB/s
                file_size = len(response.content)
                duration = round(file_size / 16000, 1)
                print(f"语音已保存: {output_path} (预估{duration}秒)")
                return {"audio_path": output_path, "duration": duration}
            else:
                # MiniMax T2V 返回JSON格式：
                # {"data": {"audio": "url"}, "extra_info": {"audio_length": ms, ...}}
                result = response.json()

                # 检查接口错误
                base_resp = result.get("base_resp", {})
                if base_resp.get("status_code", 0) != 0:
                    print(f"语音合成接口错误: {base_resp.get('status_msg', 'unknown')}")
                    return None

                # 提取音频URL
                audio_url = result.get("data", {}).get("audio")

                # 从 extra_info.audio_length 获取时长（毫秒）
                extra_info = result.get("extra_info", {})
                audio_length_ms = extra_info.get("audio_length", 0)
                duration = (
                    round(audio_length_ms / 1000.0, 1) if audio_length_ms else 0.0
                )

                if audio_url:
                    audio_response = requests.get(audio_url, timeout=60)
                    with open(output_path, "wb") as f:
                        f.write(audio_response.content)
                    # 兜底：若无 audio_length，用文件大小和比特率估算
                    if duration == 0.0:
                        bitrate = extra_info.get("bitrate", 128000)
                        duration = round(len(audio_response.content) * 8 / bitrate, 1)
                    print(f"语音已保存: {output_path} ({duration}秒)")
                    return {"audio_path": output_path, "duration": duration}

                print(f"语音合成响应格式异常: {result}")
                return None

        except Exception as e:
            print(f"语音合成失败: {e}")
            return None
