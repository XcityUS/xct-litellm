from litellm.llms.base_llm.text_to_speech.transformation import BaseTextToSpeechConfig

from .seed_tts import SEED_TTS_30_MODEL, BytePlusSeedTTSConfig
from .transformation import BytePlusSeedAudioConfig

__all__ = ("BytePlusSeedAudioConfig", "BytePlusSeedTTSConfig")


def get_byteplus_text_to_speech_config(model: str) -> BaseTextToSpeechConfig:
    if model == SEED_TTS_30_MODEL:
        return BytePlusSeedTTSConfig()
    return BytePlusSeedAudioConfig()
