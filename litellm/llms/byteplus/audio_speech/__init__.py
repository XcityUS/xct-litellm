from litellm.llms.base_llm.text_to_speech.transformation import BaseTextToSpeechConfig

from .transformation import BytePlusSeedAudioConfig

__all__ = ("BytePlusSeedAudioConfig",)


def get_byteplus_text_to_speech_config(model: str) -> BaseTextToSpeechConfig:
    return BytePlusSeedAudioConfig()
