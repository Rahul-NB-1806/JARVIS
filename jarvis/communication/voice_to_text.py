"""Speech-to-Text module."""

class VoiceToText:
    def __init__(self, model_name: str = "whisper-base"):
        self.model_name = model_name

    def transcribe(self, audio_data: bytes) -> str:
        return ""
