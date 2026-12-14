"""Text-to-Speech module."""

class TextToSpeech:
    def __init__(self, voice_engine: str = "default"):
        self.voice_engine = voice_engine

    def speak(self, text: str) -> None:
        pass
