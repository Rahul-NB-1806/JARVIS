"""Communication layer for voice input, audio transcription, and speech output."""

from typing import Optional
from jarvis.communication.voice_to_text import VoiceToText
from jarvis.communication.text_to_speech import TextToSpeech


class CommunicationManager:
    """Unified coordinator for voice input and spoken output."""
    def __init__(
        self,
        vtt: Optional[VoiceToText] = None,
        tts: Optional[TextToSpeech] = None,
    ):
        self.vtt = vtt or VoiceToText()
        self.tts = tts or TextToSpeech()
