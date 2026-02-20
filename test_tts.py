import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import config
from src.tts.speaker import Speaker
import logging

logging.basicConfig(level=logging.INFO)

# Set up text console output
print("--- Coqui TTS Test ---")

# Ensure GPU is off so we trigger the CPU fallback
config.use_gpu = False
config.tts_cpu_fallback = "coqui"

speaker = Speaker(config)

print("Loading speaker... (this will download models if needed)")
speaker.load()

print("Speaking...")
speaker.speak("Hello! This is a test of Coqui TTS running locally.")
print("Done speaking!")
