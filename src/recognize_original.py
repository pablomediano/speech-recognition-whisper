import numpy as np
from transformers import WhisperProcessor, WhisperForConditionalGeneration
import torch
import soundfile as sf
from jiwer import wer
from pathlib import Path

# Load model
model_name = "openai/whisper-tiny"
processor = WhisperProcessor.from_pretrained(model_name)
model = WhisperForConditionalGeneration.from_pretrained(model_name)
model.eval()

TEST_DIR = Path("test_data")

def transcribe(audio_path):
    audio, sr = sf.read(audio_path)

    # Convert stereo to mono if needed
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # 🔥 Resample to 16kHz if needed (numpy-only)
    if sr != 16000:
        duration = audio.shape[0] / sr
        new_length = int(duration * 16000)

        audio = np.interp(
            np.linspace(0, len(audio), new_length),
            np.arange(len(audio)),
            audio
        )

        sr = 16000

    inputs = processor(
        audio,
        sampling_rate=sr,
        return_tensors="pt"
    )

    predicted_ids = model.generate(inputs["input_features"])
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]



wers = []

for wav_file in TEST_DIR.glob("*.wav"):
    txt_file = wav_file.with_suffix(".txt")
    if not txt_file.exists():
        continue

    hyp = transcribe(str(wav_file)).lower().strip()
    ref = txt_file.read_text(encoding="utf-8").lower().strip()

    w = wer(ref, hyp)
    wers.append(w)

    print(f"{wav_file.name} | WER = {w:.3f}")

avg_wer = sum(wers) / len(wers)
print("\nAverage WER (baseline):", avg_wer)
