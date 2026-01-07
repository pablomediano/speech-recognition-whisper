import torch
import librosa
from pathlib import Path
from jiwer import wer
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# --- paths ---
BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "test_data"
MODEL_DIR = BASE_DIR / "whisper-tiny-finetuned"  # folder created by training

# --- model ---
processor = WhisperProcessor.from_pretrained(str(MODEL_DIR), language="en", task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(str(MODEL_DIR))
model.to("cpu")
model.eval()

def transcribe(audio_path: str) -> str:
    # librosa loads and resamples to 16k mono automatically
    audio, sr = librosa.load(audio_path, sr=16000, mono=True)

    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")

    with torch.no_grad():
        predicted_ids = model.generate(inputs.input_features)

    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

def normalize(s: str) -> str:
    return " ".join(s.lower().strip().split())

def main():
    wavs = sorted(TEST_DIR.glob("*.wav"))
    wers = []

    for wav_path in wavs:
        txt_path = wav_path.with_suffix(".txt")
        if not txt_path.exists():
            continue

        ref = normalize(txt_path.read_text(encoding="utf-8"))
        hyp = normalize(transcribe(str(wav_path)))

        w = wer(ref, hyp)
        wers.append(w)
        print(f"{wav_path.name} | WER = {w:.3f}")

    avg = sum(wers) / len(wers)
    print("\n==============================")
    print(f"Average WER (tuned): {avg:.4f}")
    print("==============================")

if __name__ == "__main__":
    main()
