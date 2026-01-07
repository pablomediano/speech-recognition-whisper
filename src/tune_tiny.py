import os
import numpy as np
import soundfile as sf
from datasets import Dataset
from transformers import (
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
import torch


# -----------------------
# CONFIGURATION
# -----------------------
# Train folder containing your (wav, txt) pairs:
data_root = r"C:\Users\pabme\PycharmProjects\PythonProject1\train_data"

# Base model
model_name = "openai/whisper-tiny"

# Where the fine-tuned model will be saved
output_dir = r"C:\Users\pabme\PycharmProjects\PythonProject1\whisper-tiny-finetuned"

# Your recordings are in English
language = "en"

# -----------------------
# LOAD DATA
# -----------------------
def load_dataset(data_root):
    """Collect audio paths and matching transcriptions."""
    audio_paths, texts = [], []
    for root, _, files in os.walk(data_root):
        for f in files:
            if f.lower().endswith(".wav"):
                wav_path = os.path.join(root, f)
                txt_path = os.path.splitext(wav_path)[0] + ".txt"
                if os.path.exists(txt_path):
                    with open(txt_path, "r", encoding="utf-8") as tfile:
                        text = tfile.read().strip()
                    audio_paths.append(wav_path)
                    texts.append(text)

    print(f"Loaded {len(audio_paths)} audio/text pairs.")
    return Dataset.from_dict({"audio_path": audio_paths, "text": texts})

dataset = load_dataset(data_root)

# -----------------------
# MODEL & PROCESSOR
# -----------------------
processor = WhisperProcessor.from_pretrained(model_name, language=language, task="transcribe")
model = WhisperForConditionalGeneration.from_pretrained(model_name)

device = torch.device("cpu")
model.to(device)

# -----------------------
# PREPROCESSING
# -----------------------
def prepare_dataset(batch):
    audio, sr = sf.read(batch["audio_path"])

    # Stereo -> mono
    if len(audio.shape) > 1:
        audio = audio.mean(axis=1)

    # Resample to 16 kHz if needed
    if sr != 16000:
        duration = audio.shape[0] / sr
        new_length = int(duration * 16000)
        audio = np.interp(
            np.linspace(0, len(audio), new_length),
            np.arange(len(audio)),
            audio
        )
        sr = 16000

    # Input features
    inputs = processor(audio, sampling_rate=sr, return_tensors="pt")
    batch["input_features"] = inputs.input_features[0]

    # Labels
    labels = processor.tokenizer(batch["text"]).input_ids
    batch["labels"] = torch.tensor(labels, dtype=torch.long)

    return batch


dataset = dataset.map(prepare_dataset)

# -----------------------
# TRAINING SETUP
# -----------------------
training_args = Seq2SeqTrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=1e-5,
    warmup_steps=50,
    max_steps=200,
    fp16=False,
    predict_with_generate=False,
    logging_steps=10,
    save_steps=100,
    save_total_limit=1,
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    tokenizer=processor.feature_extractor,
)

# -----------------------
# TRAIN
# -----------------------
print("Starting fine-tuning on CPU...")
trainer.train()

# -----------------------
# SAVE FINAL MODEL
# -----------------------
model.save_pretrained(output_dir)
processor.save_pretrained(output_dir)
print(f"Fine-tuning complete. Model saved to: {output_dir}")
