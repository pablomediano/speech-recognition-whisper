<img src="assets/vilnius.png" width="260" align="left"/>

<br clear="left"/>

# Speech Recognition with Whisper Tiny Model

This project implements a speech-to-text system using the **Whisper Tiny model** for automatic speech recognition (ASR) on a custom English audio dataset.

Developed during my **Erasmus exchange** as part of an Artificial Intelligence course.

---

## Overview

The project covers the complete ASR pipeline:
- Preprocessing audio data
- Fine-tuning the Whisper Tiny model
- Transcribing audio to text
- Evaluating model performance using **Word Error Rate (WER)**

---

## Dataset

The dataset consists of **English** audio recordings paired with their corresponding transcription text files.

The dataset is divided into two parts:
- **train_data/** for model training
- **test_data/** for evaluation

---

## Model

- Fine-tuned **Whisper Tiny** model from OpenAI
- Using **torch**, **transformers**, and **torchaudio** for training and inference
- Word Error Rate (WER) used to evaluate model performance

---

## Results

- Baseline model vs fine-tuned model comparison (WER)
- Performance improvements after fine-tuning

All outputs (e.g., model, predictions) are saved in the `results/` directory.

---

## Tech Stack

- Python  
- Whisper Tiny Model
- PyTorch
- torchaudio
- transformers
- soundfile
- jiwer

---

## Run

To run this project, install the dependencies and run the `recognize_tuned.py` script for inference:

```bash
pip install -r requirements.txt
python src/recognize_tuned.py
