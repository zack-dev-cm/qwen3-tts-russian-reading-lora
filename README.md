---
language:
- ru
library_name: peft
pipeline_tag: text-to-speech
base_model: Qwen/Qwen3-TTS-12Hz-1.7B-Base
base_model_relation: adapter
tags:
- lora
- qwen3-tts
- speech-synthesis
- synthetic-data
- russian
inference: false
---

# Russian reading game narrator

A single synthetic character for short spoken Russian prompts. This adapter was trained to say things like «Кит! Какой буквы не хватает?» while a player tries letters, puts syllables together or counts objects.

Русский голос для коротких игровых реплик. Для озвучки нужны базовая модель, адаптер и образец голоса из этого репозитория. Все записи для обучения и проверки созданы синтетически. Перед использованием в детской игре проверьте произношение на слух.

[Listen to «Лисичка! Давай играть!»](samples/fox.wav) · [Listen to four prompts](samples/narrator.wav) · [Compare 16 pairs](samples/base-then-adapter.wav) · [Find a specific line](samples/timestamps.json)

In each pair you hear the base model first, then the adapter. Both use the same synthetic speaker reference. You can find the text and recognition results in [paired.json](evaluation/paired.json).

## Generate one line

Download this repository into one folder. Install matching PyTorch and torchaudio builds for your hardware using the [PyTorch installer](https://pytorch.org/get-started/locally/). In a clean Python environment with those packages installed, run the following commands from the model folder.

```sh
python -m pip install -r requirements.txt
python speak.py --check
python speak.py --text "Ой, а кто это мяукает?" --output cat.wav
```

The optional SoX utility and FlashAttention were absent during the CPU test. The audio example still ran using the supplied reference and PyTorch.

The check reads only the adapter and the 9.28-second synthetic reference. The first synthesis fetches about 4.54 GB of [base weights and tokenizer assets](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3). The script verifies the pinned files and loads them locally. Use `--base-dir` to supply the same files from disk. CUDA is preferable for speed. The output is mono PCM at 24 kHz. Use a new output name each time.

Keep each line short. The example limits input to 60 characters and decoding to 70 tokens. Longer sentences can cut off. Sampling uses seed 6714 by default. A different device or library version may change the sound.

## What is included

- A rank 8 LoRA with alpha 16 and 1,605,632 learned parameters. It changes query and value projections in all 28 main talker layers. The rest of Qwen stays frozen.
- A 24 kHz FLAC speaker reference generated with [Qwen3-TTS VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign). The character was designed for this project. No recording of a real child was used in the adaptation.
- A [PEFT loader](speak.py) that attaches the adapter to the full Qwen model and checks all 112 LoRA tensors. It uses the Qwen speaker vector from the reference. Loading the adapter alone does not specify the speaker.
- [Decoding settings](decode.json), [learning history](evaluation/epochs.json) and [per-line scores](evaluation/metrics.json). Only the selected checkpoint is packaged.

## Release check

The packaged adapter was run on a Mac CPU with Python 3.10, PyTorch 2.9.1, PEFT 0.18.0 and qwen-tts 0.1.1. All 112 loaded tensors matched the training export. On a CPU test fixture, each of the 56 adapted projections matched the original implementation exactly, including the switch back to the base projection.

The first sample above comes from a fresh run of `python speak.py` with the default line and seed. It took about 130 seconds with a peak process memory footprint of about 8.6 GB to generate 2.24 seconds of audio on that Mac, including model loading from disk. GigaAM transcribed «лисичка давай играть». This is a single smoke test. The paired scores below come from the original GPU run.

## Training and evaluation

The training set contains 155 synthetic Russian lines, 273.2 seconds in total. The same synthetic character speaks in all splits. Normalized transcripts were kept separate. Twelve lines selected the checkpoint. Twelve more measured performance after selection. Four additional prompts were used only for listening and transcription.

Training ran on one Tesla T4 for 130 updates. Epoch two, at update 52, gave the lowest mean validation loss. By epoch five the training loss had fallen further and validation loss had risen to 0.8540. Reloading the selected checkpoint reproduced the validation score.

| Measure | Base with reference | Adapter with reference |
| --- | ---: | ---: |
| Validation loss, 12 lines | 0.9075 | 0.7640 |
| Confirmation loss, 12 lines | 0.8565 | 0.7545 |
| Whisper Small, normalized matches | 14/16 | 15/16 |
| GigaAM v3 CTC, normalized matches | 15/16 | 15/16 |

Loss is mean per-utterance cross entropy for the first acoustic token stream, including the stop token. Lower is better. Nine confirmation prompts improved. The word «черепаха», the greeting and the syllable instruction scored worse. The release preserves all of these examples.

Listen for stress, vowel sounds and intonation before using a recording. In a game prompt, the model pronounced «Все собрались» as «Всё собрались». The scoring script treats е and ё as the same letter, so a perfect transcript score can miss this error. Check the actual audio and rephrase the prompt if the pronunciation stays wrong.

These small tests measure new text for one synthetic speaker. They cannot establish a listener’s preference, perceived age, or suitability for teaching. Isolated letters and syllables are especially uncertain. In a separate set of game recordings the recognizer transcribed an isolated «тэ» as «ты». Have a Russian speaker listen before using the clips to teach pronunciation. The model was not evaluated on long narration or other languages.

## Provenance

The adapter uses the [Qwen3-TTS project](https://github.com/QwenLM/Qwen3-TTS) and the [PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint). The base and VoiceDesign model cards identify their upstream license as Apache-2.0. Base weights, the training corpus, and game source are separate. The bundled sample audio is synthetic.

