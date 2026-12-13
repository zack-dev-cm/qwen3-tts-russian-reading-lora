"""Run the synthetic Russian narrator. Uses the supplied speaker and a pinned Qwen3-TTS base."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import random

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
REVISION = "fd4b254389122332181a7c3db7f27e918eec64e3"
REF_HASH = "5f78da8e96536280409a2839f8d83c29f48965637ceb19b8fa67e775d0cda87c"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def sha(path, git=False):
    digest = hashlib.sha1() if git else hashlib.sha256()
    if git:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()

def verify_files():
    config = read(ROOT/"adapter_config.json")
    if (config["base_model_name_or_path"], config["revision"]) != (MODEL, REVISION):
        raise ValueError("Wrong base model or revision.")
    targets = {f"talker.model.layers.{i}.self_attn.{side}_proj" for i in range(28) for side in "qv"}
    if (config["peft_type"], config["r"], config["lora_alpha"]) != ("LORA", 8, 16) or set(config["target_modules"]) != targets:
        raise ValueError("Unexpected LoRA configuration.")
    state = load_file(str(ROOT/"adapter_model.safetensors"), device="cpu")
    names = {f"base_model.model.{name}.lora_{ab}.weight" for name in targets for ab in "AB"}
    if set(state) != names or sum(w.numel() for w in state.values()) != 1_605_632:
        raise ValueError("Unexpected tensors in adapter.")
    if not all(torch.isfinite(w).all() and torch.count_nonzero(w) for w in state.values()):
        raise ValueError("A tensor is empty or nonfinite.")
    ref = ROOT/"reference.flac"
    if sha(ref) != REF_HASH:
        raise ValueError("The bundled synthetic reference changed.")
    samples, rate = sf.read(ref, dtype="float32")
    if rate != 24000 or samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("The synthetic reference is not 24 kHz mono audio.")
    return state, (samples, rate)

def base_path(provided=None):
    manifest = read(ROOT/"base.json")
    if (manifest["model"], manifest["revision"]) != (MODEL, REVISION):
        raise ValueError("The base manifest changed.")
    if provided:
        directory = Path(provided).resolve()
    else:
        from huggingface_hub import snapshot_download
        directory = Path(snapshot_download(repo_id=MODEL, revision=REVISION, token=False,
            allow_patterns=[item["rfilename"] for item in manifest["files"]], max_workers=3))
    for meta in manifest["files"]:
        path = directory / meta["rfilename"]
        if not path.is_file() or path.stat().st_size != meta["size"]:
            raise ValueError(f"Missing or incomplete base file {path.name}.")
        expected = meta["lfs"]["sha256"] if "lfs" in meta else meta["blobId"]
        if sha(path, git="lfs" not in meta) != expected:
            raise ValueError(f"Wrong base file {path.name}.")
    return directory

def attach(model, expected):
    from peft import PeftModel, get_peft_model_state_dict
    adapter = PeftModel.from_pretrained(model, str(ROOT), is_trainable=False,
                                         local_files_only=True, autocast_adapter_dtype=True)
    adapter.eval().requires_grad_(False)
    if adapter.get_base_model() is not model:
        raise RuntimeError("PEFT did not inject the adapter into the supplied model.")
    actual = get_peft_model_state_dict(adapter, save_embedding_layers=False)
    if set(actual) != set(expected) or any(not torch.equal(v.detach().cpu(), expected[k]) for k,v in actual.items()):
        raise RuntimeError("The in-memory adapter differs from the release.")
    return adapter

def synthesize(text, output, *, base_dir=None, device="auto", seed=6714):
    text = text.strip()
    if not (1 <= len(text) <= 60) or any(ord(c)<32 for c in text):
        raise ValueError("Use one short line of up to 60 characters.")
    output = Path(output)
    if output.suffix.lower() != ".wav" or output.exists():
        raise ValueError("Choose a new .wav output file.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Choose a GPU runtime or use --device cpu.")
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    weights, reference = verify_files()
    directory = base_path(base_dir)
    from qwen_tts import Qwen3TTSModel
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"Loading pinned Qwen base on {device} ({dtype})", flush=True)
    engine = Qwen3TTSModel.from_pretrained(str(directory), device_map="cuda:0" if device == "cuda" else "cpu",
        dtype=dtype, attn_implementation="sdpa", local_files_only=True, use_safetensors=True)
    engine.model.eval().requires_grad_(False)
    engine.model.speech_tokenizer.model.float().eval().requires_grad_(False)
    prompt = engine.create_voice_clone_prompt(ref_audio=reference, x_vector_only_mode=True)
    adapter = attach(engine.model, weights)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    with torch.inference_mode():
        waves, rate = engine.generate_voice_clone(text=[text], language=["Russian"],
            voice_clone_prompt=prompt, **read(ROOT/"decode.json"))
    audio = np.asarray(waves[0], dtype=np.float32)
    if rate!=24000 or audio.ndim!=1 or len(audio)<1200 or not np.isfinite(audio).all() or np.max(abs(audio))<1e-4:
        raise RuntimeError("Synthesis did not return usable mono audio.")
    audio /= max(1., float(np.max(abs(audio)))/.98)
    with output.open("xb") as stream:
        sf.write(stream, audio, rate, format="WAV", subtype="PCM_16")
    print(f"Wrote {output.name} ({len(audio)/rate:.2f} s, 24 kHz mono).")
    return output

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--text", default="Лисичка! Давай играть!")
    cli.add_argument("--output", type=Path, default=Path("narrator.wav"))
    cli.add_argument("--seed", type=int, choices=None, default=6714)
    cli.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    cli.add_argument("--base-dir", type=Path, help="Local directory containing the pinned base weights and tokenizer.")
    cli.add_argument("--check", action="store_true", help="Check adapter and reference without loading the base.")
    opts = cli.parse_args()
    if opts.check:
        state, (speaker, rate) = verify_files()
        print(f"Verified {len(state)} tensors, {len(speaker)/rate:.2f} seconds of synthetic reference.")
    else:
        if not (0 <= opts.seed < 2**32):
            cli.error("Use a seed between 0 and 4294967295.")
        synthesize(opts.text, opts.output, base_dir=opts.base_dir, device=opts.device, seed=opts.seed)

