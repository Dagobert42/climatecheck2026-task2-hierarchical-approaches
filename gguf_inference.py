#!/usr/bin/env python3
import argparse
import os
import sys

from llama_cpp import Llama

from huggingface_hub import snapshot_download

from ft_prep import build_complex_prompt


REPO_ID = "unsloth/Qwen3-8B-GGUF"
Q4_NAME = "Qwen3-8B-Q4_K_M.gguf"
Q8_NAME = "Qwen3-8B-Q8_0.gguf"


def _ensure_models(model_dir: str) -> None:
    os.makedirs(model_dir, exist_ok=True)

    q4_path = os.path.join(model_dir, Q4_NAME)
    q8_path = os.path.join(model_dir, Q8_NAME)

    need_q4 = not os.path.exists(q4_path)
    need_q8 = not os.path.exists(q8_path)
    if not (need_q4 or need_q8):
        return

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    allow = []
    if need_q4:
        allow.append(f"*{Q4_NAME}*")
    if need_q8:
        allow.append(f"*{Q8_NAME}*")

    snapshot_download(
        repo_id=REPO_ID,
        local_dir=model_dir,
        allow_patterns=allow,
    )


def _pick_gguf(model_dir: str, quant: str) -> str:
    if quant == "4bit":
        return os.path.join(model_dir, Q4_NAME)
    if quant == "8bit":
        return os.path.join(model_dir, Q8_NAME)
    raise ValueError(f"Unsupported quantization: {quant}")


def _apply_chat(user_content: str) -> str:
    system_prompt = "You are a helpful assistant."
    return (
        "<|im_start|>system\n"
        f"{system_prompt}<|im_end|>\n"
        "<|im_start|>user\n"
        f"{user_content}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def _strip_thinking(text: str) -> str:
    if not text:
        return text
    end_tag = "</think>"
    idx = text.find(end_tag)
    if idx != -1:
        return text[idx + len(end_tag) :].strip()
    return text.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", default="models/unsloth-Qwen3-8B-GGUF")
    p.add_argument("--quantization", choices=["4bit", "8bit"], default="4bit")
    args = p.parse_args()

    _ensure_models(args.model_dir)
    model_path = _pick_gguf(args.model_dir, args.quantization)

    llm = Llama(
        model_path=model_path,
        n_ctx=4096,
        n_gpu_layers=-1,
        verbose=False,
    )

    stdin_text = sys.stdin.read()
    claims = [line.strip() for line in stdin_text.splitlines() if line.strip()]
    if not claims:
        claim = input("Claim: ").strip()
        if claim:
            claims = [claim]

    for claim in claims:
        prompt = _apply_chat(build_complex_prompt(claim))
        out = llm(
            prompt,
            max_tokens=2048,
            temperature=0.6,
            top_p=0.95,
            stop=["<|im_end|>"],
            echo=False,
        )
        raw_text = out["choices"][0]["text"]
        text = _strip_thinking(raw_text)
        sys.stdout.write(text + "\n")


if __name__ == "__main__":
    main()
