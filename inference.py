#!/usr/bin/env python3
import argparse
import gc
import json
import os
os.environ["CODECARBON_LOG_LEVEL"] = "error"

import torch
import pandas as pd
from unsloth import FastLanguageModel
from transformers import AutoTokenizer, pipeline, GenerationConfig, set_seed
from datasets import load_from_disk

from taxo import TAXONOMY, taxonomy_str
from ft_prep import *

from tqdm import tqdm
from codecarbon import track_emissions
import warnings


def clear_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def clean_and_validate(generated_text: str, allowed_keys: set) -> str:
    raw = generated_text  # keep original for warnings
    generated_text = (generated_text or "").strip()

    if not generated_text:
        warnings.warn("clean_and_validate: empty input; defaulting to '0_0'", RuntimeWarning)
        print(f"[WARN] Could not process output (empty). Raw={raw!r}")
        return "0_0"

    parsed = None

    try:
        parsed = json.loads(generated_text)
    except Exception as e_json:
        try:
            parsed = ast.literal_eval(generated_text)
        except Exception as e_lit:
            if "->" in generated_text:
                parsed = [generated_text]
                warnings.warn(
                    "clean_and_validate: output was not JSON/list; treating as a single 'key -> value' item",
                    RuntimeWarning,
                )
                print(f"[WARN] Non-JSON output treated as single item. Raw={raw!r}")
            else:
                warnings.warn(
                    f"clean_and_validate: could not parse output (not JSON / not Python literal / no '->'); "
                    f"defaulting to '0_0'. json_error={type(e_json).__name__} literal_error={type(e_lit).__name__}",
                    RuntimeWarning,
                )
                print(f"[WARN] Could not process output (unparseable). Raw={raw!r}")
                return "0_0"

    if not isinstance(parsed, list):
        warnings.warn(
            f"clean_and_validate: parsed output is {type(parsed).__name__}, expected list; defaulting to '0_0'",
            RuntimeWarning,
        )
        print(f"[WARN] Could not process output (not a list). ParsedType={type(parsed).__name__} Raw={raw!r}")
        return "0_0"

    valid_ids = []
    dropped = 0
    for item in parsed:
        if not isinstance(item, str):
            dropped += 1
            continue
        if "->" not in item:
            dropped += 1
            continue
        key = item.split("->", 1)[0].strip()
        if key in allowed_keys:
            valid_ids.append(key)
        else:
            dropped += 1

    if not valid_ids:
        warnings.warn(
            "clean_and_validate: no valid taxonomy keys found; defaulting to '0_0'",
            RuntimeWarning,
        )
        print(f"[WARN] Could not process output (no valid keys). Raw={raw!r}")
        return "0_0"

    if dropped:
        warnings.warn(
            f"clean_and_validate: dropped {dropped} item(s) due to formatting/unknown keys",
            RuntimeWarning,
        )
        print(f"[WARN] Dropped {dropped} item(s). Parsed={parsed!r} Raw={raw!r}")

    valid_ids = sorted(set(valid_ids))
    if valid_ids == ["0_0"]:
        return "0_0"

    valid_ids = [k for k in valid_ids if k != "0_0"]
    return ";".join(valid_ids) if valid_ids else "0_0"


def main(args):
    clear_vram()

    set_seed(args.seed)
    model_id = args.model_dir
    model_name = model_id.split("/")[-1]

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    classifier = pipeline(
        task="text-generation",
        model=model_id,
        tokenizer=tokenizer,
        trust_remote_code=True,
        device=0 if torch.cuda.is_available() else -1,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    )

    ds = load_from_disk("data/claim_narrative_dataset/test")
    test_df = ds.to_pandas()
    claims = test_df["claim"].astype(str).tolist()

    allowed_keys = set(TAXONOMY.keys())

    def _apply_chat(user_content: str) -> str:
        if not args.thinking:
            user_content += " /no_think"
        messages = [{"role": "user", "content": user_content}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.thinking,
        )

    def _build_gen_config():
        gen_config = GenerationConfig.from_model_config(classifier.model.config)
        gen_config.max_new_tokens = 4096
        gen_config.eos_token_id = tokenizer.eos_token_id
        gen_config.pad_token_id = tokenizer.eos_token_id
        gen_config.do_sample = True  # DO NOT use greedy decoding
        gen_config.top_k = 20
        gen_config.min_p = 0
        gen_config.temperature = 0.6 if args.thinking else 0.7
        gen_config.top_p = 0.95 if args.thinking else 0.8
        return gen_config

    def _extract_response(prompt: str, out) -> str:
        generated_full = out[0]["generated_text"]
        generated_only = generated_full[len(prompt):].strip()
        reasoning_end = generated_only.find("</think>")
        if reasoning_end > -1:
            return generated_only[reasoning_end + len("</think>"):].strip()
        return generated_only

    def _level1_codes_from_pred(pred_list):
        if not isinstance(pred_list, list) or not pred_list:
            return None
        codes = []
        for item in pred_list:
            if not isinstance(item, str):
                continue
            code = item.split("->", 1)[0].strip()
            if code in taxonomy_level_1:
                codes.append(code)
        if not codes or "0_0" in codes:
            return ["0_0"]
        return sorted(set(codes))


    raw_outputs = []
    if args.prompt_mode == "hierarchical":
        lvl1_prompts = [_apply_chat(build_level_1_prompt(c)) for c in claims]
        print(f"Processing {len(lvl1_prompts)} claims (level 1)...")

        lvl1_outputs_clean = []
        for i in tqdm(range(0, len(lvl1_prompts), args.batch_size), total=len(lvl1_prompts)):
            batch = lvl1_prompts[i: i + args.batch_size]
            outputs = classifier(batch, generation_config=_build_gen_config())
            for prompt, out in zip(batch, outputs):
                pure_response = _extract_response(prompt, out)
                lvl1_outputs_clean.append(pure_response)

        lvl2_prompts = []
        for claim, lvl1_pred in zip(claims, lvl1_outputs_clean):
            lvl1_codes = _level1_codes_from_pred(lvl1_pred)
            lvl2_prompts.append(
                _apply_chat(build_level_2_prompt(claim))
            )

        print(f"Processing {len(lvl2_prompts)} claims (level 2)...")

        preds = []
        for i in tqdm(range(0, len(lvl2_prompts), args.batch_size), total=len(lvl2_prompts)):
            batch = lvl2_prompts[i: i + args.batch_size]
            outputs = classifier(batch, generation_config=_build_gen_config())
            for prompt, out in zip(batch, outputs):
                raw_outputs.append(out[0]["generated_text"])
                pure_response = _extract_response(prompt, out)
                preds.append(clean_and_validate(pure_response, allowed_keys))
        final_predictions = preds
    else:
        formatted_prompts = [
            _apply_chat(
                build_complex_prompt(c)
                if args.prompt_mode == "complex"
                else build_simple_prompt(c)
            )
            for c in claims
        ]
        print(f"Processing {len(formatted_prompts)} claims...")
        preds = []
        for i in tqdm(range(0, len(formatted_prompts), args.batch_size), total=len(formatted_prompts)):
            batch = formatted_prompts[i: i + args.batch_size]
            outputs = classifier(batch, generation_config=_build_gen_config())
            for prompt, out in zip(batch, outputs):
                raw_outputs.append(out[0]["generated_text"])
                pure_response = _extract_response(prompt, out)
                preds.append(clean_and_validate(pure_response, allowed_keys))
        final_predictions = preds

    test_df["narrative"] = final_predictions
    test_df["outputs"] = raw_outputs

    out_path = (
        f"results/{model_name}"
        f"{('_' + args.prompt_mode) if args.prompt_mode != 'simple' else ''}"
        f"{'_reasoning' if args.thinking else ''}"
        f"{'_' + str(args.seed) if args.seed!=42 else ''}.csv"
    )

    test_df.to_csv(out_path, index=False)

    print(f"Narrative Classification complete. Saved to {out_path}")
    clear_vram()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="Qwen/Qwen3-8B")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument(
        "--prompt_mode",
        choices=["simple", "complex", "hierarchical"],
        default="simple",
        help="Prompting strategy: simple (default), complex, or hierarchical."
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible generation (default: 42)."
    )

    args = parser.parse_args()

    model_name = args.model_dir.split("/")[-1]
    experiment_name = (
        f"{model_name}"
        f"{('_' + args.prompt_mode) if args.prompt_mode != 'simple' else ''}"
        f"{'_reasoning' if args.thinking else ''}"
        f"{'_' + str(args.seed) if args.seed!=42 else ''}"
    )

    tracked_main = track_emissions(
        project_name="ClimateCheck2026",
        save_to_api=False,
        experiment_id=experiment_name
    )(main)

    tracked_main(args)