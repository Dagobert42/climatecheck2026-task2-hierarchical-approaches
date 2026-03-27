#!/usr/bin/env python3

import json
from collections import Counter

import numpy as np
from datasets import load_from_disk
from tqdm import tqdm

from taxo import TAXONOMY, taxonomy_str
from ft_prep import build_complex_prompt


def build_reasoning_prompt(claim: str) -> str:
    return f"""You are an expert in detecting climate change related disinformation.
You get a claim and your task is to classify the claim using the taxonomy codes provided.

Rules:
- Output ONLY a valid JSON list of strings.
- Each item MUST be exactly "key -> value" where key is a taxonomy code and value is its narrative name.
- If no disinformation is found, output: ["0_0 -> No disinformation narrative"]
- Do not output anything else.

Taxonomy:
{taxonomy_str}

Claim: "{claim}"
Output:"""


def codes_to_targets(codes_raw: str):
    codes_raw = str(codes_raw).strip()

    if not codes_raw or codes_raw == "0_0":
        return ["0_0 -> No disinformation narrative"]

    parts = [c.strip() for c in codes_raw.split(";") if c.strip()]

    seen = set()
    deduped = []
    for c in parts:
        if c not in seen:
            seen.add(c)
            deduped.append(c)

    out = []
    for c in deduped:
        if c == "0_0":
            out.append("0_0 -> No disinformation narrative")
        else:
            if c not in TAXONOMY:
                raise KeyError(f"Unknown taxonomy code in data: {c}")
            out.append(f"{c} -> {TAXONOMY[c]}")
    return out


def format_codes(codes_raw: str) -> str:
    codes_raw = str(codes_raw).strip()
    if not codes_raw or codes_raw == "0_0":
        return "0_0"
    parts = [c.strip() for c in codes_raw.split(";") if c.strip()]
    seen = set()
    out = []
    for c in parts:
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return ";".join(out) if out else "0_0"


def build_assistant_content(explanation: str, target_list) -> str:
    think_block = f"<think>{explanation}</think>"
    json_block = json.dumps(target_list, ensure_ascii=False)
    return f"{think_block}\n{json_block}"


def compute_inverse_frequency(ds):
    label_counts = Counter()
    for sample in ds:
        codes = [c.strip() for c in str(sample["narrative"]).split(";") if c.strip()]
        if not codes:
            codes = ["0_0"]
        label_counts.update(codes)

    inverse_frequency = {k: 1.0 / v for k, v in label_counts.items()}
    return inverse_frequency, label_counts


def sample_weighted(ds, inverse_frequency, n_samples: int, seed: int = 42):
    rng = np.random.default_rng(seed)

    weights = []
    for sample in ds:
        codes = [c.strip() for c in str(sample["narrative"]).split(";") if c.strip()]
        if not codes:
            codes = ["0_0"]
        w = 0.0
        for c in codes:
            if c not in inverse_frequency:
                raise KeyError(f"Missing inverse_frequency for code: {c}")
            w += inverse_frequency[c]
        weights.append(w)

    ALPHA = 0.5
    weights = np.array(weights, dtype=float)
    weights = weights ** ALPHA
    
    probs = weights / weights.sum()
    indices = rng.choice(len(ds), size=n_samples, replace=True, p=probs)
    return indices.tolist()


if __name__ == "__main__":
    claim_narrative_train_path = "data/claim_narrative_dataset/train"
    # explanations_data_path = "data/claim_narrative_explanations"
    out_grpo_path = "data/claim_narrative_grpo"
    # explanations_jsonl_path = "data/claim_narrative_explanations_messages.jsonl"
    

    claim_narrative_train = load_from_disk(claim_narrative_train_path)
    print(f"Loaded claim_narrative_train rows: {len(claim_narrative_train)}")

    required_cols = {"claim", "narrative"}
    missing = required_cols - set(claim_narrative_train.column_names)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    inverse_frequency, label_counts = compute_inverse_frequency(claim_narrative_train)
    print(f"Unique codes in train: {len(label_counts)}")

    sampled_indices = sample_weighted(
        claim_narrative_train, inverse_frequency=inverse_frequency, n_samples=400, seed=42
    )
    sampled_ds = claim_narrative_train.select(sampled_indices)
    print(f"Sampled rows for GRPO: {len(sampled_ds)}")

    prompts = []
    codes_col = []
    narratives_col = []

    for claim, codes_raw in tqdm(zip(sampled_ds["claim"], sampled_ds["narrative"]), total=len(sampled_ds)):
        prompt = build_complex_prompt(claim)
        codes_fmt = format_codes(codes_raw)
        targets = codes_to_targets(codes_fmt)

        prompts.append(prompt)
        codes_col.append(codes_fmt)
        narratives_col.append(targets)

    grpo_ds = sampled_ds.select(range(len(sampled_ds))).remove_columns(
        [c for c in sampled_ds.column_names if c in ("prompt", "codes", "narratives")]
    )
    grpo_ds = grpo_ds.add_column("prompt", prompts)
    grpo_ds = grpo_ds.add_column("codes", codes_col)
    grpo_ds = grpo_ds.add_column("narratives", narratives_col)
    grpo_ds = grpo_ds.select_columns(["prompt", "narratives", "codes"])
    print(grpo_ds[0])

    print(f"GRPO dataset rows: {len(grpo_ds)}")
    grpo_ds.save_to_disk(out_grpo_path)

    # explanations_ds = load_from_disk(explanations_data_path)
    # print(f"Loaded explanations dataset rows: {len(explanations_ds)}")

    # claims = explanations_ds["claim"]
    # narratives = explanations_ds["narrative"]
    # explanations = explanations_ds["explanation"]

    # messages_all = []
    # for i in range(len(claims)):
    #     claim = claims[i]
    #     codes_raw = narratives[i]
    #     explanation = explanations[i]

    #     prompt = build_reasoning_prompt(claim)
    #     target_list = codes_to_targets(codes_raw)
    #     assistant_content = build_assistant_content(explanation, target_list)

    #     messages = [
    #         {"role": "user", "content": prompt},
    #         {"role": "assistant", "content": assistant_content},
    #     ]
    #     messages_all.append({"messages": messages})

    # print(f"Explanations messages rows: {len(messages_all)}")

    # with open(explanations_jsonl_path, "w", encoding="utf-8") as f:
    #     for message in messages_all:
    #         f.write(json.dumps(message, ensure_ascii=False) + "\n")
