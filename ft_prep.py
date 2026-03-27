import argparse
import json
from datasets import load_from_disk
from taxo import TAXONOMY, taxonomy_str, taxonomy_level_1, taxonomy_level_2
from tqdm import tqdm

def build_simple_prompt(claim):
    return f"""You are an expert in detecting climate change related disinformation.

Your task is to classify the claim using the provided taxonomy.

Taxonomy:
{taxonomy_str}

Rules:
- Output ONLY a valid JSON list of strings.
- Each item MUST be exactly "key -> value" where key is a taxonomy code and value is its narrative name.
- If no disinformation is found, output: ["0_0 -> No disinformation narrative"]
- Do not output anything else.

Claim: "{claim}"
Output:"""

def build_complex_prompt(claim):
    return f"""You are an expert in detecting climate change related disinformation.

Your task is to classify the claim using the provided taxonomy.

Taxonomy:
{taxonomy_str}

Follow this 3-step reasoning process internally before answering:

Step 1 — Extract the core assertion(s):
- Identify the main factual claim(s).
- If multiple distinct claims appear, you may assign multiple labels.
- If the claim(s) supports climate science, output: ["0_0 -> No disinformation narrative"].

Step 2 — Identify the high-level narrative group:
- 1_x: Climate change is not happening / not worsening (trend, impacts denied), denies warming, melt, sea level, extremes, ocean warming, or says it’s cold so warming isn’t real
- 2_x: Humans/CO2 are not causing climate change (attribution denied), natural cycles, CO₂ irrelevant/not rising, emissions too small, greenhouse effect questioned, etc.
- 3_x: Climate change is not harmful/is beneficial/minimal, warming is good, it's only a little, health/security is not impacted, plants love CO₂
- 4_x: Climate solutions or policies won’t work/are harmful, Renewables can’t work, policies are ineffective, too hard, we need fossil fuels
- 5_x: Climate science or movement is unreliable/conspiracy, scientists are lying, data manipulated, alarmist agenda, climate is a hoax/conspiracy

Step 3 — Choose the most specific sub-label:
- Prefer the most precise match.
- Use multiple labels ONLY if the claim contains clearly separable assertions.

Output Rules:
- Output ONLY a valid JSON list of strings.
- Each item MUST be exactly "key -> value" where key is a taxonomy code and value is its narrative name.
- If no disinformation is found, output: ["0_0 -> No disinformation narrative"]
- Do not output anything else.

Claim: "{claim}"
Output:"""


def build_level_1_prompt(claim):
    return f"""You are an expert in detecting climate change related disinformation.

Your task is to classify the claim using the provided taxonomy.

Taxonomy:
{taxonomy_str}

Start by following these two steps:

Step 1 — Extract the core assertion(s):
- Identify the main factual claim(s).
- If multiple distinct claims appear, you may assign multiple labels.
- If the claim(s) supports climate science, output: ["0_0 -> No disinformation narrative"].

Step 2 — Identify the high-level narrative group(s):
- 1_x: Climate change is not happening / not worsening (trend, impacts denied), denies warming, melt, sea level, extremes, ocean warming, or says it’s cold so warming isn’t real
- 2_x: Humans/CO2 are not causing climate change (attribution denied), natural cycles, CO₂ irrelevant/not rising, emissions too small, greenhouse effect questioned, etc.
- 3_x: Climate change is not harmful/is beneficial/minimal, warming is good, it's only a little, health/security is not impacted, plants love CO₂
- 4_x: Climate solutions or policies won’t work/are harmful, Renewables can’t work, policies are ineffective, too hard, we need fossil fuels
- 5_x: Climate science or movement is unreliable/conspiracy, scientists are lying, data manipulated, alarmist agenda, climate is a hoax/conspiracy

Claim: "{claim}"
Output:"""


def build_level_2_prompt(claim):
    return f"""
Now complete step 3 using your answers from step 2:

Step 3 — Choose the most specific sub-label:
- Prefer the most precise match.
- Use multiple labels ONLY if the claim contains clearly separable assertions.

Output Rules:
- Output ONLY a valid JSON list of strings.
- Each item MUST be exactly "key -> value" where key is a taxonomy code and value is its narrative name.
- If no disinformation is found, output: ["0_0 -> No disinformation narrative"]
- Do not output anything else.

Claim: "{claim}"
Output:"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path passed to load_from_disk")
    parser.add_argument(
        "--split",
        default=None,
        help="Split to load (e.g., train/validation/test). If omitted, load dataset as-is."
    )
    parser.add_argument(
        "--prompt_mode",
        choices=["simple", "complex", "hierarchical"],
        default="simple",
        help="Prompting strategy: simple (default), complex, or hierarchical."
    )
    args = parser.parse_args()

    data = load_from_disk(args.data)
    ds = data[args.split] if args.split else data

    claims = ds["claim"]
    narratives = ds["narrative"]

    messages_all = []
    for claim, codes in tqdm(zip(claims, narratives), total=len(claims)):
        if codes == "0_0":
            level2_target = ["0_0 -> No disinformation narrative"]
            level1_target_codes = ["0_0"]
            level1_target = ["0_0 -> No disinformation narrative"]
        else:
            parts = [c.strip() for c in str(codes).split(";") if c.strip()]
            level2_target = [f"{c} -> {TAXONOMY[c]}" for c in parts]

            prefixes = sorted({c.split("_", 1)[0] for c in parts})
            level1_target_codes = [f"{p}_0" for p in prefixes]
            level1_target = [f"{c} -> {TAXONOMY[c]}" for c in level1_target_codes]

        if args.prompt_mode == "hierarchical":
            messages = [
                {"role": "user", "content": build_level_1_prompt(claim)},
                {"role": "assistant", "content": json.dumps(level1_target, ensure_ascii=False)},
                {"role": "user", "content": build_level_2_prompt(claim)},
                {"role": "assistant", "content": json.dumps(level2_target, ensure_ascii=False)},
            ]
        else:
            if args.prompt_mode == "complex":
                prompt_fn = build_complex_prompt
            else:  # simple (default)
                prompt_fn = build_simple_prompt

            messages = [
                {"role": "user", "content": prompt_fn(claim)},
                {"role": "assistant", "content": json.dumps(level2_target, ensure_ascii=False)},
            ]

        messages_all.append({"messages": messages})

    print(f"SAMPLE:\n\n{json.dumps(messages_all[0], ensure_ascii=False, indent=2)}\n")

    suffix = f"_{args.split}" if args.split else ""
    mode_suffix = f"_{args.prompt_mode}"
    out_path = f"{args.data}{suffix}{mode_suffix}_messages.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(messages_all, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
