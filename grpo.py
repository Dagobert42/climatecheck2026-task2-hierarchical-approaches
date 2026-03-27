import torch
from datasets import load_dataset, load_from_disk
from trl import SFTConfig, SFTTrainer, GRPOConfig, GRPOTrainer
from transformers import DataCollatorForSeq2Seq
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import os
from datetime import datetime
import argparse
from unsloth import FastLanguageModel

from inference import clean_and_validate
from taxo import TAXONOMY, CLASS_REWARDS


allowed_keys = set(TAXONOMY.keys())

def correctness_reward(prompts, completions, codes=None, **kwargs):
        rewards = []
        for comp, gt in zip(completions, codes):
            final = extract_final_answer(comp)
            pred = clean_and_validate(final, allowed_keys)
            gt = str(gt).strip()
            rewards.append(2.0 if pred == gt else 0.0)
        return rewards


def correctness_reward_mod(prompts, completions, codes=None, **kwargs):
    rewards = []
    for comp, gt in zip(completions, codes):
        final = extract_final_answer(comp)
        pred = clean_and_validate(final, allowed_keys)
        gt = str(gt).strip()
        rewards.append((2.0 if gt == "0_0" else 1.0
        )if pred == gt else 0.0)
    return rewards


def weighted_signed_reward(prompts, completions, codes=None, **kwargs):
    rewards = []
    for comp, gt in zip(completions, codes):
        final = extract_final_answer(comp)
        pred = clean_and_validate(final, allowed_keys)
        gt = str(gt).strip()

        weight = CLASS_REWARDS.get(gt, 0.0)

        if pred == gt:
            rewards.append(weight)
        else:
            rewards.append(-weight)

    return rewards


def think_tag_reward(completions, **kwargs):
    rewards = []
    for comp in completions:
        rewards.append(0.2 if ("<think>" in comp and "</think>" in comp) else 0.0)
    return rewards


def brevity_reward(prompts, completions, codes=None, **kwargs):
    rewards = []
    THRESHOLD = 250
    SCALE = 0.5

    for comp, gt in zip(completions, codes):
        final = extract_final_answer(comp)
        pred = clean_and_validate(final, allowed_keys)
        gt = str(gt).strip()

        if pred != gt:
            rewards.append(0.0)
            continue

        n = len(comp.strip().split())
        if n <= THRESHOLD:
            rewards.append(0.0)
        else:
            excess = n - THRESHOLD
            rewards.append(-SCALE * (excess / THRESHOLD))

    return rewards


def extract_final_answer(text: str) -> str:
    t = (text or "").strip()
    end = t.find("</think>")
    if end > -1:
        return t[end + len("</think>") :].strip()
    return t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", action="store_true")
    args = parser.parse_args()

    max_seq_length = 8192
    load_in_4bit = True
    seed = 3407

    # -----------------------
    # Model + tokenizer
    # -----------------------
    hf_token = os.environ.get("HF_TOKEN", None)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="unsloth/Qwen3-8B",
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=load_in_4bit,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=32,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # -----------------------
    # Warmup SFT
    # -----------------------

    if args.warmup:
        sft_train = load_dataset(
            "json",
            data_files="data/claim_narrative_explanations_messages.jsonl",
            split="train",
        )["train"]

        def format_batch(examples):
            texts = [
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                    enable_thinking=True,
                )
                for messages in examples["messages"]
            ]
            return {"text": texts}

        sft_train = sft_train.map(format_batch, batched=True, remove_columns=sft_train.column_names)

        sft_args = SFTConfig(
            output_dir="outputs/warmup_sft",
            per_device_train_batch_size=4,
            gradient_accumulation_steps=4,
            num_train_epochs=2,
            learning_rate=2e-4,
            warmup_steps=5,
            weight_decay=0.01,
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            seed=seed,
        )

        sft_trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=sft_train,
            eval_dataset=sft_val,
            dataset_text_field="text",
            max_seq_length=max_seq_length,
            data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
            packing=True,
            args=sft_args,
        )

        sft_trainer = train_on_responses_only(
            sft_trainer,
            instruction_part="<|im_start|>user\n",
            response_part="<|im_start|>assistant\n",
        )

        sft_trainer.train()

    # -----------------------
    # GRPO
    # -----------------------
    grpo_path = "data/claim_narrative_grpo"
    grpo_train = load_from_disk(grpo_path)

    def _apply_chat_prompt(p: str) -> str:
        messages = [{"role": "user", "content": p}]
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

    def _ensure_prompt_is_text(ds):
        if "prompt" not in ds.column_names:
            raise ValueError("GRPO dataset must contain a 'prompt' column.")
        if len(ds) > 0 and isinstance(ds[0]["prompt"], list):
            return ds  # conversational format
        if len(ds) == 0:
            return ds
        if isinstance(ds[0]["prompt"], str):
            return ds.map(lambda ex: {"prompt": _apply_chat_prompt(ex["prompt"])})
        raise ValueError("Unsupported prompt format in GRPO dataset.")

    grpo_train = _ensure_prompt_is_text(grpo_train)
    print(f"\nSAMPLE PROMPT:\n{grpo_train[0]["prompt"]}\n")

    max_prompt_length = 2048
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = f"outputs/grpo/run_{timestamp}"

    grpo_args = GRPOConfig(
        output_dir=run_dir,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_generations=8,
        learning_rate=5e-6,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        weight_decay=0.1,
        optim="paged_adamw_8bit",
        max_prompt_length=max_prompt_length,
        max_completion_length=max_seq_length - max_prompt_length,
        max_steps=250,
        logging_strategy="steps",
        logging_steps=5,
        save_strategy="no",
        report_to="tensorboard",
        logging_dir=f"{run_dir}/logs",
        seed=seed,
    )

    print("Train using correctness_reward_mod and brevity_reward.")
    grpo_trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[weighted_signed_reward, brevity_reward],
        args=grpo_args,
        train_dataset=grpo_train,
    )

    grpo_trainer.train()
    model.push_to_hub_merged(
        "Dagobert42/Qwen3-8B-cc26-narr-grpo-cot",
        tokenizer,
        save_method="merged_16bit",
        token=hf_token,
    )


if __name__ == "__main__":
    main()
