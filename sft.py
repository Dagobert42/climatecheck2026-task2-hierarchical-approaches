from unsloth import FastLanguageModel
import torch
from datasets import load_dataset, Features, Sequence, Value
from trl import SFTConfig, SFTTrainer
from transformers import DataCollatorForSeq2Seq, EarlyStoppingCallback
from unsloth.chat_templates import get_chat_template, train_on_responses_only
import os

max_seq_length = 4096
load_in_4bit = False
dtype = None
steps_ratio = 0.05
seed = 3407

hf_token = os.environ.get("HF_TOKEN", None)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-8B",
    max_seq_length=max_seq_length,
    load_in_4bit=load_in_4bit,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=seed,
    use_rslora=False,
    loftq_config=None,
)

dataset = load_dataset(
    "json",
    data_files="data/claim_narrative_data_train_hierarchical_messages.jsonl",
    split="train",
)

augmentation_dataset = load_dataset(
    "json",
    data_files="data/claim_narrative_augmentations_hierarchical_messages.jsonl",
    split="train",
    keep_in_memory=False,
)

splits = dataset.train_test_split(test_size=0.2, seed=42)
train_data = splits["train"]
val_data = splits["test"]

tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")

def formatting_prompts_func(examples):
    texts = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
        )
        for messages in examples["messages"]
    ]
    return {"text": texts}

augmentation_dataset = augmentation_dataset.map(
    formatting_prompts_func,
    batched=True,
    batch_size=64,
    writer_batch_size=64,
    remove_columns=augmentation_dataset.column_names,
    load_from_cache_file=False,
    desc="Formatting augmentation prompts",
)
train_data = train_data.map(formatting_prompts_func, batched=True)
val_data = val_data.map(formatting_prompts_func, batched=True)

class SafeSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs.loss if isinstance(outputs, dict) else outputs[0]
        return (loss, outputs) if return_outputs else loss

def make_trainer(
    train_ds,
    eval_ds=None,
    *,
    output_dir="outputs",
    epochs=3,
    use_early_stopping=True,
    early_stopping_patience=3,
    per_device_train_batch_size=32,
    gradient_accumulation_steps=8,
    learning_rate=2e-4,
    warmup_steps=5,
    weight_decay=0.01,
    lr_scheduler_type="linear",
):
    eval_strategy = "steps" if eval_ds is not None else "no"
    save_strategy = "steps"

    args = SFTConfig(
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_steps=warmup_steps,
        num_train_epochs=epochs,
        learning_rate=learning_rate,
        logging_steps=steps_ratio,
        optim="adamw_8bit",
        weight_decay=weight_decay,
        lr_scheduler_type=lr_scheduler_type,
        seed=seed,
        output_dir=output_dir,
        report_to="none",
        save_strategy=save_strategy,
        save_steps=steps_ratio,
        eval_strategy=eval_strategy,
        eval_steps=steps_ratio if eval_ds is not None else None,
        load_best_model_at_end=(use_early_stopping and eval_ds is not None),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    callbacks = []
    if use_early_stopping and eval_ds is not None:
        callbacks = [EarlyStoppingCallback(early_stopping_patience)]

    trainer = SafeSFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer),
        packing=True,
        callbacks=callbacks,
        args=args,
    )

    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )
    return trainer

def save_and_upload_merged(repo_id: str, local_dir: str):
    # model.save_pretrained_merged(local_dir, tokenizer, save_method="merged_16bit")
    model.push_to_hub_merged(repo_id, tokenizer, save_method="merged_16bit", token=hf_token)

trainer_aug = make_trainer(
    augmentation_dataset,
    val_data,
    output_dir="outputs/aug",
    epochs=10,
    use_early_stopping=True,
)
trainer_aug.train()
# save_and_upload_merged("Dagobert42/Qwen3-8B-cc26-narr-aug-only", "Qwen3-8B-cc26-narrhier--hiera-merged_aug-only")

trainer_main = make_trainer(
    train_data,
    val_data,
    output_dir="outputs/main",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    epochs=10,
    use_early_stopping=True,
)
trainer_main.train()

trainer_val_tune = make_trainer(
    val_data,
    eval_ds=None,
    output_dir="outputs/val_tune",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,
    epochs=2,
    use_early_stopping=False,
)
trainer_val_tune.train()

save_and_upload_merged("Dagobert42/Qwen3-8B-cc26-narr-aug-ft", "Qwen3-8B-cc26-narr-merged_aug-ft")
