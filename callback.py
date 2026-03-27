from transformers import TrainerCallback
import numpy as np

class F1EarlyStoppingCallback(TrainerCallback):
    def __init__(self, eval_dataset, tokenizer, patience=3, batch_size=8):
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.patience = patience
        self.batch_size = batch_size
        self.best_score = -np.inf
        self.counter = 0

    def on_step_end(self, args, state, control, **kwargs):
        # Run evaluation at the end of each save step
        if state.global_step % args.save_steps == 0:
            model = kwargs['model']

            report, _ = evaluate(
                model, 
                self.tokenizer, 
                self.eval_dataset['prompt'], 
                self.eval_dataset['narrative'],
                batch_size=self.batch_size
            )

            current_score = report.get('f1_weighted', 0)
            
            if current_score > self.best_score:
                self.best_score = current_score
                self.counter = 0
            else:
                self.counter += 1

            print(f"[Callback] Current f1_weighted: {current_score:.4f}, Best so far: {self.best_score:.4f}, Patience counter: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                print("[Callback] Early stopping triggered!")
                control.should_training_stop = True

        return control
