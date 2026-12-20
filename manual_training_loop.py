"""
A training loop written by hand, to show what `trainer.train()` does for you.

It fine-tunes the same model on the same data as dynamic_padding_eval_epoc.py
(bert-base-uncased on GLUE MRPC), but every step that Trainer hides is written
out here in plain PyTorch. Read it top to bottom next to that file.

Run:
    python manual_training_loop.py                      # full training (3 epochs)
    MAX_TRAIN_STEPS=50 python manual_training_loop.py   # quick demo run
"""

import os

import evaluate
import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_scheduler,
)

CHECKPOINT = "bert-base-uncased"
OUTPUT_DIR = "manual-train"
NUM_EPOCHS = 3  # TrainingArguments default: num_train_epochs=3
BATCH_SIZE = 8  # TrainingArguments default: per_device_train_batch_size=8
LEARNING_RATE = 5e-5  # TrainingArguments default: learning_rate=5e-5
LOGGING_STEPS = 50  # like TrainingArguments(logging_steps=...)

# Set this (or the MAX_TRAIN_STEPS environment variable) to a small number
# such as 50 to stop early and see the whole flow in a minute or two.
MAX_TRAIN_STEPS = int(os.environ["MAX_TRAIN_STEPS"]) if "MAX_TRAIN_STEPS" in os.environ else None


# ---------------------------------------------------------------------------
# 1. Data prep for PyTorch
#    Trainer does this for you: it silently drops dataset columns the model's
#    forward() does not accept (sentence1, sentence2, idx), and it accepts
#    "label" as well as "labels". Here we must do it ourselves.
# ---------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)


def my_tokenize(row):
    return tokenizer(row["sentence1"], row["sentence2"], truncation=True)


dataset = load_dataset("nyu-mll/glue", "mrpc")
tokenized_datasets = dataset.map(my_tokenize, batched=True)

tokenized_datasets = tokenized_datasets.remove_columns(["sentence1", "sentence2", "idx"])
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")  # model expects "labels"
tokenized_datasets.set_format("torch")  # return torch tensors instead of Python lists

print("Columns the model will receive:", tokenized_datasets["train"].column_names)


# ---------------------------------------------------------------------------
# 2. DataLoaders
#    Trainer does this for you in get_train_dataloader() / get_eval_dataloader().
#    The collator pads each batch only up to the longest sentence in that batch
#    (dynamic padding), so batch shapes change from batch to batch.
# ---------------------------------------------------------------------------
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

train_dataloader = DataLoader(
    tokenized_datasets["train"],
    shuffle=True,  # Trainer shuffles the training set every epoch too
    batch_size=BATCH_SIZE,
    collate_fn=data_collator,
)
eval_dataloader = DataLoader(
    tokenized_datasets["validation"],
    batch_size=BATCH_SIZE,
    collate_fn=data_collator,
)

for batch in train_dataloader:
    print("One batch:", {k: v.shape for k, v in batch.items()})
    break


# ---------------------------------------------------------------------------
# 3. Model + a quick sanity check
#    Because the batch contains "labels", the model computes the loss itself
#    (cross-entropy for classification) and returns it as outputs.loss.
#    Trainer relies on exactly this in compute_loss().
# ---------------------------------------------------------------------------
model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT, num_labels=2)

outputs = model(**batch)
print("Loss before training:", outputs.loss.item())
print("Logits shape:", outputs.logits.shape)  # (batch_size, num_labels)


# ---------------------------------------------------------------------------
# 4. Optimizer + learning-rate scheduler
#    Trainer does this for you in create_optimizer_and_scheduler(): AdamW and
#    a linear decay from LEARNING_RATE down to 0 over all training steps.
# ---------------------------------------------------------------------------
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

num_training_steps = NUM_EPOCHS * len(train_dataloader)
if MAX_TRAIN_STEPS is not None:
    num_training_steps = min(num_training_steps, MAX_TRAIN_STEPS)

lr_scheduler = get_scheduler(
    "linear",
    optimizer=optimizer,
    num_warmup_steps=0,
    num_training_steps=num_training_steps,
)
print("Total training steps:", num_training_steps)


# ---------------------------------------------------------------------------
# 5. Device
#    Trainer picks the device for you (via Accelerate). On a Mac with Apple
#    silicon that is "mps"; on an NVIDIA machine it is "cuda".
# ---------------------------------------------------------------------------
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
model.to(device)
print("Training on:", device)


# ---------------------------------------------------------------------------
# 7. Evaluation loop (defined before the training loop so it can be called
#    after every epoch).
#    Trainer does this for you in evaluate() when eval_strategy="epoch", and
#    your compute_metrics() function does the argmax + metric part.
# ---------------------------------------------------------------------------
def evaluate_model():
    metric = evaluate.load("glue", "mrpc")
    model.eval()  # turns off dropout
    for eval_batch in eval_dataloader:
        eval_batch = {k: v.to(device) for k, v in eval_batch.items()}
        with torch.no_grad():  # no gradients needed: faster, less memory
            logits = model(**eval_batch).logits
        predictions = torch.argmax(logits, dim=-1)
        metric.add_batch(
            predictions=predictions.cpu().numpy(),
            references=eval_batch["labels"].cpu().numpy(),
        )
    model.train()  # back to training mode
    return metric.compute()


# ---------------------------------------------------------------------------
# 6. The training loop: this is the heart of trainer.train()
# ---------------------------------------------------------------------------
progress_bar = tqdm(range(num_training_steps))
completed_steps = 0
running_losses = []

model.train()  # turns on dropout
for epoch in range(NUM_EPOCHS):
    for batch in train_dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**batch)  # forward pass: predictions + loss
        loss = outputs.loss
        loss.backward()  # backward pass: compute a gradient for every weight

        optimizer.step()  # nudge every weight using its gradient
        lr_scheduler.step()  # lower the learning rate a little
        optimizer.zero_grad()  # clear gradients, otherwise they add up

        completed_steps += 1
        progress_bar.update(1)
        running_losses.append(loss.item())

        if completed_steps % LOGGING_STEPS == 0:
            avg_loss = np.mean(running_losses)
            lr = lr_scheduler.get_last_lr()[0]
            progress_bar.write(f"step {completed_steps}: loss={avg_loss:.4f} lr={lr:.2e}")
            running_losses = []

        if completed_steps >= num_training_steps:
            break

    print(f"Epoch {epoch + 1} evaluation:", evaluate_model())

    if completed_steps >= num_training_steps:
        break


# ---------------------------------------------------------------------------
# 8. Save
#    Trainer does this for you every save_steps (500 by default), which is
#    where your test-train/checkpoint-500, -1000 and -1377 folders came from.
#    You can load this folder with from_pretrained("manual-train"), exactly
#    like another_evaluation.py loads a checkpoint.
# ---------------------------------------------------------------------------
model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("Saved model and tokenizer to", OUTPUT_DIR)

# Where would Accelerate fit? To train on several GPUs or use mixed
# precision, you wrap the model, optimizer and dataloaders with
# accelerate.Accelerator().prepare(...) and call accelerator.backward(loss)
# instead of loss.backward(). Trainer does that for you internally.
