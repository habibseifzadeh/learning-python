from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
from datasets import load_dataset
import numpy as np
import evaluate

checkpoint = "test-train/checkpoint-1377"

# The model weights and tokenizer were both saved into the checkpoint folder
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint)


def my_tokenize(row):
    return tokenizer(row["sentence1"], row["sentence2"], truncation=True)


dataset = load_dataset("nyu-mll/glue", "mrpc")
tokenized_datasets = dataset.map(my_tokenize, batched=True)

trainer = Trainer(
    model=model,
    args=TrainingArguments("test-eval"),
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    processing_class=tokenizer,
)

predictions = trainer.predict(tokenized_datasets["test"])
preds = np.argmax(predictions.predictions, axis=-1)

metric = evaluate.load("glue", "mrpc")
print(metric.compute(predictions=preds, references=predictions.label_ids))
print("hello")
