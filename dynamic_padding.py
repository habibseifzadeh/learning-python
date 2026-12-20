from transformers import (
    DataCollatorWithPadding,
    AutoTokenizer,
    TrainingArguments,
    AutoModelForSequenceClassification,
    Trainer,
)
from datasets import load_dataset
import numpy as np
import evaluate

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")


def my_tokenize(row):
    return tokenizer(row["sentence1"], row["sentence2"], truncation=True)


dataset = load_dataset("nyu-mll/glue", "mrpc")
tokenized_datasets = dataset.map(my_tokenize, batched=True)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
training_args = TrainingArguments("test-train")
model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased", num_labels=2
)
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=data_collator,
    processing_class=tokenizer,
)
trainer.train()
predictions = trainer.predict(tokenized_datasets["validation"])
preds = np.argmax(predictions.predictions, axis=-1)
metric = evaluate.load("glue", "mrpc")
result = metric.compute(predictions=preds, references=predictions.label_ids)

print(result)
