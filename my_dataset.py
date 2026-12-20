from datasets import load_dataset
from transformers import AutoTokenizer


def my_tokenize(one_row):
    return tokenizer(one_row["sentence1"], one_row["sentence2"], truncation=True)


tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
dataset = load_dataset("nyu-mll/glue", "mrpc")
dataset_tokenized = dataset.map(my_tokenize, batched=True)
# print(dataset_tokenized["train"]["input_ids"][0])
# print(dataset_tokenized["train"]["token_type_ids"][0])
# print(dataset_tokenized["train"]["idx"][0])
# print(dataset_tokenized["train"][0])
print(dataset)
