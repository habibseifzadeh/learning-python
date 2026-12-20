from transformers import AutoTokenizer

test = "hello, this is a test for tokenization, i want to test dogs and tokens"
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
inputs = tokenizer(test, return_tensors="pt")
decoded = tokenizer.decode(inputs["input_ids"][0])
print(decoded)
