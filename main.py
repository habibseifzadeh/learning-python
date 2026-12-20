from torch import tensor
import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedTokenizerBase,
    DistilBertTokenizerFast,
    DistilBertPreTrainedModel,
)

sentence1 = "I've been waiting for a HuggingFace course my whole life. Let's see how tokenization is tokenized"
sentence2 = "I hate this so much!"
raw_inputs = [sentence1, sentence2]
# inputs_tensor = tensor(raw_inputs)
tokenizer: DistilBertTokenizerFast = AutoTokenizer.from_pretrained(
    "distilbert-base-uncased-finetuned-sst-2-english"
)
model: DistilBertPreTrainedModel = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased-finetuned-sst-2-english", num_labels=2
)
sentence1_tokens = tokenizer.tokenize(sentence1)
sentence2_tokens = tokenizer.tokenize(sentence2)
sentence1_input_ids = tokenizer.convert_tokens_to_ids(sentence1_tokens)
sentence2_input_ids = tokenizer.convert_tokens_to_ids(sentence2_tokens)
sentence1_prepared = (
    [tokenizer.cls_token_id] + sentence1_input_ids + [tokenizer.sep_token_id]
)
sentence2_prepared = (
    [tokenizer.cls_token_id] + sentence2_input_ids + [tokenizer.sep_token_id]
)
final_input = tokenizer.pad(
    {"input_ids": [sentence1_prepared, sentence2_prepared]}, return_tensors="pt"
)
automatic = tokenizer(raw_inputs, return_tensors="pt", padding=True, truncation=True)
print(automatic)
first_output = model(**final_input)
automatic_output = model(**automatic)
first_probabilities = torch.nn.functional.softmax(first_output.logits, dim=-1)
automatic_probabilities = torch.nn.functional.softmax(automatic_output.logits, dim=-1)
print(first_probabilities)
print(automatic_probabilities)
