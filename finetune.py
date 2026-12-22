import argparse
import numpy as np
import torch 
from datasets import Dataset
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import AutoModelForSequenceClassification, AutoTokenizer, EarlyStoppingCallback
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments, set_seed

from evaluation import evaluate, load_split

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="FacebookAI/xlm-roberta-base")
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--learning-rate", type=float, default=2e-5)
parser.add_argument("--max-length", type=int, default=256)
args = parser.parse_args()
set_seed(42)

train, validation, test = load_split("train"), load_split("validation"), load_split("test")
departments = sorted(train["department"].unique())
ids = {name: i for i, name in enumerate(departments)}

# Rare departments count more, like class_weight="balanced" in the baseline
weights = torch.tensor(compute_class_weight(
    "balanced", classes=np.array(departments), y=train["department"]), dtype=torch.float)


class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """
        Compute class-weighted cross-entropy loss for Hugging Face Trainer.
        Input:
            model 
            inputs dict 
            return_outputs
        Output:
            loss tensor or (loss, outputs) tuple
        """
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=weights.to(outputs.logits.device))
        return (loss, outputs) if return_outputs else loss


tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=len(departments),
    id2label=dict(enumerate(departments)), label2id=ids)


def tokenize(table):
    """
    Tokenize ticket texts and map departments to label IDs.
    Input:
        pandas table
    Output:
        tokenized Hugging Face Dataset
    """
    data = Dataset.from_dict({
        "text": table["text"].tolist(),
        "labels": table["department"].map(ids).tolist()})
    return data.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.max_length),
        batched=True, remove_columns="text")


def compute_metrics(result):
    """
    Compute macro F1 from evaluation logits.
    Input:
        EvalPrediction result
    Output:
        dict with macro_f1
    """
    predicted = np.argmax(result.predictions, axis=-1)
    return {"macro_f1": f1_score(result.label_ids, predicted, average="macro")}


trainer = WeightedTrainer(
    model=model,
    args=TrainingArguments(
        output_dir="models/checkpoints",
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        warmup_steps=0.1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",              
        save_strategy="epoch",
        save_total_limit=1,                
        save_only_model=True,               
        load_best_model_at_end=True,        
        metric_for_best_model="macro_f1",
        report_to="none",
        seed=42),
    train_dataset=tokenize(train),
    eval_dataset=tokenize(validation),
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])   # stop when it stops improving
trainer.train()

logits = trainer.predict(tokenize(test)).predictions
probabilities = torch.softmax(torch.tensor(logits), dim=-1).numpy()
predicted = [departments[i] for i in logits.argmax(axis=-1)]
name = args.model.rstrip("/").split("/")[-1]
evaluate(name, test, predicted, probabilities, departments)
trainer.save_model(f"models/{name}")