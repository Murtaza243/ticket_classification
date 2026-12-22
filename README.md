# Support Ticket Classification

This project sorts German and English customer support tickets into one of 10 departments,
such as Billing and Payments, IT Support or Technical Support. It compares a simple
TF-IDF model with a fine-tuned transformer and shows that the dataset contains a data leak.

## Data

- [Customer Support Tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) by Tobi Bueck, license CC BY-NC 4.0
- 28,585 tickets after cleaning: 16,336 English and 12,249 German

## Run it

```bash
pip install -r requirements.txt
python data_prepare.py
python baseline.py
python finetune.py  # needs a GPU,
python ensemble.py baseline xlm-roberta-base
python check_labels.py
```