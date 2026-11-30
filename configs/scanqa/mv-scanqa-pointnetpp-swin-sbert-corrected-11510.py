_base_ = ['./mv-scanqa-pointnetpp-swin-sbert-12xb12.py']

answer_vocab_file = \
    'bridgeqa/precomputed/scanqa_answer_vocab_train_val.json'
num_answers = 11510

model = dict(
    qa_head=dict(num_classes=num_answers))

train_dataloader = dict(
    dataset=dict(
        dataset=dict(answer_vocab_file=answer_vocab_file)))
val_dataloader = dict(
    dataset=dict(answer_vocab_file=answer_vocab_file))
test_dataloader = dict(
    dataset=dict(answer_vocab_file=answer_vocab_file))
