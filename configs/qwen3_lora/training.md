# Training settings of the released model

`training.json` holds the settings used to train the released model.

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-0.6B-Base`, revision `da87bfb6` |
| Adapter | LoRA rank 16, alpha 32, dropout 0.05 on q, k, v, o projections |
| Head | linear layer on the last token, 3 classes |
| Loss | cross-entropy, class weights 1 / 1 / 1 |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0.01, cosine schedule, 3% warmup |
| Batch | 64 per GPU, 2 GPUs |
| Max length | 64 tokens |
| Precision | bf16 |
| Epochs | 3, early stopping patience 2 |
| Checkpoint selection | validation macro F1 |
| Seed | 42 |
| Dataset | `korean-name-patterns` |

Validation macro F1 was 0.99474, 0.99576 and 0.99533 after epochs 1, 2 and 3. The epoch-2
checkpoint is the released model.

The keys under `training` map one-to-one to the command-line flags of `src/qwen3_lora/train.py`
(`learning_rate` becomes `--learning-rate`). The full command is in the top-level README.
