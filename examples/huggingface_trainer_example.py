#!/usr/bin/env python3
"""
Example demonstrating how to use ThumbAICallback with Hugging Face Trainer.
"""

from thumb_ai.integrations import ThumbAICallback

# In a real training script with Hugging Face:
#
# from transformers import Trainer, TrainingArguments
#
# thumb_callback = ThumbAICallback(
#     horizon_steps=500,
#     gpu_cost_per_hour=3.65,      # e.g. H100 GPU
#     num_gpus=8,                  # Distributed training on 8 GPUs
#     auto_stop=True,              # Automatically halt when TCV drops below threshold
#     check_interval_steps=100,
#     save_report_path="training_reports/tcv_summary.json"
# )
#
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=dataset,
#     callbacks=[thumb_callback]
# )
# trainer.train()

print("ThumbAICallback configured and ready for Hugging Face Trainer integration.")
