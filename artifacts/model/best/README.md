---
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- dense
- generated_from_trainer
- dataset_size:15282
- loss:CachedMultipleNegativesRankingLoss
- loss:MultipleNegativesRankingLoss
base_model: bkai-foundation-models/vietnamese-bi-encoder
widget:
- source_sentence: Molypden là gì ?
  sentences:
  - Titanium là gì ?
  - Từ DIY có_nghĩa_là gì ?
  - Molypden là thứ gì ?
- source_sentence: Paracetamol là gì ?
  sentences:
  - Paracetamol là thứ gì ?
  - Bóng_đè là gì ?
  - Ý_nghĩa của từ DIY là gì ?
- source_sentence: Bộ_nhớ cache là gì ?
  sentences:
  - Transistor là gì ?
  - Vua Lê_Lợi là ai ?
  - Bộ_nhớ cache là thứ gì ?
- source_sentence: Ai là Zebulon_Pike ?
  sentences:
  - Ai là Khổng_Tử ?
  - Người tên Phạm Văn Đồng là ai ?
  - Người tên Zebulon Pike là ai ?
- source_sentence: Logo của hãng Toyota là gì ?
  sentences:
  - Vua Lê_Lợi là ai ?
  - Toyota có logo là gì ?
  - NASA có logo là gì ?
pipeline_tag: sentence-similarity
library_name: sentence-transformers
metrics:
- cosine_accuracy
- cosine_accuracy_threshold
- cosine_f1
- cosine_f1_threshold
- cosine_precision
- cosine_recall
- cosine_ap
- cosine_mcc
model-index:
- name: SentenceTransformer based on bkai-foundation-models/vietnamese-bi-encoder
  results:
  - task:
      type: binary-classification
      name: Binary Classification
    dataset:
      name: viqp val
      type: viqp-val
    metrics:
    - type: cosine_accuracy
      value: 0.9901758014477766
      name: Cosine Accuracy
    - type: cosine_accuracy_threshold
      value: 0.5767968893051147
      name: Cosine Accuracy Threshold
    - type: cosine_f1
      value: 0.9901910170366546
      name: Cosine F1
    - type: cosine_f1_threshold
      value: 0.5767968893051147
      name: Cosine F1 Threshold
    - type: cosine_precision
      value: 0.988659793814433
      name: Cosine Precision
    - type: cosine_recall
      value: 0.9917269906928645
      name: Cosine Recall
    - type: cosine_ap
      value: 0.9956887159303288
      name: Cosine Ap
    - type: cosine_mcc
      value: 0.98035632075028
      name: Cosine Mcc
---

# SentenceTransformer based on bkai-foundation-models/vietnamese-bi-encoder

This is a [sentence-transformers](https://www.SBERT.net) model finetuned from [bkai-foundation-models/vietnamese-bi-encoder](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder). It maps inputs to a 768-dimensional dense vector space and can be used for semantic textual similarity, semantic search, paraphrase mining, classification, clustering, and more.

## Model Details

### Model Description
- **Model Type:** Sentence Transformer
- **Base model:** [bkai-foundation-models/vietnamese-bi-encoder](https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder) <!-- at revision 84f9d9ada0d1a3c37557398b9ae9fcedcdf40be0 -->
- **Maximum Sequence Length:** 128 tokens
- **Output Dimensionality:** 768 dimensions
- **Similarity Function:** Cosine Similarity
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Sentence Transformers on Hugging Face](https://huggingface.co/models?library=sentence-transformers)

### Full Model Architecture

```
SentenceTransformer(
  (0): Transformer({'transformer_task': 'feature-extraction', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'last_hidden_state'}}, 'module_output_name': 'token_embeddings', 'architecture': 'RobertaModel'})
  (1): Pooling({'embedding_dimension': 768, 'pooling_mode': 'mean', 'include_prompt': True})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```
Then you can load this model and run inference.
```python
from sentence_transformers import SentenceTransformer

# Download from the 🤗 Hub
model = SentenceTransformer("sentence_transformers_model_id")
# Run inference
sentences = [
    'Logo của hãng Toyota là gì ?',
    'Toyota có logo là gì ?',
    'NASA có logo là gì ?',
]
embeddings = model.encode(sentences)
print(embeddings.shape)
# [3, 768]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities)
# tensor([[1.0000, 0.9491, 0.3701],
#         [0.9491, 1.0000, 0.3753],
#         [0.3701, 0.3753, 1.0000]])
```

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

## Evaluation

### Metrics

#### Binary Classification

* Dataset: `viqp-val`
* Evaluated with [<code>BinaryClassificationEvaluator</code>](https://sbert.net/docs/package_reference/sentence_transformer/evaluation.html#sentence_transformers.sentence_transformer.evaluation.BinaryClassificationEvaluator)

| Metric                    | Value      |
|:--------------------------|:-----------|
| cosine_accuracy           | 0.9902     |
| cosine_accuracy_threshold | 0.5768     |
| cosine_f1                 | 0.9902     |
| cosine_f1_threshold       | 0.5768     |
| cosine_precision          | 0.9887     |
| cosine_recall             | 0.9917     |
| **cosine_ap**             | **0.9957** |
| cosine_mcc                | 0.9804     |

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 15,282 training samples
* Columns: <code>anchor</code>, <code>positive</code>, and <code>negative</code>
* Approximate statistics based on the first 100 samples:
  |          | anchor                                                                           | positive                                                                          | negative                                                                          |
  |:---------|:---------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|:----------------------------------------------------------------------------------|
  | type     | string                                                                           | string                                                                            | string                                                                            |
  | modality | text                                                                             | text                                                                              | text                                                                              |
  | details  | <ul><li>min: 8 tokens</li><li>mean: 12.9 tokens</li><li>max: 25 tokens</li></ul> | <ul><li>min: 8 tokens</li><li>mean: 12.87 tokens</li><li>max: 25 tokens</li></ul> | <ul><li>min: 8 tokens</li><li>mean: 12.69 tokens</li><li>max: 22 tokens</li></ul> |
* Samples:
  | anchor                                                                          | positive                                                                 | negative                                                                  |
  |:--------------------------------------------------------------------------------|:-------------------------------------------------------------------------|:--------------------------------------------------------------------------|
  | <code>Những bộ_phận cơ_thể_nào có liên_quan với ung_thư đường tiêu_hóa ?</code> | <code>Những bộ_phận nào có liên_quan với ung_thư đường tiêu_hóa ?</code> | <code>Những thực_phẩm nào tốt cho hệ tiêu_hóa ?</code>                    |
  | <code>Tên loại tiền_tệ được dùng trong khu_vực EU ?</code>                      | <code>Đồng_tiền nào được sử_dụng trong khu_vực EU ?</code>               | <code>Loại tiền_tệ nào được Pháp sử_dụng ngoài loại tiền_tệ Euro ?</code> |
  | <code>Đồng USD có mệnh_giá cao nhất là bao_nhiêu ?</code>                       | <code>Mệnh_giá cao nhất của đồng USD là bao_nhiêu ?</code>               | <code>Đồng USD sẽ là bao_nhiêu khi quy_đổi đồng Yen sang ?</code>         |
* Loss: [<code>CachedMultipleNegativesRankingLoss</code>](https://sbert.net/docs/package_reference/sentence_transformer/losses.html#cachedmultiplenegativesrankingloss) with these parameters:
  ```json
  {
      "scale": 20.0,
      "similarity_fct": "cos_sim",
      "mini_batch_size": 16,
      "mini_batch_num_tokens": null,
      "gather_across_devices": false,
      "directions": [
          "query_to_doc"
      ],
      "partition_mode": "joint",
      "hardness_mode": null,
      "hardness_strength": 0.0
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 64
- `learning_rate`: 2e-05
- `warmup_steps`: 0.1
- `weight_decay`: 0.01
- `bf16`: True
- `per_device_eval_batch_size`: 64
- `save_only_model`: True
- `load_best_model_at_end`: True
- `data_seed`: 42
- `batch_sampler`: no_duplicates

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 64
- `num_train_epochs`: 3
- `max_steps`: -1
- `learning_rate`: 2e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0.1
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.01
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1.0
- `label_smoothing_factor`: 0.0
- `bf16`: True
- `fp16`: False
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `activation_checkpointing`: False
- `activation_checkpointing_kwargs`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 64
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: True
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: True
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 42
- `data_seed`: 42
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: no_duplicates
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `warmup_ratio`: None

</details>

### Training Logs
| Epoch      | Step    | Training Loss | viqp-val_cosine_ap |
|:----------:|:-------:|:-------------:|:------------------:|
| 0.2092     | 50      | 0.0793        | -                  |
| 0.4184     | 100     | 0.0572        | -                  |
| 0.6276     | 150     | 0.0592        | -                  |
| 0.8368     | 200     | 0.0468        | 0.9954             |
| 1.0460     | 250     | 0.0460        | -                  |
| 1.2552     | 300     | 0.0390        | -                  |
| 1.4644     | 350     | 0.0397        | -                  |
| 1.6736     | 400     | 0.0322        | 0.9956             |
| 1.8828     | 450     | 0.0466        | -                  |
| 2.0921     | 500     | 0.0323        | -                  |
| 2.3013     | 550     | 0.0380        | -                  |
| **2.5105** | **600** | **0.0335**    | **0.9958**         |
| 2.7197     | 650     | 0.0371        | -                  |
| 2.9289     | 700     | 0.0351        | -                  |
| 3.0        | 717     | -             | 0.9957             |

* The bold row denotes the saved checkpoint.

### Training Time
- **Training**: 12.9 minutes
- **Evaluation**: 1.9 seconds
- **Total**: 13.0 minutes

### Framework Versions
- Python: 3.12.10
- Sentence Transformers: 6.3.0
- Transformers: 5.24.0
- PyTorch: 2.11.0+cu128
- Accelerate: 1.16.0
- Datasets: 5.2.0
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Embedding Models with Sentence Transformers](https://huggingface.co/blog/train-sentence-transformers): the end-to-end guide for training or finetuning Sentence Transformer models.
- [Introduction to Matryoshka Embedding Models](https://huggingface.co/blog/matryoshka): variable-size embeddings that can be truncated with minimal quality loss.
- [Binary and Scalar Embedding Quantization for Significantly Faster & Cheaper Retrieval](https://huggingface.co/blog/embedding-quantization): post-training compression of embedding vectors.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): train multimodal embedding models, with a Visual Document Retrieval walkthrough.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### CachedMultipleNegativesRankingLoss
```bibtex
@misc{gao2021scaling,
    title={Scaling Deep Contrastive Learning Batch Size under Memory Limited Setup},
    author={Luyu Gao and Yunyi Zhang and Jiawei Han and Jamie Callan},
    year={2021},
    eprint={2101.06983},
    archivePrefix={arXiv},
    primaryClass={cs.LG}
}
```

#### MultipleNegativesRankingLoss
```bibtex
@misc{oord2019representationlearningcontrastivepredictive,
      title={Representation Learning with Contrastive Predictive Coding},
      author={Aaron van den Oord and Yazhe Li and Oriol Vinyals},
      year={2019},
      eprint={1807.03748},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/1807.03748},
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->