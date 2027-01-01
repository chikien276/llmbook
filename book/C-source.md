# C · From source to chapter

- [model/transformer.py](../model/transformer.py) — Transformer.forward and Transformer.generate in [0](00.md).
- [tests/test_model.py](../tests/test_model.py) — test_attention_matches_naive in [1](01.md), test_initial_loss_is_uniform and test_ignore_index in Chapter 3.
- [model/config.py](../model/config.py) — ModelConfig.head_dim and [model/attention.py](../model/attention.py) — CausalSelfAttention.forward in [2](02.md). The [small configuration](../configs/model_5m.yaml) supplies the widths.
- [data/prepare_tinystories.py](../data/prepare_tinystories.py) — train_tokenizer and main in [0](00.md) and [3](03.md). See [6](06.md) and [11](11.md) for later goals.
- [training/dataloader.py](../training/dataloader.py) — TokenLoader._gather and eval_batches in [3](03.md).
- [training/trainer.py](../training/trainer.py) — evaluate and train in [3](03.md). Compare [scripts/sanity_train.py](../scripts/sanity_train.py), overfit.
- [training/optimizer.py](../training/optimizer.py) — build_optimizer in [1](01.md). See [12](12.md) for lr_at.

- [model/transformer.py](../model/transformer.py) — Transformer.forward and Transformer.__init__ (tied weights), [training/trainer.py](../training/trainer.py) — train (backward, accumulation, clipping and step), [tests/test_model.py](../tests/test_model.py) — test_all_params_get_finite_grads in [4](04.md).

## Planned reading

- [model/transformer.py](../model/transformer.py) — Transformer.forward in [5](05.md) and [7](07.md). Block.forward in [10](10.md). Transformer.generate in [15](15.md).
- [model/attention.py](../model/attention.py) — CausalSelfAttention.forward in [8](08.md). [model/rope.py](../model/rope.py) — apply_rope in [9](09.md).
- [model/rmsnorm.py](../model/rmsnorm.py) — RMSNorm.forward and [model/swiglu.py](../model/swiglu.py) — SwiGLU.forward in [10](10.md).
- [training/checkpoint.py](../training/checkpoint.py) — save_checkpoint and load_checkpoint in [13](13.md).
- [scripts/bench_gpu.py](../scripts/bench_gpu.py) — timeit and main in [14](14.md). Compare [scripts/stress_gpu.py](../scripts/stress_gpu.py), main, for hardware checks.
- [configs/model_20m.yaml](../configs/model_20m.yaml) and [configs/model_100m.yaml](../configs/model_100m.yaml) — compare model sizes in [16](16.md).
