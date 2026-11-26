# Accelerate on two GPUs

The current Slurm allocation requested one A100. Start a new allocation with
two GPUs on the same node, using your normal cluster access procedure, for example:

```bash
salloc -t 8:00:00 --gres=gpu:A100:2 --cpus-per-task=32 --mem=128G
```

From the new allocation, activate your training environment and check both GPUs:

```bash
source ~/scratch/envs/learning_python_env/bin/activate
python -m pip install accelerate
nvidia-smi -L
python -c 'import torch; print("Visible GPUs:", torch.cuda.device_count())'
```

Run from the repository root. This explicitly selects two local processes, one
per GPU, and does not depend on a global Accelerate configuration:

```bash
accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 model_training/accelerate_example.py
```

The example prints each process and device, then trains on synthetic data. You
should see two distinct CUDA devices. In another terminal on the allocated node,
`nvidia-smi` can show both processes; the example may finish too quickly to catch.
The per-GPU batch size is 32, so the effective batch size is 64 with two GPUs.

For your own training script, create the model, optimizer and a standard PyTorch
`DataLoader` in each process, pass them to `accelerator.prepare`, and use
`accelerator.backward(loss)`. Accelerate shards the prepared DataLoader. The
repository's `CyclingDataLoader` wraps a DataLoader: prepare its `.loader` first,
then construct a fresh wrapper around the prepared loader. `DataLoaderLite` is a
custom loader and needs explicit rank-aware sharding; passing it unchanged to
two processes repeats the data. Avoid also wrapping the model in DDP or calling
the existing `setup_ddp` when using Accelerate. Use `accelerator.print` for
single-process logging and synchronize before saving on the main process.

For gradient accumulation, use `Accelerator(gradient_accumulation_steps=N)` and
`with accelerator.accumulate(model):` around each microbatch, following the
[Accelerate guide](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation).
The effective batch size is per-GPU batch size × number of GPUs × N.

For a notebook, use `accelerate.notebook_launcher` with `num_processes=2` and
create the accelerator and training objects inside its training function. Start
with a fresh kernel before any CUDA initialization; see the
[notebook guide](https://huggingface.co/docs/accelerate/basic_tutorials/notebook).
