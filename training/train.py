"""Train the model on Albanian clips, on one GPU with 24 GB.

    python training/train.py training/configs/finetune.yaml
    python training/train.py training/configs/pass1.yaml --resume CHECKPOINT

Every config describes one stage of the training. Progress goes to log.jsonl in
the output folder, next to the latest checkpoint.
"""

import argparse
import json
import math
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import yaml
from dataset import Clips, Collator, plan_epoch
from torch import nn
from torch.utils.data import DataLoader
from torchao.optim import AdamW8bit
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

TRAINED_LANGUAGES = 'ar de el en es fr it ja ko nl pl pt vi zh'.split()
STATE_FILE = 'training_state.pt'


@dataclass
class Config:
    """The settings of one training stage."""

    model: str  # where to start: a checkpoint folder or a name on Hugging Face
    manifest: str
    output: str
    learning_rate: float
    epochs: int = 1
    batch_size: int = 8  # clips on the GPU at once
    clips_per_step: int = 128  # clips behind every update of the weights
    warmup: float = 0.05  # share of all steps in which the learning rate rises
    # share in which it falls at the end, 1.0 means all steps after the warm-up
    decay: float = 1.0
    final_lr_ratio: float = 0.0  # where it ends, as a share of `learning_rate`
    # checkpoint whose optimiser state to continue with
    optimizer_from: str | None = None
    # start <|sq|> as the average of the trained languages
    init_language_token: bool = False
    # weights in 32 bits instead of 16, for a GPU with 32 GB
    full_precision: bool = False
    save_every: int = 300
    evaluate_every: int = 200
    workers: int = 3
    seed: int = 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('config', type=Path)
    parser.add_argument('--resume',
                        type=Path,
                        help='checkpoint folder of an interrupted run')
    args = parser.parse_args()
    train(Config(**yaml.safe_load(args.config.read_text())), args.resume)


def train(config: Config, resume: Path | None = None) -> None:
    """Run one stage from start to end, or from the checkpoint `resume` on."""
    output = Path(config.output)
    if not resume and list(output.glob('checkpoint-*')):
        raise FileExistsError(
            f'{output} already holds a trained model, set another output')
    torch.manual_seed(config.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    output.mkdir(parents=True, exist_ok=True)
    log_file = output / 'log.jsonl'

    manifest = pd.read_parquet(config.manifest)
    training = manifest[manifest.split == 'train']
    held_out = manifest[manifest.split == 'dev']
    durations = training.duration.tolist()
    steps = [
        step for epoch in range(config.epochs)
        for step in plan_epoch(durations, config.batch_size,
                               config.clips_per_step, config.seed, epoch)
    ]

    source = resume or config.model
    processor = AutoProcessor.from_pretrained(source)
    init_language_token = config.init_language_token and not resume
    model = load_model(source, processor, init_language_token,
                       config.full_precision)
    optimizer = AdamW8bit(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.learning_rate,
        weight_decay=0.0,
        block_size=256,
        # with ordinary rounding, small updates would be lost
        bf16_stochastic_round=True,
    )
    done = 0
    if resume:
        done = load_state(resume, optimizer, restore_random_state=True)
    elif config.optimizer_from:
        load_state(Path(config.optimizer_from), optimizer)

    loader = DataLoader(
        Clips(training),
        batch_sampler=[batch for step in steps[done:] for batch in step],
        collate_fn=Collator(processor, training=True),
        num_workers=config.workers,
        pin_memory=True,
        # its own generator leaves the global random state to the optimiser
        generator=torch.Generator(),
    )
    hours = sum(durations) / 3600
    log(log_file,
        clips=len(training),
        hours=round(hours, 1),
        steps=len(steps),
        done=done)

    model.train()
    batches = iter(loader)
    for number, step in enumerate(steps[done:], done + 1):
        learning_rate = config.learning_rate * lr_factor(
            number - 1, len(steps), config)
        for group in optimizer.param_groups:
            group['lr'].fill_(learning_rate)
        loss, norm = optimizer_step(model, optimizer,
                                    [next(batches) for _ in step])
        log(log_file,
            step=number,
            loss=round(loss, 4),
            grad_norm=round(norm, 3),
            lr=learning_rate)

        last = number == len(steps)
        if len(held_out) and (last or number % config.evaluate_every == 0):
            dev_loss = evaluate(model, processor, held_out, config)
            log(log_file, step=number, dev_loss=round(dev_loss, 4))
        if last or number % config.save_every == 0:
            save_checkpoint(output, number, model, processor, optimizer)


def load_model(path: str | Path,
               processor,
               init_language_token: bool,
               full_precision: bool = False) -> nn.Module:
    """Load the weights, ready to be trained."""
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        path,
        dtype=torch.float32 if full_precision else torch.bfloat16,
        # otherwise Transformers downloads extra GPU code for training
        use_kernels=False,
    )
    if init_language_token:
        ids = processor.tokenizer.convert_tokens_to_ids
        with torch.no_grad():
            embeddings = model.get_input_embeddings().weight
            trained = embeddings[ids(
                [f'<|{code}|>' for code in TRAINED_LANGUAGES])]
            embeddings[ids('<|sq|>')] = trained.float().mean(0).to(
                embeddings.dtype)
    # this part only times words and has no share in the loss
    model.alignment_head.requires_grad_(False)
    model.activation_checkpointing_enable()
    return model.to('cuda' if torch.cuda.is_available() else 'cpu')


def lr_factor(step: int, total: int, config: Config) -> float:
    """The share of the full learning rate: rising, constant, then falling."""
    warmup = math.ceil(config.warmup * total)
    decay = min(round(config.decay * total), total - warmup)
    if step < warmup:
        return step / warmup
    if step < total - decay:
        return 1.0
    falling = step - (total - decay)
    return 1.0 - (1.0 - config.final_lr_ratio) * falling / decay


def optimizer_step(model: nn.Module, optimizer: torch.optim.Optimizer,
                   batches: list[dict]) -> tuple[float, float]:
    """Update the weights once from several batches.

    Returns loss per token and gradient norm.
    """
    tokens = sum(count_targets(batch) for batch in batches)
    total = 0.0
    for batch in batches:
        loss = summed_loss(model, batch) / tokens
        with frozen_batchnorm_statistics(model):
            loss.backward()
        total += float(loss.detach())
    norm = nn.utils.clip_grad_norm_(model.parameters(),
                                    1.0,
                                    error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return total, float(norm)


def summed_loss(model: nn.Module, batch: dict) -> torch.Tensor:
    """Cross-entropy summed over the tokens of the transcripts, without the
    prompts."""
    batch = {
        name: value.to(model.device, non_blocking=True)
        for name, value in batch.items()
    }
    labels = batch.pop('labels')
    targets = labels != -100
    with torch.autocast(model.device.type, dtype=torch.bfloat16):
        hidden = model.model(**batch, use_cache=False).last_hidden_state
        logits = model.proj_out(hidden[targets])
    return nn.functional.cross_entropy(logits.float(),
                                       labels[targets],
                                       reduction='sum')


def count_targets(batch: dict) -> int:
    return int((batch['labels'] != -100).sum())


@contextmanager
def frozen_batchnorm_statistics(model: nn.Module):
    """Keep the backward pass from changing the running statistics of
    BatchNorm.

    Gradient checkpointing repeats the forward pass there, which would count
    every batch twice.
    """
    layers = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
    momentum = [layer.momentum for layer in layers]
    for layer in layers:
        layer.momentum = 0.0
    try:
        yield
    finally:
        for layer, value in zip(layers, momentum, strict=True):
            layer.momentum = value


@torch.no_grad()
def evaluate(model: nn.Module, processor, held_out: pd.DataFrame,
             config: Config) -> float:
    """The loss per token on the held-out clips."""
    model.eval()
    loader = DataLoader(
        Clips(held_out),
        batch_size=config.batch_size,
        collate_fn=Collator(processor, training=False),
        num_workers=config.workers,
        generator=torch.Generator(),
    )
    loss, tokens = 0.0, 0
    for batch in loader:
        loss += float(summed_loss(model, batch))
        tokens += count_targets(batch)
    model.train()
    return loss / tokens


def save_checkpoint(output: Path, step: int, model, processor,
                    optimizer) -> None:
    """Save the weights and all that is needed to resume, then delete the
    previous checkpoint."""
    previous = list(output.glob('checkpoint-*'))
    temporary = output / f'tmp-{step}'
    model.save_pretrained(temporary)
    processor.save_pretrained(temporary)
    state = {
        'step': step,
        'optimizer': optimizer.state_dict(),
        'random_state': torch.get_rng_state(),
        'cuda_random_state': torch.cuda.get_rng_state_all(),
    }
    torch.save(state, temporary / STATE_FILE)
    temporary.rename(output / f'checkpoint-{step}')
    for path in previous:
        shutil.rmtree(path)


def load_state(checkpoint: Path,
               optimizer: torch.optim.Optimizer,
               restore_random_state: bool = False) -> int:
    """Load the optimiser state of a checkpoint.

    Returns the step it was saved at.
    """
    state = torch.load(checkpoint / STATE_FILE,
                       map_location='cpu',
                       weights_only=True)
    optimizer.load_state_dict(state['optimizer'])
    if restore_random_state:
        torch.set_rng_state(state['random_state'])
        torch.cuda.set_rng_state_all(state['cuda_random_state'])
    return state['step']


def log(file: Path, **record) -> None:
    """Print a record and add it to the log, one JSON object per line."""
    line = json.dumps({'time': time.strftime('%Y-%m-%d %H:%M:%S'), **record})
    print(line, flush=True)
    with file.open('a', encoding='utf-8') as lines:
        lines.write(line + '\n')


if __name__ == '__main__':
    main()
