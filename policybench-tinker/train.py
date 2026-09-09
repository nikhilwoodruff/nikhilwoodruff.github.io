"""LoRA supervised fine-tuning on Tinker (Thinking Machines).

Default base model is Thinking Machines' own `thinkingmachines/Inkling-Small`;
`thinkingmachines/Inkling` (the larger one) or any other Tinker model works
with the same command. Requires TINKER_API_KEY.

    python train.py --data data/train/train.jsonl --epochs 2

The script wraps tinker-cookbook's standard supervised loop (batched
forward_backward + optim_step with a linear LR decay, periodic checkpoints,
held-out NLL), then records the final sampler checkpoint path in
<log-path>/sampler_path.txt for evaluate.py.

`--dry-run` renders the dataset with the model's renderer and reports token
lengths without contacting Tinker.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path


def render_stats(data_path: str, base_model: str, renderer_name: str, limit: int):
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.supervised.data import conversation_to_datum
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(base_model)
    renderer = get_renderer(renderer_name, tokenizer)
    lengths, trained = [], []
    with open(data_path) as handle:
        for index, line in enumerate(handle):
            if index >= limit:
                break
            conversation = json.loads(line)["messages"]
            datum = conversation_to_datum(
                conversation,
                renderer,
                max_length=None,
                train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
            )
            lengths.append(datum.model_input.length)
            trained.append(int((datum.loss_fn_inputs["weights"].to_numpy() > 0).sum()))
    return {
        "examples_checked": len(lengths),
        "tokens_max": max(lengths),
        "tokens_mean": sum(lengths) / len(lengths),
        "target_tokens_mean": sum(trained) / len(trained),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/train/train.jsonl")
    parser.add_argument("--base-model", default="thinkingmachines/Inkling-Small")
    parser.add_argument("--renderer", default=None, help="default: model's recommended")
    parser.add_argument("--log-path", default=None)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=16384)
    parser.add_argument("--holdout", type=int, default=50, help="held-out examples")
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from tinker_cookbook import model_info

    renderer_name = args.renderer or model_info.get_recommended_renderer_name(
        args.base_model
    )
    stats = render_stats(args.data, args.base_model, renderer_name, limit=200)
    print(f"renderer={renderer_name} token stats (first 200): {stats}")
    if stats["tokens_max"] > args.max_length:
        sys.exit(
            f"longest rendered example ({stats['tokens_max']} tokens) exceeds "
            f"--max-length {args.max_length}; raise it so answers are not truncated"
        )
    if args.dry_run:
        return
    if not os.environ.get("TINKER_API_KEY"):
        sys.exit("TINKER_API_KEY is not set")

    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised import train
    from tinker_cookbook.supervised.data import FromConversationFileBuilder
    from tinker_cookbook.supervised.types import ChatDatasetBuilderCommonConfig

    stamp = time.strftime("%Y%m%d-%H%M%S")
    log_path = args.log_path or (
        f"runs/{args.base_model.split('/')[-1].lower()}-r{args.lora_rank}-{stamp}"
    )
    common = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=args.base_model,
        renderer_name=renderer_name,
        max_length=args.max_length,
        batch_size=args.batch_size,
        train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE,
    )
    dataset = FromConversationFileBuilder(
        common_config=common,
        file_path=str(Path(args.data).resolve()),
        test_size=args.holdout,
        shuffle_seed=0,
    )
    config = train.Config(
        log_path=log_path,
        model_name=args.base_model,
        recipe_name="policybench_sft",
        renderer_name=renderer_name,
        dataset_builder=dataset,
        learning_rate=args.lr,
        lr_schedule="linear",
        num_epochs=args.epochs,
        lora_rank=args.lora_rank,
        save_every=args.save_every,
        eval_every=args.eval_every,
    )
    Path(log_path).mkdir(parents=True, exist_ok=True)
    (Path(log_path) / "train_args.json").write_text(
        json.dumps({**vars(args), "renderer": renderer_name}, indent=2)
    )
    asyncio.run(train.main(config))

    final = checkpoint_utils.get_last_checkpoint(log_path, required_key="sampler_path")
    if final is None or not final.sampler_path:
        sys.exit("training finished but no sampler checkpoint was recorded")
    (Path(log_path) / "sampler_path.txt").write_text(final.sampler_path + "\n")
    print(f"sampler checkpoint: {final.sampler_path}")
    print(f"next: python evaluate.py --sampler-path {final.sampler_path}")


if __name__ == "__main__":
    main()
