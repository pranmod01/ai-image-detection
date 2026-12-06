"""Smoke test for any registered detector: no data, no GPU needed.

Checks that a model plugs into src/train/train.py correctly, using the training
script's own num_outputs(), loss_fn() and optimizer setup:

  1. builds for every label setup, output shape is (B, num_outputs)
  2. outputs are finite for [0, 1] inputs at the dataset's 256 x 256 size
  3. one AdamW step (as in train.py) updates trainable weights and, with
     --trainable-prefix, leaves every other weight unchanged
  4. with --trainable-prefix, modules outside it stay in eval mode after
     model.train() (train.py calls it every epoch)
  5. state_dict save -> load into a fresh model gives identical outputs
     (train.py reloads best.pt this way)

Usage (from the repo root):
  python scripts/smoke_test_model.py --model clip_probe \
      --model-kwargs '{"arch": "ViT-B-32", "pretrained": null}' --trainable-prefix head
  python scripts/smoke_test_model.py --model clip_probe --trainable-prefix head  # real ViT-L-14 weights
  python scripts/smoke_test_model.py --model dct_resnet50 --model-kwargs '{"pretrained": false}'

`"pretrained": null` uses random weights: no download, tests the wiring only.
Exits non-zero on the first failed check.
"""

import argparse
import io
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.models import MODELS, build_model  # noqa: E402
from src.train.train import loss_fn, num_outputs, seed_everything  # noqa: E402

LABEL_SETUPS = ["ordinal", "regression"]


def check(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL  {msg}")
        sys.exit(1)
    print(f"ok    {msg}")


def fake_targets(label_setup: str, batch: int) -> torch.Tensor:
    if label_setup == "ordinal":
        return torch.randint(0, num_outputs("ordinal") + 1, (batch,)).float()
    return torch.rand(batch)


def run(name: str, kwargs: dict, label_setup: str, prefix: str | None,
        batch: int, size: int, device: str) -> None:
    print(f"\n== {name} / {label_setup} ==")
    k = num_outputs(label_setup)
    model = build_model(name, num_outputs=k, **kwargs).to(device)
    x = torch.rand(batch, 3, size, size, device=device)
    y = fake_targets(label_setup, batch).to(device)

    # 1-2. Shape and finiteness, in eval mode as in train.py's evaluate().
    model.eval()
    with torch.no_grad():
        out = model(x).float()
    check(tuple(out.shape) == (batch, k), f"output shape {tuple(out.shape)} == {(batch, k)}")
    check(bool(torch.isfinite(out).all()), "outputs are finite")

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    n_train = sum(p.numel() for n, p in model.named_parameters() if n in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"      trainable params: {n_train:,} / {n_total:,}")
    check(n_train > 0, "model has trainable parameters")
    if prefix:
        stray = sorted(n for n in trainable if not n.startswith(prefix))
        check(not stray, f"only '{prefix}*' parameters are trainable"
              + (f" (also: {stray[:3]}...)" if stray else ""))

    # 4. model.train() must not switch frozen modules into training mode.
    model.train()
    if prefix:
        top = prefix.split(".")[0]
        wrong = sorted(n for n, m in model.named_modules()
                       if n and not n.startswith(top) and m.training)
        check(not wrong, "frozen modules stay in eval mode after model.train()"
              + (f" (in train mode: {wrong[:3]}...)" if wrong else ""))

    # 3. One optimizer step exactly as train.py does it.
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss = loss_fn(model(x), y, label_setup)
    check(bool(torch.isfinite(loss)), f"loss is finite ({loss.item():.4f})")
    opt.zero_grad()
    loss.backward()
    opt.step()
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    check(bool(changed & trainable), "optimizer step updates trainable weights")
    if prefix:
        frozen_changed = sorted(changed - trainable)
        check(not frozen_changed, "optimizer step leaves frozen weights unchanged")

    # 5. Checkpoint round trip, like train.py's best.pt save/load.
    model.eval()
    with torch.no_grad():
        ref = model(x).float()
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    buf.seek(0)
    fresh = build_model(name, num_outputs=k, **kwargs).to(device)
    fresh.load_state_dict(torch.load(buf, map_location=device))
    fresh.eval()
    with torch.no_grad():
        again = fresh(x).float()
    check(torch.allclose(ref, again, atol=1e-5), "state_dict round trip reproduces outputs")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=f"registered name: {sorted(MODELS)}")
    ap.add_argument("--model-kwargs", default="{}", help="JSON, as model_kwargs in a train config")
    ap.add_argument("--label-setups", nargs="+", default=LABEL_SETUPS, choices=LABEL_SETUPS)
    ap.add_argument("--trainable-prefix",
                    help="assert only parameters with this name prefix train (e.g. 'head')")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--size", type=int, default=256, help="input side (dataset images are 256)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    seed_everything(0)
    kwargs = json.loads(args.model_kwargs)
    for setup in args.label_setups:
        run(args.model, kwargs, setup, args.trainable_prefix, args.batch, args.size, args.device)
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
