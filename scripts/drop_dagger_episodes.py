#!/usr/bin/env python3
"""Drop selected episodes from a DAgger output folder (zarr + sidecars).

Example (remove junk ep2=4f and ep3=11.6s from morning run)::

    python scripts/drop_dagger_episodes.py \\
      --root /media/lenovo/data/kian/kai0_dagger_1130 \\
      --drop 2,3
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.replay_buffer import ReplayBuffer  # noqa: E402


def _parse_drop(s: str) -> set[int]:
    out: set[int] = set()
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        out.add(int(part))
    return out


def _renumber_intervention(inter_dir: Path, n0: int, drop: set[int]) -> None:
    kept: list[np.ndarray] = []
    for i in range(n0):
        if i in drop:
            continue
        p = inter_dir / f"episode_{i}.npy"
        if not p.exists():
            raise FileNotFoundError(p)
        kept.append(np.load(p))
    for p in list(inter_dir.glob("episode_*.npy")):
        p.unlink()
    for new_i, arr in enumerate(kept):
        np.save(inter_dir / f"episode_{new_i}.npy", arr)
        print(
            f"  intervention[{new_i}] len={len(arr)} drag={int(arr.sum())}",
            flush=True,
        )


def _renumber_model_traj_meta(mt: Path, n0: int, drop: set[int]) -> None:
    infer = mt / "infer"
    stage = mt / "_renumber_stage"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    (stage / "infer").mkdir()

    new_i = 0
    mapping: list[tuple[int, int]] = []
    for i in range(n0):
        if i in drop:
            print(f"  drop meta/infer ep{i}", flush=True)
            continue
        meta_p = mt / f"episode_{i:04d}.meta.json"
        infer_p = infer / f"episode_{i:04d}.npz"
        meta = json.loads(meta_p.read_text())
        meta["episode_id"] = new_i
        meta["infer_sidecar"] = f"episode_{new_i:04d}.npz"
        (stage / f"episode_{new_i:04d}.meta.json").write_text(
            json.dumps(meta, indent=2) + "\n"
        )
        if infer_p.exists():
            shutil.copy2(infer_p, stage / "infer" / f"episode_{new_i:04d}.npz")
        mapping.append((i, new_i))
        new_i += 1

    for p in mt.glob("episode_*.meta.json"):
        p.unlink()
    for p in infer.glob("episode_*.npz"):
        p.unlink()
    for p in stage.glob("episode_*.meta.json"):
        shutil.move(str(p), str(mt / p.name))
    for p in (stage / "infer").glob("episode_*.npz"):
        shutil.move(str(p), str(infer / p.name))
    shutil.rmtree(stage)
    print(f"  renumber mapping old->new: {mapping}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument(
        "--drop",
        type=str,
        required=True,
        help="Comma-separated episode indices to drop (original ids).",
    )
    args = ap.parse_args()
    root: Path = args.root
    drop = _parse_drop(args.drop)
    if not drop:
        raise SystemExit("empty --drop")

    zarr_path = root / "replay_buffer.zarr"
    mt_zarr = root / "model_traj" / "replay_buffer.zarr"
    inter_dir = root / "intervention"
    mt = root / "model_traj"

    rb = ReplayBuffer.create_from_path(str(zarr_path), mode="r+")
    n0 = int(rb.n_episodes)
    print(f"collect before: {n0} eps, frames={int(rb.episode_ends[-1])}", flush=True)
    bad = sorted(i for i in drop if i < 0 or i >= n0)
    if bad:
        raise SystemExit(f"out of range episode ids: {bad} (n={n0})")

    for idx in sorted(drop, reverse=True):
        print(f"delete collect ep{idx} ...", flush=True)
        rb.delete_episode(idx)
    print(
        f"collect after: {rb.n_episodes} eps, frames={int(rb.episode_ends[-1])}",
        flush=True,
    )

    if mt_zarr.exists():
        mrb = ReplayBuffer.create_from_path(str(mt_zarr), mode="r+")
        print(
            f"model before: {mrb.n_episodes} eps, frames={int(mrb.episode_ends[-1])}",
            flush=True,
        )
        for idx in sorted(drop, reverse=True):
            print(f"delete model_traj ep{idx} ...", flush=True)
            mrb.delete_episode(idx)
        print(
            f"model after: {mrb.n_episodes} eps, frames={int(mrb.episode_ends[-1])}",
            flush=True,
        )

    print("renumber intervention ...", flush=True)
    _renumber_intervention(inter_dir, n0, drop)

    if mt.exists():
        print("renumber model_traj meta/infer ...", flush=True)
        _renumber_model_traj_meta(mt, n0, drop)

    # verify
    rb2 = ReplayBuffer.create_from_path(str(zarr_path), mode="r")
    ends = np.asarray(rb2.episode_ends[:])
    print(f"FINAL n_ep={len(ends)} ends={ends.tolist()}", flush=True)
    prev = 0
    for i, e in enumerate(ends):
        n = int(e) - prev
        inter = np.load(inter_dir / f"episode_{i}.npy")
        if len(inter) != n:
            raise RuntimeError(f"ep{i}: inter {len(inter)} != frames {n}")
        print(
            f"  ep{i}: {n} frames ({n / 20:.1f}s) drag={int(inter.sum())}",
            flush=True,
        )
        prev = int(e)
    print("OK", flush=True)


if __name__ == "__main__":
    main()
