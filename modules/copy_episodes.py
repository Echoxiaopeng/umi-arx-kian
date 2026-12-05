"""Copy selected episodes from one dataset into a new sibling dataset.

Supports UMI zarr (``replay_buffer.zarr`` + ``videos/`` + optional
``intervention/``) and LeRobot v2.1. Destination episodes are renumbered
``0..N-1``. Source is never modified.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np
import zarr

from modules.lerobot_dataset_io import (
    detect_dataset_format,
    episode_parquet_path,
    episode_video_path,
    is_lerobot_dataset,
    list_episode_ids,
    load_info,
)
from modules.merge_lerobot_datasets import (
    _link_or_copy,
    _load_episode_rows,
    _load_stats_rows,
    _load_tasks,
    _rewrite_parquet_ids,
    _video_keys_from_info,
)
from modules.replay_buffer import ReplayBuffer

ProgressCb = Optional[Callable[[dict], None]]


def _emit(progress_cb: ProgressCb, **payload) -> None:
    if progress_cb is not None:
        progress_cb(dict(payload))


def default_subset_out_dir(src: str | Path) -> Path:
    """Sibling dir next to source: ``{src.name}_subset``."""
    root = Path(src).expanduser().resolve()
    return (root.parent / f"{root.name}_subset").resolve()


def _normalize_episode_ids(episode_ids: Sequence[int]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for raw in episode_ids:
        eid = int(raw)
        if eid in seen:
            continue
        seen.add(eid)
        out.append(eid)
    if not out:
        raise ValueError("未选择任何 episode")
    return out


def _prepare_out_dir(dst: Path, *, overwrite: bool, src: Path) -> None:
    if dst == src or src in dst.parents:
        raise ValueError(f"输出目录不能与源相同或落在源内部: {dst}")
    if dst.exists() and any(dst.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"输出目录已存在且非空: {dst}（可勾选覆盖，或换路径）"
            )
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)


def _create_empty_zarr(path: Path) -> ReplayBuffer:
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    store = zarr.DirectoryStore(str(path))
    root = zarr.group(store=store, overwrite=True)
    return ReplayBuffer.create_empty_zarr(root=root)


def _copy_zarr_episodes(
    src: Path,
    dst: Path,
    episode_ids: list[int],
    *,
    progress_cb: ProgressCb = None,
) -> dict:
    src_zarr = src / "replay_buffer.zarr"
    if not src_zarr.exists():
        raise FileNotFoundError(f"缺少 replay_buffer.zarr: {src}")

    _emit(
        progress_cb,
        phase="start",
        frac=0.0,
        message=f"打开 zarr {src.name}…",
    )
    src_buf = ReplayBuffer.create_from_path(str(src_zarr), mode="r")
    n_ep = int(src_buf.n_episodes)
    for eid in episode_ids:
        if eid < 0 or eid >= n_ep:
            raise ValueError(
                f"无效 episode_id={eid}（有效范围 0..{n_ep - 1}）"
            )

    chunks = src_buf.get_chunks()
    compressors = src_buf.get_compressors()
    dst_buf = _create_empty_zarr(dst / "replay_buffer.zarr")

    videos_src = src / "videos"
    videos_dst = dst / "videos"
    inter_src = src / "intervention"
    inter_dst = dst / "intervention"
    has_inter = inter_src.is_dir()
    if has_inter:
        inter_dst.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []
    total_steps = 0
    n_plan = max(len(episode_ids), 1)
    missing_videos: list[int] = []
    copied_inter = 0

    for i, eid in enumerate(episode_ids):
        frac = 0.05 + 0.85 * float(i) / float(n_plan)
        _emit(
            progress_cb,
            phase="copy",
            frac=frac,
            message=f"复制 zarr {i + 1}/{len(episode_ids)} · ep{eid}…",
            key=f"ep{eid}",
            key_i=i + 1,
            n_keys=len(episode_ids),
        )
        ep = {
            k: np.asarray(v)
            for k, v in src_buf.get_episode(eid, copy=True).items()
        }
        new_id = int(dst_buf.n_episodes)
        dst_buf.add_episode(ep, chunks=chunks, compressors=compressors)
        n_steps = int(len(next(iter(ep.values()))))
        total_steps += n_steps

        vdir = videos_src / str(eid)
        if vdir.is_dir():
            shutil.copytree(vdir, videos_dst / str(new_id))
        else:
            missing_videos.append(int(eid))

        if has_inter:
            lab = inter_src / f"episode_{eid}.npy"
            if lab.is_file():
                shutil.copy2(lab, inter_dst / f"episode_{new_id}.npy")
                copied_inter += 1

        manifest.append(
            {
                "new_episode_id": new_id,
                "src_episode_id": int(eid),
                "n_steps": n_steps,
            }
        )

    result = {
        "format": "zarr",
        "src": str(src),
        "out_dir": str(dst),
        "n_episodes": len(manifest),
        "n_steps": total_steps,
        "missing_videos": missing_videos,
        "n_intervention_copied": copied_inter,
        "manifest": manifest,
    }
    with open(dst / "copy_manifest.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    _emit(
        progress_cb,
        phase="done",
        frac=1.0,
        message=(
            f"复制完成 · {len(manifest)} ep / {total_steps} steps → {dst}"
        ),
    )
    return result


def _copy_lerobot_episodes(
    src: Path,
    dst: Path,
    episode_ids: list[int],
    *,
    progress_cb: ProgressCb = None,
) -> dict:
    if not is_lerobot_dataset(src):
        raise ValueError(f"不是 LeRobot 数据集: {src}")

    info = load_info(src)
    available = set(list_episode_ids(src, info))
    missing = [eid for eid in episode_ids if eid not in available]
    if missing:
        raise ValueError(f"源中不存在这些 episode: {missing}")

    vkeys = _video_keys_from_info(info)
    chunks_size = int(info.get("chunks_size") or 1000)
    fps = float(info.get("fps") or 20.0)
    ep_rows = _load_episode_rows(src)
    st_rows = _load_stats_rows(src)
    src_tasks = {
        int(r.get("task_index", 0)): str(r.get("task") or "")
        for r in _load_tasks(src)
    }
    if not src_tasks:
        src_tasks = {0: "Flatten and fold the cloth."}

    task_to_idx: dict[str, int] = {}
    tasks_out: list[dict] = []

    def _task_index_for(text: str) -> int:
        t = str(text or "").strip() or "Flatten and fold the cloth."
        if t not in task_to_idx:
            task_to_idx[t] = len(task_to_idx)
            tasks_out.append({"task_index": task_to_idx[t], "task": t})
        return int(task_to_idx[t])

    for row in _load_tasks(src):
        _task_index_for(str(row.get("task") or ""))

    episodes_meta: list[dict] = []
    stats_meta: list[dict] = []
    manifest: list[dict] = []
    global_index = 0
    out_eid = 0
    n_plan = max(len(episode_ids), 1)
    n_vid = max(len(vkeys), 1)

    _emit(
        progress_cb,
        phase="start",
        frac=0.0,
        message=f"复制 LeRobot {len(episode_ids)} ep → {dst.name}",
        n_keys=len(episode_ids),
    )

    for i, eid in enumerate(episode_ids):
        base = float(i) / float(n_plan)
        step = 1.0 / float(n_plan)
        _emit(
            progress_cb,
            phase="copy",
            frac=base + 0.05 * step,
            message=(
                f"复制 {i + 1}/{len(episode_ids)} · ep{eid} → ep{out_eid} · "
                f"写 parquet…"
            ),
            key=f"ep{eid}",
            key_i=i + 1,
            n_keys=len(episode_ids),
        )

        src_pq = episode_parquet_path(src, eid, info)
        if not src_pq.is_file():
            raise FileNotFoundError(f"缺少 parquet: {src_pq}")

        ep_row = ep_rows.get(int(eid), {})
        task_list = ep_row.get("tasks") or []
        if isinstance(task_list, list) and task_list:
            task_text = str(task_list[0])
        else:
            task_text = src_tasks.get(0, "Flatten and fold the cloth.")
        tidx = _task_index_for(task_text)

        dst_info_stub = {
            "chunks_size": chunks_size,
            "data_path": info.get(
                "data_path",
                "data/chunk-{episode_chunk:03d}/"
                "episode_{episode_index:06d}.parquet",
            ),
            "video_path": info.get(
                "video_path",
                "videos/chunk-{episode_chunk:03d}/{video_key}/"
                "episode_{episode_index:06d}.mp4",
            ),
        }
        dst_pq = episode_parquet_path(dst, out_eid, dst_info_stub)
        T = _rewrite_parquet_ids(
            src_pq,
            dst_pq,
            episode_index=out_eid,
            index_start=global_index,
            task_index=tidx,
        )

        for vi, vk in enumerate(vkeys):
            src_v = episode_video_path(src, eid, vk, info)
            if not src_v.is_file():
                raise FileNotFoundError(f"缺少视频: {src_v}")
            dst_v = episode_video_path(dst, out_eid, vk, dst_info_stub)
            _emit(
                progress_cb,
                phase="copy",
                frac=base + (0.25 + 0.7 * (vi + 1) / n_vid) * step,
                message=(
                    f"复制 {i + 1}/{len(episode_ids)} · ep{eid} · "
                    f"视频 {vk.split('.')[-1]} ({vi + 1}/{n_vid})"
                ),
                key=f"ep{eid}/{vk}",
                key_i=i + 1,
                n_keys=len(episode_ids),
            )
            _link_or_copy(src_v, dst_v)

        episodes_meta.append(
            {
                "episode_index": int(out_eid),
                "tasks": [task_text],
                "length": int(T),
            }
        )
        st = st_rows.get(int(eid))
        if isinstance(st, dict):
            st_out = dict(st)
            st_out["episode_index"] = int(out_eid)
            stats = st_out.setdefault("stats", {})
            for key in ("observation.state", "action"):
                if key not in stats:
                    stats[key] = {
                        "min": [],
                        "max": [],
                        "mean": [],
                        "std": [],
                        "count": [int(T)],
                    }
                else:
                    stats[key]["count"] = [int(T)]
            stats_meta.append(st_out)
        else:
            stats_meta.append(
                {
                    "episode_index": int(out_eid),
                    "stats": {
                        "observation.state": {
                            "min": [],
                            "max": [],
                            "mean": [],
                            "std": [],
                            "count": [int(T)],
                        },
                        "action": {
                            "min": [],
                            "max": [],
                            "mean": [],
                            "std": [],
                            "count": [int(T)],
                        },
                    },
                }
            )

        manifest.append(
            {
                "new_episode_id": int(out_eid),
                "src_episode_id": int(eid),
                "n_steps": int(T),
            }
        )
        global_index += T
        out_eid += 1

    _emit(
        progress_cb,
        phase="meta",
        frac=0.98,
        message=f"写 meta · {out_eid} ep…",
    )

    meta_dir = dst / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    total_eps = len(episodes_meta)
    total_frames = int(global_index)
    total_chunks = (
        int((total_eps + chunks_size - 1) // max(chunks_size, 1))
        if total_eps
        else 1
    )

    info_out = {
        "codebase_version": info.get("codebase_version") or "v2.1",
        "robot_type": info.get("robot_type") or "agilex",
        "total_episodes": total_eps,
        "total_frames": total_frames,
        "total_tasks": len(tasks_out),
        "total_videos": total_eps * len(vkeys),
        "total_chunks": max(total_chunks, 1),
        "chunks_size": chunks_size,
        "fps": int(fps) if abs(float(fps) - round(float(fps))) < 1e-9 else float(fps),
        "splits": {"train": f"0:{total_eps}"},
        "data_path": info.get(
            "data_path",
            "data/chunk-{episode_chunk:03d}/"
            "episode_{episode_index:06d}.parquet",
        ),
        "video_path": info.get(
            "video_path",
            "videos/chunk-{episode_chunk:03d}/{video_key}/"
            "episode_{episode_index:06d}.mp4",
        ),
        "features": info.get("features") or {},
    }
    with open(meta_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info_out, f, indent=2)
    with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for row in episodes_meta:
            f.write(json.dumps(row) + "\n")
    with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
        for row in tasks_out:
            f.write(json.dumps(row) + "\n")
    with open(meta_dir / "episodes_stats.jsonl", "w", encoding="utf-8") as f:
        for row in stats_meta:
            f.write(json.dumps(row) + "\n")

    if not is_lerobot_dataset(dst):
        raise RuntimeError(f"复制后校验失败（不是合法 LeRobot）: {dst}")

    result = {
        "format": "lerobot",
        "src": str(src),
        "out_dir": str(dst),
        "n_episodes": total_eps,
        "n_frames": total_frames,
        "n_steps": total_frames,
        "video_keys": vkeys,
        "manifest": manifest,
    }
    with open(dst / "copy_manifest.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    _emit(
        progress_cb,
        phase="done",
        frac=1.0,
        message=(
            f"复制完成 · {total_eps} ep / {total_frames} frames → {dst}"
        ),
    )
    return result


def copy_episodes_to_dataset(
    src: str | Path,
    out_dir: str | Path,
    episode_ids: Sequence[int],
    *,
    overwrite: bool = False,
    progress_cb: ProgressCb = None,
) -> dict:
    """Copy selected episodes into a new dataset directory.

    Returns a summary dict including ``out_dir``, ``n_episodes``, and
    ``manifest`` (src_id → new_id mapping).
    """
    src_path = Path(src).expanduser().resolve()
    dst = Path(out_dir).expanduser().resolve()
    ids = _normalize_episode_ids(episode_ids)

    if not src_path.is_dir():
        raise FileNotFoundError(f"源目录不存在: {src_path}")

    fmt = detect_dataset_format(src_path)
    if fmt is None:
        raise ValueError(
            f"无法识别数据集格式（需要 replay_buffer.zarr 或 meta/info.json）: "
            f"{src_path}"
        )

    _prepare_out_dir(dst, overwrite=overwrite, src=src_path)
    _emit(
        progress_cb,
        phase="start",
        frac=0.0,
        message=(
            f"复制 {len(ids)} ep（{fmt}）→ {dst.name}…"
        ),
        n_keys=len(ids),
    )

    if fmt == "lerobot":
        return _copy_lerobot_episodes(
            src_path, dst, ids, progress_cb=progress_cb
        )
    return _copy_zarr_episodes(src_path, dst, ids, progress_cb=progress_cb)
