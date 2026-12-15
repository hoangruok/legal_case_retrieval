import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path

from scripts.bm25 import write_json, write_ranking
from scripts.convert_ranking import convert, read_scores
from scripts.evaluate import DEFAULT_LABELS, evaluate, read_csv, read_json, validate_split
from scripts.lecard import DEFAULT_SPLIT, json_hash


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "splits/lecard_candidate_pools.json"
RRF_K = 60
TIE_BREAK = "candidate_id_numeric_ascending"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def parse_runs(values) -> dict[str, Path]:
    runs = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path:
            raise ValueError(f"Expected NAME=DIR: {value}")
        if name in runs:
            raise ValueError(f"Duplicate run name: {name}")
        runs[name] = Path(path)
    if len(runs) < 2:
        raise ValueError("RRF requires at least two runs")
    return runs


def load_run(run_dir: Path, query_ids, pool, split_hash: str, subset: str, mode: str):
    ranking_path = run_dir / "ranking.csv"
    metadata = read_json(run_dir / "metadata.json")
    if metadata.get("split_sha256") != split_hash:
        raise ValueError(f"{run_dir}: split hash mismatch")
    if metadata.get("subset") != subset:
        raise ValueError(f"{run_dir}: expected subset {subset}")
    if metadata.get("evaluation_mode", "easy") != mode:
        raise ValueError(f"{run_dir}: expected mode {mode}")
    if metadata.get("query_ids") != list(query_ids):
        raise ValueError(f"{run_dir}: query IDs differ from the split")
    scores = read_scores(ranking_path)
    if set(scores) != set(query_ids):
        raise ValueError(f"{run_dir}: ranking queries differ from the split")
    for qid in query_ids:
        if set(scores[qid]) != set(pool[qid]):
            raise ValueError(f"{run_dir}: candidates differ from the pool: {qid}")
    saved = {
        (row["query_id"], row["candidate_id"]): int(row["rank"])
        for row in read_csv(ranking_path, ("query_id", "candidate_id", "rank", "score"))
    }
    ranks = {qid: {} for qid in query_ids}
    for row in convert(scores, query_ids, pool):
        if saved.get((row["query_id"], row["candidate_id"])) != row["rank"]:
            raise ValueError(
                f"{run_dir}: rank disagrees with score/numeric tie rule: {row['query_id']}"
            )
        ranks[row["query_id"]][row["candidate_id"]] = row["rank"]
    return {
        "path": run_dir.as_posix(),
        "ranking_sha256": file_sha256(ranking_path),
        "method": metadata.get("method"),
        "checkpoint": metadata.get("checkpoint"),
        "ranks": ranks,
    }


def load_runs(runs: dict[str, Path], query_ids, pool, split_hash, subset, mode):
    return {
        name: load_run(path, query_ids, pool, split_hash, subset, mode)
        for name, path in runs.items()
    }


def simplex_grid(names, step: float):
    units = round(1 / step)
    if units < 2 or not math.isclose(units * step, 1.0):
        raise ValueError("Grid step must divide 1 into at least two parts")
    grid = []
    for parts in itertools.product(range(units + 1), repeat=len(names)):
        if sum(parts) == units and max(parts) < units:
            grid.append({name: part / units for name, part in zip(names, parts)})
    return grid


def alpha_grid(names, alphas):
    if len(names) != 2:
        raise ValueError("--alphas requires exactly two runs")
    if not alphas or any(not 0 < alpha < 1 for alpha in alphas):
        raise ValueError("Alphas must be in (0, 1)")
    first, second = names
    return [{first: alpha, second: 1.0 - alpha} for alpha in sorted(set(alphas))]


def fuse_scores(loaded, weights, query_ids, pool, k: int = RRF_K):
    if set(weights) != set(loaded):
        raise ValueError("Weights and runs differ")
    if any(weight < 0 for weight in weights.values()) or not any(weights.values()):
        raise ValueError("Weights must be non-negative with at least one positive")
    active = [name for name in loaded if weights[name] > 0]
    fused = {}
    for qid in query_ids:
        parts = {name: {cid: 1 / (k + rank) for cid, rank in loaded[name]["ranks"][qid].items()}
                 for name in active}
        fused[qid] = {
            cid: math.fsum(weights[name] * parts[name][cid] for name in active)
            for cid in pool[qid]
        }
    return fused


def run_summary(loaded):
    return {
        name: {key: run[key] for key in ("path", "ranking_sha256", "method", "checkpoint")}
        for name, run in loaded.items()
    }


def load_context(args, subset: str):
    split = read_json(args.split)
    query_ids = validate_split(split, subset)
    manifest = read_json(args.manifest)
    split_hash = json_hash(split)
    if manifest["split_sha256"] != split_hash:
        raise ValueError("Manifest uses a different split")
    pool = manifest["pools"][args.mode]
    return query_ids, pool, split_hash


def write_metrics(path: Path, per_query) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_query[0]))
        writer.writeheader()
        writer.writerows(per_query)


def tune(args) -> None:
    query_ids, pool, split_hash = load_context(args, "dev")
    runs = parse_runs(args.run)
    loaded = load_runs(runs, query_ids, pool, split_hash, "dev", args.mode)
    names = list(loaded)
    if args.grid_step is not None:
        grid = simplex_grid(names, args.grid_step)
        grid_spec = {"type": "simplex_without_single_run", "step": args.grid_step}
    else:
        grid = alpha_grid(names, args.alphas)
        grid_spec = {"type": "alpha", "alpha_run": names[0], "alphas": sorted(set(args.alphas))}
    labels = read_json(args.labels)
    trials = []
    for weights in grid:
        fused = fuse_scores(loaded, weights, query_ids, pool)
        rows = convert(fused, query_ids, pool)
        _, summary = evaluate(rows, labels, query_ids, mode=args.mode, candidate_pool=pool)
        trials.append({**{f"w_{name}": weights[name] for name in names},
                       **summary["mean_metrics"]})
    best = min(trials, key=lambda row: (
        -row["ndcg@10"], -row["map"], tuple(row[f"w_{name}"] for name in names)
    ))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_metrics(args.output_dir / "grid.csv", trials)
    selection = {
        "rrf_k": RRF_K,
        "selection_subset": "dev",
        "selection_mode": args.mode,
        "selection_metric": "ndcg@10",
        "selection_tie_break": ["map_descending", "weights_ascending_in_run_order"],
        "grid": grid_spec,
        "grid_size": len(grid),
        "weights": {name: best[f"w_{name}"] for name in names},
        "runs": run_summary(loaded),
        "split_sha256": split_hash,
        "manifest_sha256": file_sha256(args.manifest),
        "labels_sha256": file_sha256(args.labels),
        "dev_mean_metrics": {key: value for key, value in best.items()
                             if not key.startswith("w_")},
    }
    write_json(args.output_dir / "selection.json", selection)
    print(json.dumps({key: selection[key] for key in
                      ("grid", "weights", "dev_mean_metrics")}, indent=2))


def fusion_weights(args, loaded, split_hash: str):
    if args.equal:
        return {name: 1.0 for name in loaded}, "equal", None
    selection = read_json(args.selection)
    if selection["selection_subset"] != "dev":
        raise ValueError("Selection must come from the dev split")
    if selection["split_sha256"] != split_hash:
        raise ValueError("Selection uses a different split")
    if selection["selection_mode"] != args.mode:
        raise ValueError("Selection uses a different mode")
    if list(selection["runs"]) != list(loaded):
        raise ValueError("Runs differ from the selection (names and order)")
    if selection["manifest_sha256"] != file_sha256(args.manifest):
        raise ValueError("Selection uses a different manifest")
    if args.subset == "dev":
        for name, run in loaded.items():
            if selection["runs"][name]["ranking_sha256"] != run["ranking_sha256"]:
                raise ValueError(f"Dev ranking changed after selection: {name}")
    return selection["weights"], "selection", file_sha256(args.selection)


def fuse(args) -> None:
    query_ids, pool, split_hash = load_context(args, args.subset)
    loaded = load_runs(parse_runs(args.run), query_ids, pool, split_hash, args.subset, args.mode)
    weights, source, selection_hash = fusion_weights(args, loaded, split_hash)
    started = time.perf_counter()
    fused = fuse_scores(loaded, weights, query_ids, pool)
    rows = convert(fused, query_ids, pool)
    elapsed = time.perf_counter() - started
    metadata = {
        "method": "RRF",
        "rrf_k": RRF_K,
        "weights": weights,
        "weight_source": source,
        "selection_sha256": selection_hash,
        "runs": run_summary(loaded),
        "subset": args.subset,
        "evaluation_mode": args.mode,
        "query_ids": query_ids,
        "query_count": len(query_ids),
        "split_sha256": split_hash,
        "manifest_sha256": file_sha256(args.manifest),
        "score_type": "weighted_rrf",
        "trainable_parameters": 0,
        "fusion_seconds": elapsed,
        "tie_break": TIE_BREAK,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_ranking(args.output_dir / "ranking.csv", rows)
    if args.subset == "dev":
        per_query, summary = evaluate(
            rows, read_json(args.labels), query_ids, mode=args.mode, candidate_pool=pool
        )
        write_metrics(args.output_dir / "metrics.csv", per_query)
        metadata["mean_metrics"] = summary["mean_metrics"]
    write_json(args.output_dir / "metadata.json", metadata)
    print(json.dumps({
        "subset": args.subset, "weights": weights,
        "ranking_rows": len(rows), "mean_metrics": metadata.get("mean_metrics"),
    }, indent=2))


def permutation_test(diffs, resamples: int, seed: int):
    n = len(diffs)
    observed = sum(diffs) / n
    rng = random.Random(seed)
    extreme = 0
    boot = []
    for _ in range(resamples):
        flipped = 0.0
        sampled = 0.0
        for index in range(n):
            flipped += diffs[index] if rng.random() < 0.5 else -diffs[index]
            sampled += diffs[rng.randrange(n)]
        if abs(flipped / n) >= abs(observed) - 1e-12:
            extreme += 1
        boot.append(sampled / n)
    boot.sort()
    p_value = 1.0 if abs(observed) <= 1e-12 else (extreme + 1) / (resamples + 1)
    return {
        "mean_diff": observed,
        "p_value": p_value,
        "ci95_low": boot[int(0.025 * resamples)],
        "ci95_high": boot[min(resamples - 1, int(0.975 * resamples))],
    }


def compare(args) -> None:
    if args.resamples < 100:
        raise ValueError("Use at least 100 resamples")
    tables = []
    for path in (args.a, args.b):
        rows = read_csv(path / "per_query.csv", ("query_id", *args.metrics))
        table = {row["query_id"]: row for row in rows}
        if len(table) != len(rows):
            raise ValueError(f"Duplicate query in {path}")
        tables.append(table)
    if set(tables[0]) != set(tables[1]):
        raise ValueError("Per-query files cover different queries")
    query_ids = list(tables[0])
    results = {}
    for metric in args.metrics:
        diffs = [float(tables[0][qid][metric]) - float(tables[1][qid][metric])
                 for qid in query_ids]
        results[metric] = {
            **permutation_test(diffs, args.resamples, args.seed),
            "wins": sum(diff > 1e-12 for diff in diffs),
            "ties": sum(abs(diff) <= 1e-12 for diff in diffs),
            "losses": sum(diff < -1e-12 for diff in diffs),
        }
    report = {
        "a": args.a.as_posix(),
        "b": args.b.as_posix(),
        "a_per_query_sha256": file_sha256(args.a / "per_query.csv"),
        "b_per_query_sha256": file_sha256(args.b / "per_query.csv"),
        "query_count": len(query_ids),
        "test": "paired_sign_flip_two_sided_plus_one",
        "interval": "bootstrap_percentile_95",
        "resamples": args.resamples,
        "seed": args.seed,
        "multiple_comparison_correction": None,
        "results": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(json.dumps(results, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Weighted RRF on shared rankings.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("tune", "fuse"):
        command = commands.add_parser(name)
        command.add_argument("--run", action="append", required=True, metavar="NAME=DIR")
        command.add_argument("--mode", choices=("easy", "hard"), default="easy")
        command.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
        command.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        command.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
        command.add_argument("--output-dir", type=Path, required=True)
    grid = commands.choices["tune"].add_mutually_exclusive_group(required=True)
    grid.add_argument("--grid-step", type=float)
    grid.add_argument("--alphas", type=float, nargs="+")
    fuse_parser = commands.choices["fuse"]
    fuse_parser.add_argument("--subset", choices=("dev", "test"), required=True)
    source = fuse_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--selection", type=Path)
    source.add_argument("--equal", action="store_true")
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("--a", type=Path, required=True)
    compare_parser.add_argument("--b", type=Path, required=True)
    compare_parser.add_argument("--metrics", nargs="+", default=["ndcg@10", "ap"])
    compare_parser.add_argument("--resamples", type=int, default=10000)
    compare_parser.add_argument("--seed", type=int, default=42)
    compare_parser.add_argument("--output", type=Path, required=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        {"tune": tune, "fuse": fuse, "compare": compare}[args.command](args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"RRF failed: {error}\n")


if __name__ == "__main__":
    main()
