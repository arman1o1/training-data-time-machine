import argparse
import json
import math
import re
import statistics
import time
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import torch

from corpus import CASES, DOCUMENTS, FAMILY_TITLES, PRETRAIN_EXAMPLES
from model import Tokenizer, example_gradients, fit_adapter, make_base, predict


ROOT = Path(__file__).resolve().parent
METHODS = {
    "lexical": "Lexical overlap",
    "tracin": "Checkpoint gradients",
    "warm_retrain": "Short warm-start retrain",
}


def training_rows(excluded=()):
    excluded = set(excluded)
    return [
        example
        for doc in DOCUMENTS
        for example in (doc.replacements if doc.id in excluded else doc.examples)
    ]


def probes_for(case):
    return {"primary": case.primary} | {
        f"related-{index}": probe for index, probe in enumerate(case.related, 1)
    }


def corpus_manifest():
    return {
        "families": [{"id": key, "title": label} for key, label in FAMILY_TITLES.items()],
        "documents": [asdict(doc) for doc in DOCUMENTS],
        "cases": [
            {
                "id": case.id,
                "title": case.title,
                "support_family": case.support_family,
                "probes": [{"id": key, **asdict(probe)} for key, probe in probes_for(case).items()],
            }
            for case in CASES
        ],
    }


def corpus_digest(manifest):
    return sha256(json.dumps({**manifest, "pretrain_examples": PRETRAIN_EXAMPLES}, sort_keys=True).encode()).hexdigest()


def all_predictions(model, tokenizer):
    return {
        case.id: {
            key: predict(model, tokenizer, probe.prompt, probe.original, probe.alternative)
            for key, probe in probes_for(case).items()
        }
        for case in CASES
    }


def family_members():
    families = {family: [] for family in FAMILY_TITLES}
    for doc in DOCUMENTS:
        families[doc.family].append(doc.id)
    return families


def validate_corpus(tokenizer):
    doc_ids = set()
    for doc in DOCUMENTS:
        if doc.id in doc_ids or doc.family not in FAMILY_TITLES:
            raise ValueError(f"Invalid document ID or family for {doc.id}")
        doc_ids.add(doc.id)
        if not doc.examples or len(doc.examples) != len(doc.replacements):
            raise ValueError(f"Unmatched replacement rows for {doc.id}")
        for original, replacement in zip(doc.examples, doc.replacements, strict=True):
            if len(tokenizer.encode(original)) != len(tokenizer.encode(replacement)):
                raise ValueError(f"Replacement changes token count for {doc.id}")
    if not all(family_members().values()):
        raise ValueError("Every source family must have a document")
    if len({case.id for case in CASES}) != len(CASES):
        raise ValueError("Case IDs must be unique")
    for case in CASES:
        if case.support_family not in FAMILY_TITLES:
            raise ValueError(f"Unknown support family for {case.id}")
        for probe in probes_for(case).values():
            if probe.original == probe.alternative:
                raise ValueError(f"Identical answer candidates for {case.id}")
            words = (probe.original, probe.alternative)
            if any(len(word.split()) != 1 or tokenizer.token_id(word) == tokenizer.unk_id for word in words):
                raise ValueError(f"Expected single-token answers for {case.id}")


def lexical_scores():
    def terms(text):
        return Counter(re.findall(r"[a-z]+", text.lower()))

    documents = {doc.id: terms(" ".join(doc.examples)) for doc in DOCUMENTS}
    document_frequency = Counter(word for counts in documents.values() for word in counts)

    def vector(counts):
        return {
            word: (1 + math.log(count)) * (1 + math.log((1 + len(documents)) / (1 + document_frequency[word])))
            for word, count in counts.items()
        }

    def similarity(first, second):
        denominator = math.hypot(*first.values()) * math.hypot(*second.values())
        return sum(value * second.get(word, 0) for word, value in first.items()) / denominator

    vectors = {doc_id: vector(counts) for doc_id, counts in documents.items()}
    return {
        case.id: {
            family: sum(similarity(query, vectors[doc_id]) for doc_id in doc_ids)
            for family, doc_ids in family_members().items()
        }
        for case in CASES
        for query in [vector(terms(case.primary.prompt))]
    }


def checkpoint_scores(checkpoints, tokenizer):
    packed_rows = []
    family_by_row = []
    for doc in DOCUMENTS:
        packed_rows.extend(doc.examples)
        family_by_row.extend([doc.family] * len(doc.examples))
    neutral_rows = [row for doc in DOCUMENTS for row in doc.replacements]
    query_rows = [
        f"{case.primary.prompt} {word}"
        for case in CASES
        for word in (case.primary.original, case.primary.alternative)
    ]
    n_rows = len(packed_rows)
    masks = {family: [name == family for name in family_by_row] for family in FAMILY_TITLES}
    scores = {case.id: dict.fromkeys(FAMILY_TITLES, 0.0) for case in CASES}
    for model in checkpoints.values():
        data_gradients = example_gradients(model, tokenizer, packed_rows + neutral_rows)
        replacement_delta = data_gradients[:n_rows] - data_gradients[n_rows:]
        query_gradients = example_gradients(model, tokenizer, query_rows)
        # A CE gradient is -grad(log p). Its alternative-minus-original difference is grad(margin).
        margin_gradients = query_gradients[1::2] - query_gradients[0::2]
        for family, mask in masks.items():
            family_gradient = replacement_delta[mask].sum(dim=0) / n_rows
            # SGD includes a row by moving against its loss gradient. Estimate the lost margin gain.
            contribution = -(margin_gradients @ family_gradient) / len(checkpoints)
            for case, value in zip(CASES, contribution.tolist(), strict=True):
                scores[case.id][family] += value
    return scores


def warm_scores(baseline, base, tokenizer, branches, seed, steps):
    margins = {}
    for branch in ("baseline", *(f"family:{family}" for family in FAMILY_TITLES)):
        updated, _ = fit_adapter(base, tokenizer, branches[branch], seed=seed, steps=steps, initial=baseline)
        margins[branch] = {
            case_id: readings["primary"]["margin"]
            for case_id, readings in all_predictions(updated, tokenizer).items()
        }
    return {
        case.id: {
            family: margins["baseline"][case.id] - margins[f"family:{family}"][case.id]
            for family in FAMILY_TITLES
        }
        for case in CASES
    }


def summarize(runs, attribution, seeds):
    indexed = {(run["seed"], run["intervention"]): run["predictions"] for run in runs}
    cells = []
    for seed in seeds:
        base = indexed[seed, "baseline"]
        for case in CASES:
            group = indexed[seed, f"family:{case.support_family}"][case.id]
            singles = [indexed[seed, f"doc:{doc_id}"][case.id] for doc_id in family_members()[case.support_family]]
            original = base[case.id]["primary"]
            after = group["primary"]
            start_correct = original["answer"] == case.primary.original
            cells.append({
                "case_id": case.id,
                "seed": seed,
                "baseline_correct": start_correct,
                "family_flip": start_correct and after["answer"] == case.primary.alternative,
                "single_flips": sum(start_correct and row["primary"]["answer"] == case.primary.alternative for row in singles),
                "single_total": len(singles),
                "family_drop": original["margin"] - after["margin"],
                "sum_single_drops": sum(original["margin"] - row["primary"]["margin"] for row in singles),
            })

    eligible = [
        [row for row in attribution if row["seed"] == cell["seed"] and row["case_id"] == cell["case_id"]]
        for cell in cells if cell["baseline_correct"]
    ]
    flip_sets = [rows for rows in eligible if any(row["flip"] for row in rows)]

    def evaluate_method(method):
        top1 = sum(min(rows, key=lambda row: (-row["scores"][method], row["family"]))["flip"] for rows in flip_sets)
        agreement = []
        for rows in eligible:
            for first, second in combinations(rows, 2):
                observed = first["actual_drop"] - second["actual_drop"]
                estimated = first["scores"][method] - second["scores"][method]
                if abs(observed) > 1e-6:
                    agreement.append(0.5 if abs(estimated) < 1e-9 else int(observed * estimated > 0))
        return {"top1_correct": top1, "evaluated": len(flip_sets), "pairwise_agreement": statistics.mean(agreement) if agreement else None}

    return {
        "baseline_correct": sum(cell["baseline_correct"] for cell in cells),
        "baseline_total": len(cells),
        "family_flips": sum(cell["family_flip"] for cell in cells),
        "family_total": sum(cell["baseline_correct"] for cell in cells),
        "single_flips": sum(cell["single_flips"] for cell in cells),
        "single_total": sum(cell["single_total"] for cell in cells if cell["baseline_correct"]),
        "methods": {method: evaluate_method(method) for method in METHODS},
        "cells": cells,
    }


def benchmark(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    families = family_members()
    branches = {"baseline": training_rows()}
    branches.update({f"family:{family}": training_rows(ids) for family, ids in families.items()})
    branches.update({f"doc:{doc.id}": training_rows([doc.id]) for doc in DOCUMENTS})
    vocabulary_rows = list(PRETRAIN_EXAMPLES) + training_rows() + training_rows(doc.id for doc in DOCUMENTS)
    vocabulary_rows.extend(
        f"{probe.prompt} {probe.original} {probe.alternative}"
        for case in CASES for probe in probes_for(case).values()
    )
    tokenizer = Tokenizer(vocabulary_rows)
    validate_corpus(tokenizer)
    base = make_base(tokenizer, PRETRAIN_EXAMPLES, seed=args.base_seed, steps=args.base_steps)
    lexical = lexical_scores()
    runs = []
    attribution = []
    checkpoints = tuple(sorted({args.train_steps // 3, 2 * args.train_steps // 3, args.train_steps} - {0}))
    for seed in args.seeds:
        print(f"Seed {seed}: fitting {len(branches)} matched adapters", flush=True)
        baseline, snapshots = fit_adapter(
            base, tokenizer, branches["baseline"], seed=seed, steps=args.train_steps, checkpoints=checkpoints,
        )
        original = all_predictions(baseline, tokenizer)
        runs.append({"seed": seed, "intervention": "baseline", "predictions": original})
        for branch, rows in list(branches.items())[1:]:
            model, _ = fit_adapter(base, tokenizer, rows, seed=seed, steps=args.train_steps)
            result = all_predictions(model, tokenizer)
            runs.append({"seed": seed, "intervention": branch, "predictions": result})
        print(f"Seed {seed}: scoring source families", flush=True)
        tracin = checkpoint_scores(snapshots, tokenizer)
        warm = warm_scores(baseline, base, tokenizer, branches, seed, args.warm_steps)
        predicted = {run["intervention"]: run["predictions"] for run in runs if run["seed"] == seed}
        for case in CASES:
            before = original[case.id]["primary"]
            for family in families:
                after = predicted[f"family:{family}"][case.id]["primary"]
                attribution.append({
                    "seed": seed,
                    "case_id": case.id,
                    "family": family,
                    "scores": {
                        "lexical": lexical[case.id][family],
                        "tracin": tracin[case.id][family],
                        "warm_retrain": warm[case.id][family],
                    },
                    "actual_drop": before["margin"] - after["margin"],
                    "flip": before["answer"] == case.primary.original and after["answer"] == case.primary.alternative,
                })

    manifest = corpus_manifest()
    return {
        "schema_version": 1,
        "benchmark": {
            "seeds": args.seeds,
            "base_seed": args.base_seed,
            "base_steps": args.base_steps,
            "train_steps": args.train_steps,
            "warm_steps": args.warm_steps,
            "torch": torch.__version__,
            "threads": args.threads,
            "base_parameters": sum(param.numel() for param in base.parameters()),
            "adapter_parameters": sum(param.numel() for param in baseline.parameters() if param.requires_grad),
            "tracin_checkpoints": list(checkpoints),
            "training_examples": len(branches["baseline"]),
            "corpus_sha256": corpus_digest(manifest),
        },
        **manifest,
        "runs": runs,
        "attribution": attribution,
        "summary": summarize(runs, attribution, args.seeds),
    }


def report(data):
    summary = data["summary"]
    settings = data["benchmark"]
    successful = [cell for cell in summary["cells"] if cell["baseline_correct"]]
    lines = [
        "# Training data time machine benchmark",
        "",
        f"CPU run with PyTorch {settings['torch']}, base seed {settings['base_seed']}, and adapter seeds {', '.join(map(str, settings['seeds']))}.",
        f"Each matched branch used {settings['train_steps']} adapter steps. The short retrain used {settings['warm_steps']} further steps per group and the same number for its unchanged control.",
        "",
        "| Outcome | Count |",
        "|---|---:|",
        f"| Baseline chose the designated original answer | {summary['baseline_correct']}/{summary['baseline_total']} |",
        f"| Removing the designated support family flipped the answer | {summary['family_flips']}/{summary['family_total']} |",
        f"| Removing one article from that family flipped the answer | {summary['single_flips']}/{summary['single_total']} |",
        "",
        "Removal rates condition on the baseline getting the case right. An answer flip means the alternative outranked the original within the two candidates.",
        "",
        "| Attribution method | Top-ranked family flipped the answer | Pairwise ranking agreement |",
        "|---|---:|---:|",
    ]
    for key, label in METHODS.items():
        metrics = summary["methods"][key]
        agreement = metrics["pairwise_agreement"]
        display = "—" if agreement is None else f"{agreement:.1%}"
        lines.append(f"| {label} | {metrics['top1_correct']}/{metrics['evaluated']} | {display} |")
    lines.extend([
        "",
        "Top-rank accuracy uses baseline-correct cases with at least one flipping candidate family. Pairwise agreement compares predicted and observed drop in answer log-odds across families for all baseline-correct cases. Predicted ties count as half agreement. Observed ties are excluded.",
        "",
        "## Group effect and individual effects",
        "",
        "The table compares the observed group effect with the sum of that group's individual removal effects in natural-log odds. A positive difference means the whole-family removal did more than the sum of the one-at-a-time removals in that case.",
        "",
        "| Case | Seed | Group drop | Sum of individual drops | Difference |",
        "|---|---:|---:|---:|---:|",
    ])
    for cell in successful:
        group, singles = cell["family_drop"], cell["sum_single_drops"]
        lines.append(f"| {cell['case_id']} | {cell['seed']} | {group:+.3f} | {singles:+.3f} | {group - singles:+.3f} |")
    successful_keys = {(cell["seed"], cell["case_id"]) for cell in successful}
    inventory = [
        row for row in data["attribution"]
        if row["family"] == "inventory" and (row["seed"], row["case_id"]) in successful_keys
    ]
    lines.extend([
        "",
        "One-article and whole-family exclusions have different doses. Even additive margin changes can produce a group-level flip if they cross zero together.",
        "",
        "## Independent inventory and related probes",
        "",
    ])
    if inventory:
        inventory_flips = sum(row["flip"] for row in inventory)
        inventory_shift = statistics.median(abs(row["actual_drop"]) for row in inventory)
        lines.extend([
            f"Removing the supply inventories flipped {inventory_flips}/{len(inventory)} baseline-correct primary answers. The median absolute margin shift was {inventory_shift:.3f} log-odds.",
            "",
        ])
    by_run = {(run["seed"], run["intervention"]): run["predictions"] for run in data["runs"]}
    related = {}
    for case in data["cases"]:
        for probe in case["probes"][1:]:
            observations = related.setdefault(probe["label"], [])
            for seed in settings["seeds"]:
                before = by_run[seed, "baseline"][case["id"]][probe["id"]]
                after = by_run[seed, f"family:{case['support_family']}"][case["id"]][probe["id"]]
                observations.append((before["answer"] == probe["original"], after["answer"] == probe["alternative"]))
    lines.extend(["| Probe | Baseline chose original | Support-family flip |", "|---|---:|---:|"])
    for label, rows in related.items():
        baseline_correct = sum(was_original for was_original, _ in rows)
        flips = sum(was_original and is_alternative for was_original, is_alternative in rows)
        lines.append(f"| {label} | {baseline_correct}/{len(rows)} | {flips}/{baseline_correct} |")
    lines.extend([
        "",
        "The benchmark uses six synthetic questions with controlled conflicts, a tiny frozen language-model backbone, and forced-choice candidate probabilities. It measures dependence under the specific neutral replacement protocol. Adapter seeds vary initialization over the same full-batch corpus.",
        "",
        "[Machine-readable run](run.json)",
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Retrain matched LoRA counterfactuals and benchmark attribution.")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 47])
    parser.add_argument("--base-seed", type=int, default=719)
    parser.add_argument("--base-steps", type=int, default=160)
    parser.add_argument("--train-steps", type=int, default=120)
    parser.add_argument("--warm-steps", type=int, default=12)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
    if min(args.base_steps, args.train_steps, args.warm_steps, args.threads) < 1:
        parser.error("steps and threads must be positive")
    start = time.perf_counter()
    data = benchmark(args)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False)
    (args.out / "run.json").write_text(payload + "\n", encoding="utf-8")
    compact = json.dumps(data, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    (args.out / "data.js").write_text(f"window.TIME_MACHINE_DATA = {compact};\n", encoding="utf-8")
    (args.out / "report.md").write_text(report(data), encoding="utf-8")
    print(f"Wrote {args.out.resolve()} in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
