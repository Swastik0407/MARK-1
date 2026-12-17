"""Compare structural-feature subsets under the same training setup."""

import argparse
import copy
import csv
import os

import torch
from sklearn.metrics import (
    auc,
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from src.data.graph_collator import create_adjacency_matrix
from src.data.graph_preprocessing import preprocess_graph
from src.data.pt_loader import load_dataset
from src.data.structural_features import STRUCTURAL_FEATURE_NAMES, extract_structural_features
from src.detection.anomaly_score import calculate_anomaly_scores
from src.losses.reconstruction_loss import DualReconstructionLoss
from src.models.dual_transformer import DualTransformer
from src.utils.config import load_config
from src.utils.seed import set_seed


def parse_combinations(value):
    """Parse semicolon-separated subsets; feature names within a subset use commas."""
    if value.strip().lower() == "all":
        combos = [(name,) for name in STRUCTURAL_FEATURE_NAMES]
        for size in range(2, len(STRUCTURAL_FEATURE_NAMES) + 1):
            from itertools import combinations
            combos.extend(combinations(STRUCTURAL_FEATURE_NAMES, size))
        return combos
    combos = []
    for group in value.split(";"):
        names = tuple(part.strip().lower() for part in group.split(",") if part.strip())
        if not names:
            continue
        unknown = sorted(set(names) - set(STRUCTURAL_FEATURE_NAMES))
        if unknown:
            raise ValueError(f"Unknown features {unknown}; choose from {list(STRUCTURAL_FEATURE_NAMES)}")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate features in combination: {group}")
        combos.append(names)
    if not combos:
        raise ValueError("Provide at least one feature combination.")
    return combos


def train_evaluate(features, x, adjacency, y, config, seed, device):
    set_seed(seed)
    model_cfg = copy.deepcopy(config["model"])
    model_cfg["input_dim"] = x.size(1)
    model_cfg["structural_dim"] = features.size(1)
    model_cfg["use_ltk_aa"] = True
    model = DualTransformer(**model_cfg).to(device)

    loss_cfg = config["loss"]
    criterion = DualReconstructionLoss(
        lambda_attribute=loss_cfg.get("lambda_attribute", 1.0),
        lambda_structure=loss_cfg.get("lambda_structure", 1.0),
        alpha=loss_cfg.get("alpha", 0.5),
    )
    training_cfg = config["training"]
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
    )

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, training_cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        # Node masking is intentionally off for every ablation run.
        outputs = model(x, features, adjacency)
        losses = criterion(x, outputs["x_hat"], adjacency, outputs["a_logits"])
        loss = losses["total_loss"]
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training_cfg["gradient_clip"])
        optimizer.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        outputs = model(x, features, adjacency)
        errors = calculate_anomaly_scores(
            x, outputs["x_hat"], adjacency, outputs["a_logits"],
            alpha=loss_cfg.get("alpha", 0.5),
        )
    scores = errors["combined_score"].cpu().numpy()
    labels = y.cpu().numpy().astype(int)
    precision, recall, _ = precision_recall_curve(labels, scores)
    return {
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "auprc": float(auc(recall, precision)),
        "selected_input_features": str(model.ltk_aa.get_k()),
        "selected_input_feature_indices": str(
            sorted(model.ltk_aa.get_importance_scores().topk(model.ltk_aa.get_k()).indices.cpu().tolist())
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["books", "disney", "reddit"], default="books")
    parser.add_argument("--config", default="configs/books.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--combinations",
        default="all",
        help="Semicolon-separated groups (e.g. degree;betweenness;degree,closeness), or 'all'",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    base_seed = args.seed if args.seed is not None else config["seed"]
    combinations_to_run = parse_combinations(args.combinations)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; dataset: {args.dataset}; masking: off; LTK-AA: on")

    data = load_dataset(args.dataset)
    x, edge_index, y = preprocess_graph(data)
    all_features = extract_structural_features(edge_index, x.size(0))
    adjacency = create_adjacency_matrix(edge_index, x.size(0))
    x, y = x.to(device), y.to(device)
    adjacency = adjacency.to(device)

    rows = []
    for names in combinations_to_run:
        columns = [STRUCTURAL_FEATURE_NAMES.index(name) for name in names]
        subset = all_features[:, columns].to(device)
        combo_label = "+".join(names)
        print(f"\n[{combo_label}] ({subset.size(1)} structural features)")
        for repeat in range(args.repeats):
            seed = base_seed + repeat
            metrics = train_evaluate(subset, x, adjacency, y, config, seed, device)
            row = {
                "dataset": args.dataset,
                "structural_features": combo_label,
                "feature_count": len(names),
                "seed": seed,
                **metrics,
            }
            rows.append(row)
            print(
                f"seed={seed} ROC-AUC={row['roc_auc']:.5f} "
                f"AP={row['average_precision']:.5f} AUPRC={row['auprc']:.5f}"
            )

    # Show mean metrics per feature subset, with the individual seeds retained
    # in the CSV so variability is visible instead of hiding it in one run.
    summary = {}
    for names in combinations_to_run:
        label = "+".join(names)
        subset_rows = [row for row in rows if row["structural_features"] == label]
        summary[label] = {
            metric: sum(row[metric] for row in subset_rows) / len(subset_rows)
            for metric in ("roc_auc", "average_precision", "auprc", "best_loss")
        }
    rows.sort(key=lambda row: summary[row["structural_features"]]["roc_auc"], reverse=True)
    output_path = args.output or f"outputs/structural_ablation/{args.dataset}_structural_ablation.csv"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("\nMean results by feature subset (sorted by ROC-AUC):")
    for label, metrics in sorted(summary.items(), key=lambda item: item[1]["roc_auc"], reverse=True):
        print(
            f"{label:55s} ROC-AUC={metrics['roc_auc']:.5f} "
            f"AP={metrics['average_precision']:.5f} AUPRC={metrics['auprc']:.5f}"
        )
    print(f"\nPer-seed results saved to: {output_path}")


if __name__ == "__main__":
    main()
