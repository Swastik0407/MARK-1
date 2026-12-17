import argparse
import copy
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from src.data.graph_collator import create_adjacency_matrix
from src.data.graph_preprocessing import preprocess_graph
from src.data.pt_loader import load_dataset
from src.data.structural_features import extract_structural_features
from src.detection.anomaly_score import calculate_anomaly_scores
from src.losses.reconstruction_loss import DualReconstructionLoss
from src.models.dual_transformer import DualTransformer
from src.utils.config import load_config
from src.utils.seed import set_seed


def train_and_evaluate_config(
    name: str,
    use_ltk_aa: bool,
    keep_ratio: float,
    x: torch.Tensor,
    structural_features: torch.Tensor,
    adjacency: torch.Tensor,
    y: torch.Tensor,
    base_config: dict,
    device: torch.device,
):
    set_seed(base_config["seed"])

    training_cfg = base_config["training"]
    loss_cfg = base_config["loss"]
    model_cfg = copy.deepcopy(base_config["model"])

    model_cfg["input_dim"] = x.size(1)
    model_cfg["structural_dim"] = structural_features.size(1)
    model_cfg["use_ltk_aa"] = use_ltk_aa
    model_cfg["keep_ratio"] = keep_ratio

    model = DualTransformer(**model_cfg).to(device)
    alpha = loss_cfg.get("alpha", 0.5)
    criterion = DualReconstructionLoss(
        lambda_attribute=loss_cfg["lambda_attribute"],
        lambda_structure=loss_cfg["lambda_structure"],
        alpha=alpha,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None

    epochs = training_cfg["epochs"]
    gradient_clip = training_cfg["gradient_clip"]

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        outputs = model(x, structural_features, adjacency)
        losses = criterion(x, outputs["x_hat"], adjacency, outputs["a_logits"])
        total_loss = losses["total_loss"]

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"[{name}] Non-finite loss at epoch {epoch}")

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)
        optimizer.step()

        loss_val = total_loss.item()
        if loss_val < best_loss:
            best_loss = loss_val
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        outputs = model(x, structural_features, adjacency)

    errors = calculate_anomaly_scores(
        x,
        outputs["x_hat"],
        adjacency,
        outputs["a_logits"],
        alpha=alpha,
    )
    scores_np = errors["combined_score"].cpu().numpy()
    y_np = y.cpu().numpy().astype(int)

    roc_auc = float(roc_auc_score(y_np, scores_np))
    ap = float(average_precision_score(y_np, scores_np))
    precision, recall, _ = precision_recall_curve(y_np, scores_np)
    auprc = float(auc(recall, precision))

    feature_info = None
    if use_ltk_aa and model.ltk_aa is not None:
        logits = model.ltk_aa.importance_logits.detach().cpu().numpy()
        imp_scores = outputs["attr_scores"].detach().cpu().numpy()
        hard_mask = outputs["attr_mask"].detach().cpu().numpy().astype(int)
        k = model.ltk_aa.get_k()

        order = np.argsort(-imp_scores)
        rows = []
        for rank_idx, feat_idx in enumerate(order, start=1):
            is_sel = bool(hard_mask[feat_idx] == 1)
            rows.append({
                "rank": rank_idx,
                "feature_index": int(feat_idx),
                "importance_score": float(imp_scores[feat_idx]),
                "importance_logit": float(logits[feat_idx]),
                "selected": int(is_sel),
                "selection_status": "Selected" if is_sel else "Not Selected",
            })

        selected_indices = sorted([r["feature_index"] for r in rows if r["selected"] == 1])
        feature_info = {
            "k": k,
            "num_features": x.size(1),
            "selected_pct": 100.0 * k / x.size(1),
            "selected_indices": selected_indices,
            "ranked_rows": rows,
        }

    return {
        "name": name,
        "use_ltk_aa": use_ltk_aa,
        "keep_ratio": keep_ratio if use_ltk_aa else 1.0,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "roc_auc": roc_auc,
        "average_precision": ap,
        "auprc": auprc,
        "feature_info": feature_info,
    }


def save_feature_csv(rows: list, out_path: str):
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "rank",
                "feature_index",
                "importance_score",
                "importance_logit",
                "selected",
                "selection_status",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def plot_feature_importance(rows: list, ratio_pct: int, k: int, num_features: int, out_path: str, dataset_label: str = "Books"):
    # Plot sorted by importance_score (highest to lowest)
    feat_labels = [f"Feat {r['feature_index']}" for r in rows]
    scores = [r["importance_score"] for r in rows]
    colors = ["#1f77b4" if r["selected"] == 1 else "#b0b0b0" for r in rows]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars = ax.bar(range(len(rows)), scores, color=colors, edgecolor="#333333", linewidth=0.6)

    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(feat_labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Learned Importance Score (Sigmoid)", fontsize=11)
    ax.set_xlabel(f"{dataset_label} Dataset Feature Index (Sorted by Importance)", fontsize=11)
    ax.set_title(
        f"{dataset_label} Dataset — LTK-AA Learned Feature Importance ({ratio_pct}% Retention: {k}/{num_features} Selected)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_ylim(0, max(scores) * 1.15)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar, score in zip(bars, scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.008,
            f"{score:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=90,
        )

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#1f77b4", edgecolor="#333333", label=f"Selected (Top-{k})"),
        Patch(facecolor="#b0b0b0", edgecolor="#333333", label="Not Selected"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main(dataset_name: str = "books"):
    ds = dataset_name.lower()
    ds_label = ds.title()
    base_config = load_config("configs/books.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running LTK-AA {ds_label} experiment on device: {device}")

    data = load_dataset(ds)
    x, edge_index, y = preprocess_graph(data)
    num_nodes = x.size(0)
    structural_features = extract_structural_features(edge_index, num_nodes)
    adjacency = create_adjacency_matrix(edge_index, num_nodes)

    x = x.to(device)
    structural_features = structural_features.to(device)
    adjacency = adjacency.to(device)
    y = y.to(device)

    out_dir = "outputs/ltk_aa"
    os.makedirs(out_dir, exist_ok=True)

    configs_to_run = [
        ("Baseline (Dual Transformer)", False, 1.00),
        ("LTK-AA (25% retention)", True, 0.25),
        ("LTK-AA (50% retention)", True, 0.50),
        ("LTK-AA (75% retention)", True, 0.75),
        ("LTK-AA (100% retention)", True, 1.00),
    ]

    results = []
    for name, use_ltk, ratio in configs_to_run:
        print(f"\n--- Running: {name} ---")
        res = train_and_evaluate_config(
            name=name,
            use_ltk_aa=use_ltk,
            keep_ratio=ratio,
            x=x,
            structural_features=structural_features,
            adjacency=adjacency,
            y=y,
            base_config=base_config,
            device=device,
        )
        results.append(res)
        print(
            f"{name} -> Best Epoch: {res['best_epoch']}, Best Loss: {res['best_loss']:.6f}, "
            f"ROC-AUC: {res['roc_auc']:.6f}, AP: {res['average_precision']:.6f}, AUPRC: {res['auprc']:.6f}"
        )

        if res["feature_info"] is not None:
            pct = int(round(ratio * 100))
            fi = res["feature_info"]
            csv_path = os.path.join(out_dir, f"{ds}_feature_importance_{pct}.csv")
            save_feature_csv(fi["ranked_rows"], csv_path)
            print(
                f"Selected ({fi['k']}/{fi['num_features']} = {fi['selected_pct']:.2f}%): "
                f"{fi['selected_indices']}"
            )
            if pct == 50:
                plot_path = os.path.join(out_dir, f"{ds}_feature_importance_50.png")
                plot_feature_importance(fi["ranked_rows"], pct, fi["k"], fi["num_features"], plot_path, dataset_label=ds_label)
                print(f"Saved visualization: {plot_path}")

    comp_path = os.path.join(out_dir, f"{ds}_ltk_aa_comparison.csv")
    with open(comp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "configuration",
            "use_ltk_aa",
            "keep_ratio",
            "num_selected",
            "num_total",
            "selected_pct",
            "best_epoch",
            "best_loss",
            "roc_auc",
            "average_precision",
            "auprc",
            "selected_indices",
        ])
        for res in results:
            fi = res["feature_info"]
            num_sel = fi["k"] if fi else x.size(1)
            sel_pct = fi["selected_pct"] if fi else 100.0
            sel_idx = fi["selected_indices"] if fi else list(range(x.size(1)))
            writer.writerow([
                res["name"],
                res["use_ltk_aa"],
                res["keep_ratio"],
                num_sel,
                x.size(1),
                round(sel_pct, 2),
                res["best_epoch"],
                round(res["best_loss"], 6),
                round(res["roc_auc"], 6),
                round(res["average_precision"], 6),
                round(res["auprc"], 6),
                str(sel_idx),
            ])

    print(f"\n================ COMPARISON TABLE ({ds.upper()}) ================")
    for res in results:
        print(
            f"{res['name']:30s} | ROC-AUC: {res['roc_auc']:.6f} | AP: {res['average_precision']:.6f} | AUPRC: {res['auprc']:.6f}"
        )

    print("\n================ 50% RETENTION RANKED FEATURES ================")
    res_50 = [r for r in results if r["name"] == "LTK-AA (50% retention)"][0]
    for r in res_50["feature_info"]["ranked_rows"]:
        print(
            f"Rank {r['rank']:2d} | Feature {r['feature_index']:2d} | "
            f"Score: {r['importance_score']:.6f} | Logit: {r['importance_logit']:+.6f} | {r['selection_status']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="books")
    args = parser.parse_args()
    main(dataset_name=args.dataset)
