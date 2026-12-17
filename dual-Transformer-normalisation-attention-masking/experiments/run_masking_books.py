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


def run_single(
    mask_enabled: bool,
    mask_ratio: float,
    seed: int,
    x: torch.Tensor,
    structural_features: torch.Tensor,
    adjacency: torch.Tensor,
    y: torch.Tensor,
    base_config: dict,
    device: torch.device,
):
    set_seed(seed)

    training_cfg = base_config["training"]
    loss_cfg = base_config["loss"]
    model_cfg = copy.deepcopy(base_config["model"])
    model_cfg["input_dim"] = x.size(1)
    model_cfg["structural_dim"] = structural_features.size(1)
    model_cfg["use_ltk_aa"] = False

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

    num_nodes = x.size(0)
    epochs = training_cfg["epochs"]
    gradient_clip = training_cfg["gradient_clip"]

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        mask_indices = None
        if mask_enabled and mask_ratio > 0.0:
            mask_indices, _ = DualTransformer.sample_mask_indices(num_nodes, mask_ratio, device)

        outputs = model(x, structural_features, adjacency, mask_indices=mask_indices)
        losses = criterion(x, outputs["x_hat"], adjacency, outputs["a_logits"], mask_indices=mask_indices)
        total_loss = losses["total_loss"]

        if not torch.isfinite(total_loss):
            raise RuntimeError(f"Non-finite loss at epoch {epoch}")

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)
        optimizer.step()

        total_val = total_loss.item()
        attr_val = losses["attribute_loss"].item()
        struct_val = losses["structural_loss"].item()
        history.append((epoch, total_val, attr_val, struct_val))

        if total_val < best_loss:
            best_loss = total_val
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

    # Inference: random masking is disabled (all nodes visible)
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        outputs = model(x, structural_features, adjacency, mask_indices=None)

    errors = calculate_anomaly_scores(
        x, outputs["x_hat"], adjacency, outputs["a_logits"], alpha=alpha
    )
    scores_np = errors["combined_score"].cpu().numpy()
    y_np = y.cpu().numpy().astype(int)

    roc_auc = float(roc_auc_score(y_np, scores_np))
    ap = float(average_precision_score(y_np, scores_np))
    precision, recall, _ = precision_recall_curve(y_np, scores_np)
    auprc = float(auc(recall, precision))

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_loss": best_loss,
        "final_total_loss": history[-1][1],
        "final_attr_loss": history[-1][2],
        "final_struct_loss": history[-1][3],
        "roc_auc": roc_auc,
        "ap": ap,
        "auprc": auprc,
        "history": history,
    }


def save_bar_plot(labels, means, stds, ylabel, title, out_path, color="#1f77b4"):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x_pos = np.arange(len(labels))
    bars = ax.bar(x_pos, means, yerr=stds, capsize=5, color=color, edgecolor="#333333", alpha=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    for bar, m, s in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + s + max(means) * 0.015,
            f"{m:.4f}\n±{s:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.22)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main(dataset_name="books", seeds=None):
    if seeds is None:
        seeds = [42, 123, 456]

    ds = dataset_name.lower()
    ds_label = ds.title()
    base_config = load_config("configs/books.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Node Masking Experiment on {ds_label} | Device: {device} | Seeds: {seeds}")

    data = load_dataset(ds)
    x, edge_index, y = preprocess_graph(data)
    num_nodes = x.size(0)
    structural_features = extract_structural_features(edge_index, num_nodes)
    adjacency = create_adjacency_matrix(edge_index, num_nodes)

    x = x.to(device)
    structural_features = structural_features.to(device)
    adjacency = adjacency.to(device)
    y = y.to(device)

    out_dir = "outputs/masking"
    os.makedirs(out_dir, exist_ok=True)

    configs = [
        ("Baseline (0%)", False, 0.00),
        ("Masked (30%)", True, 0.30),
        ("Masked (50%)", True, 0.50),
        ("Masked (70%)", True, 0.70),
    ]

    summary_rows = []
    loss_histories = {}

    for label, enabled, ratio in configs:
        seed_runs = []
        for s in seeds:
            res = run_single(
                mask_enabled=enabled,
                mask_ratio=ratio,
                seed=s,
                x=x,
                structural_features=structural_features,
                adjacency=adjacency,
                y=y,
                base_config=base_config,
                device=device,
            )
            seed_runs.append(res)
            print(
                f"  [{label} | seed={s}] Best Epoch={res['best_epoch']} | "
                f"Loss={res['best_loss']:.6f} | ROC-AUC={res['roc_auc']:.6f} | AP={res['ap']:.6f}"
            )

        aucs = [r["roc_auc"] for r in seed_runs]
        aps = [r["ap"] for r in seed_runs]
        auprcs = [r["auprc"] for r in seed_runs]
        tot_losses = [r["final_total_loss"] for r in seed_runs]
        attr_losses = [r["final_attr_loss"] for r in seed_runs]
        struct_losses = [r["final_struct_loss"] for r in seed_runs]

        # Average loss curve across seeds per epoch
        hist_arr = np.array([r["history"] for r in seed_runs])  # [S, E, 4]
        loss_histories[label] = hist_arr.mean(axis=0)  # [E, 4]

        row = {
            "model": label,
            "mask_ratio_pct": int(round(ratio * 100)),
            "roc_auc_mean": float(np.mean(aucs)),
            "roc_auc_std": float(np.std(aucs)),
            "ap_mean": float(np.mean(aps)),
            "ap_std": float(np.std(aps)),
            "auprc_mean": float(np.mean(auprcs)),
            "auprc_std": float(np.std(auprcs)),
            "final_total_loss_mean": float(np.mean(tot_losses)),
            "final_attr_loss_mean": float(np.mean(attr_losses)),
            "final_struct_loss_mean": float(np.mean(struct_losses)),
        }
        summary_rows.append(row)

    # Save summary CSV
    comp_csv = os.path.join(out_dir, f"{ds}_masking_comparison.csv")
    with open(comp_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Plots
    labels = [r["model"] for r in summary_rows]
    save_bar_plot(
        labels,
        [r["roc_auc_mean"] for r in summary_rows],
        [r["roc_auc_std"] for r in summary_rows],
        "ROC-AUC",
        f"{ds_label} Dataset — ROC-AUC by Node Masking Ratio (Mean ± Std)",
        os.path.join(out_dir, f"{ds}_masking_roc_auc.png"),
        color="#2b6cb0",
    )
    save_bar_plot(
        labels,
        [r["ap_mean"] for r in summary_rows],
        [r["ap_std"] for r in summary_rows],
        "Average Precision (AP)",
        f"{ds_label} Dataset — Average Precision (AP) by Node Masking Ratio (Mean ± Std)",
        os.path.join(out_dir, f"{ds}_masking_ap.png"),
        color="#2f855a",
    )

    # Training total loss curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, curve in loss_histories.items():
        ax.plot(curve[:, 0], curve[:, 1], label=label, linewidth=1.8)
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Total Reconstruction Loss", fontsize=11)
    ax.set_title(f"{ds_label} Dataset — Training Loss Curves (Mean Across Seeds)", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{ds}_masking_loss_curves.png"), dpi=200)
    plt.close(fig)

    # Branch loss comparison (Structural vs Attribute)
    fig, ax = plt.subplots(figsize=(9, 5))
    x_pos = np.arange(len(labels))
    width = 0.35
    ax.bar(x_pos - width / 2, [r["final_struct_loss_mean"] for r in summary_rows], width, label="Structural Loss")
    ax.bar(x_pos + width / 2, [r["final_attr_loss_mean"] for r in summary_rows], width, label="Attribute Loss")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Final Epoch Reconstruction Loss", fontsize=11)
    ax.set_title(f"{ds_label} Dataset — Structural vs Attribute Reconstruction Loss", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{ds}_masking_branch_losses.png"), dpi=200)
    plt.close(fig)

    print(f"\n================ {ds.upper()} MASKING SUMMARY ================")
    for r in summary_rows:
        print(
            f"{r['model']:15s} | ROC-AUC: {r['roc_auc_mean']:.6f} ± {r['roc_auc_std']:.6f} | "
            f"AP: {r['ap_mean']:.6f} ± {r['ap_std']:.6f} | "
            f"StructLoss: {r['final_struct_loss_mean']:.4f} | AttrLoss: {r['final_attr_loss_mean']:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="books")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    args = parser.parse_args()
    main(dataset_name=args.dataset, seeds=args.seeds)
