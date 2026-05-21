import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ----------------------------
# Paths
# ----------------------------
summary_csv = Path("data/processed/fraud_eval_summary.csv")
output_dir = Path("data/processed/report_figures")
output_dir.mkdir(parents=True, exist_ok=True)

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv(summary_csv)

# Optional: enforce method order
method_order = ["isolation_forest", "dbscan", "autoregressive", "transformer_autoencoder"]
df["method"] = pd.Categorical(df["method"], categories=method_order, ordered=True)
df = df.sort_values("method")

# Pretty labels for plots
label_map = {
    "isolation_forest": "Isolation Forest",
    "dbscan": "DBSCAN",
    "autoregressive": "Autoregressive",
    "transformer_autoencoder": "Transformer AE",
}
methods = [label_map.get(m, m) for m in df["method"]]

# ----------------------------
# Figure 1:
# Risk-label agreement and case-type agreement
# ----------------------------
x = range(len(df))
width = 0.35

plt.figure(figsize=(10, 5))
plt.bar([i - width / 2 for i in x], df["risk_label_agreement"], width=width, label="Risk-label agreement", color="#4C72B0")
plt.bar([i + width / 2 for i in x], df["case_type_agreement"], width=width, label="Case-type agreement", color="#DD8452")

plt.xticks(list(x), methods, rotation=0)
plt.ylabel("Agreement score")
plt.xlabel("Method")
plt.title("Fraud Benchmark: Method Agreement Comparison")
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()

fig1_path = output_dir / "fraud_method_agreement.png"
plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
plt.close()

# ----------------------------
# Figure 2:
# Average anomaly ratio on suspicious vs normal cases
# Split into two subplots: classical methods vs transformer
# ----------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Fraud Benchmark: Suspicious vs Normal Anomaly Ratios", fontsize=13)

TRANSFORMER_METHOD = "transformer_autoencoder"
method_slugs = df["method"].astype(str)

# Left subplot: classical methods only
classical = df[~method_slugs.eq(TRANSFORMER_METHOD)].reset_index(drop=True)
x_c = range(len(classical))
ax1.bar([i - width/2 for i in x_c], classical["avg_anomaly_ratio_suspicious"],
        width=width, label="Suspicious cases", color="#4C72B0")
ax1.bar([i + width/2 for i in x_c], classical["avg_anomaly_ratio_normal"],
        width=width, label="Normal cases", color="#DD8452")
classical_labels = [label_map.get(m, m) for m in classical["method"]]
ax1.set_xticks(list(x_c))
ax1.set_xticklabels(classical_labels, rotation=0)
ax1.set_ylabel("Average anomaly ratio")
ax1.set_xlabel("Method")
ax1.set_title("Classical Methods")
ax1.legend()
ax1.set_ylim(0, 0.15)

# Right subplot: transformer only
transformer = df[method_slugs.eq(TRANSFORMER_METHOD)].reset_index(drop=True)
ax2.set_ylabel("Average anomaly ratio")
ax2.set_xlabel("Method")
ax2.set_title("Transformer Autoencoder")
ax2.set_ylim(0, 0.45)

if not transformer.empty:
    x_t = range(len(transformer))
    ax2.bar([i - width/2 for i in x_t], transformer["avg_anomaly_ratio_suspicious"],
            width=width, label="Suspicious cases", color="#4C72B0")
    ax2.bar([i + width/2 for i in x_t], transformer["avg_anomaly_ratio_normal"],
            width=width, label="Normal cases", color="#DD8452")
    transformer_labels = [label_map.get(str(m), str(m)) for m in transformer["method"]]
    ax2.set_xticks(list(x_t))
    ax2.set_xticklabels(transformer_labels, rotation=0)
    ax2.legend()

    susp = float(transformer["avg_anomaly_ratio_suspicious"].iloc[0])
    norm = float(transformer["avg_anomaly_ratio_normal"].iloc[0])
    ratio = susp / norm if norm > 0 else 0
    ax2.annotate(f"Separation ratio: {ratio:.1f}x",
                xy=(0, susp), xytext=(0.3, susp + 0.02),
                fontsize=9, color="black",
                arrowprops=dict(arrowstyle="->", color="gray"))
else:
    ax2.text(
        0.5,
        0.5,
        "No transformer row in fraud_eval_summary.csv.\n"
        "Re-run: python3 scripts/eval_fraud_benchmark.py\n(all four methods run by default)",
        ha="center",
        va="center",
        transform=ax2.transAxes,
        fontsize=10,
    )
    ax2.set_xticks([])

plt.tight_layout()
fig2_path = output_dir / "fraud_anomaly_ratio_comparison.png"
plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:")
print(f" - {fig1_path}")
print(f" - {fig2_path}")