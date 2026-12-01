"""
eda.py
------
Exploratory data analysis: summary statistics and descriptive figures used in
the "Data Collection" section of the paper.

Outputs
  results/tables/summary_stats.csv, sentiment_by_airline.csv, negative_reasons_by_airline.csv
  results/figures/fig1_sentiment_distribution.png
  results/figures/fig2_sentiment_by_airline.png
  results/figures/fig3_negative_reasons.png
  results/figures/fig4_tweet_length.png
  results/figures/fig5_tweets_per_day.png

Run directly:  python -m src.eda
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from . import config as C
from .data_loader import deduplicate, load_raw, load_splits


def summary_statistics(raw: pd.DataFrame, df: pd.DataFrame, splits) -> dict:
    """Headline numbers reported in the paper (Table 1)."""
    n_words = df["text"].str.split().str.len()
    stats = {
        "raw_rows": int(len(raw)),
        "after_dedup": int(len(df)),
        "duplicates_removed": int(len(raw) - len(df)),
        "n_airlines": int(df["airline"].nunique()),
        "date_min": str(df["tweet_created"].min().date()),
        "date_max": str(df["tweet_created"].max().date()),
        "sentiment_counts": df["airline_sentiment"].value_counts().to_dict(),
        "sentiment_pct": (df["airline_sentiment"].value_counts(normalize=True) * 100).round(1).to_dict(),
        "mean_words": round(float(n_words.mean()), 1),
        "median_words": float(n_words.median()),
        "max_words": int(n_words.max()),
        "mean_label_confidence": round(float(df["airline_sentiment_confidence"].mean()), 3),
        "pct_conf_below_0_7": round(float((df["airline_sentiment_confidence"] < 0.7).mean() * 100), 1),
        "corrupted_late_cancel_tweets": int(df["text"].str.contains("Late Flight|Cancelled Flight").sum()),
        "split_sizes": {n: int(len(s)) for n, s in zip(("train", "val", "test"), splits)},
        "split_class_pct": {n: (s["airline_sentiment"].value_counts(normalize=True) * 100).round(1).to_dict()
                            for n, s in zip(("train", "val", "test"), splits)},
    }
    with open(C.TABLE_DIR / "summary_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def run():
    C.set_plot_style()
    raw = load_raw()
    df = deduplicate(raw.copy())
    splits = load_splits()
    stats = summary_statistics(raw, df, splits)
    print(json.dumps(stats, indent=2))

    # ---------- Fig 1: overall class distribution ---------------------------
    counts = df["airline_sentiment"].value_counts().reindex(C.LABELS)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar(counts.index, counts.values, color=[C.PALETTE[l] for l in C.LABELS],
           width=0.6, edgecolor="white", linewidth=2)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 120, f"{v:,}\n({v / counts.sum():.0%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_ylabel("Number of tweets")
    ax.set_title("Sentiment class distribution (n = {:,})".format(len(df)))
    ax.grid(axis="x", visible=False)
    fig.savefig(C.FIG_DIR / "fig1_sentiment_distribution.png"); plt.close(fig)

    # ---------- Fig 2: sentiment by airline (100 % stacked bars) ------------
    ct = pd.crosstab(df["airline"], df["airline_sentiment"]).reindex(columns=C.LABELS)
    ct["n"] = ct.sum(axis=1)
    pct = ct[C.LABELS].div(ct["n"], axis=0) * 100
    pct["net_sentiment"] = pct["positive"] - pct["negative"]
    pct = pct.sort_values("net_sentiment")
    out = ct.join(pct.add_suffix("_pct"))
    out.to_csv(C.TABLE_DIR / "sentiment_by_airline.csv")

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    left = np.zeros(len(pct))
    for lab in C.LABELS:
        ax.barh(pct.index, pct[lab], left=left, color=C.PALETTE[lab], label=lab.capitalize(),
                edgecolor="white", linewidth=2, height=0.65)
        for y, (l0, w) in enumerate(zip(left, pct[lab])):
            if w > 7:
                ax.text(l0 + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if lab != "neutral" else C.INK)
        left += pct[lab].values
    ax.set_yticks(range(len(pct)))
    ax.set_yticklabels([f"{a}  (n={ct.loc[a, 'n']:,})" for a in pct.index])
    ax.set_xlim(0, 100); ax.set_xlabel("% of tweets about the airline")
    ax.set_title("Sentiment mix by airline (sorted by net sentiment)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.07))
    ax.grid(axis="y", visible=False)
    fig.savefig(C.FIG_DIR / "fig2_sentiment_by_airline.png"); plt.close(fig)

    # ---------- Fig 3: negative-reason heatmap ------------------------------
    neg = df[df["airline_sentiment"] == "negative"]
    rc = pd.crosstab(neg["negativereason"], neg["airline"], normalize="columns") * 100
    rc = rc.loc[neg["negativereason"].value_counts().index]
    rc.to_csv(C.TABLE_DIR / "negative_reasons_by_airline.csv")
    neg["negativereason"].value_counts().to_csv(C.TABLE_DIR / "negative_reasons_overall.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sns.heatmap(rc, annot=True, fmt=".0f", cmap=C.SEQ_CMAP, cbar_kws={"label": "% of airline's negative tweets"},
                linewidths=1, linecolor="white", ax=ax, annot_kws={"size": 8.5})
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.set_title("Drivers of negative sentiment by airline (column %)")
    fig.savefig(C.FIG_DIR / "fig3_negative_reasons.png"); plt.close(fig)

    # ---------- Fig 4: tweet length by sentiment ----------------------------
    df["n_words"] = df["text"].str.split().str.len()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for lab in C.LABELS:
        sns.kdeplot(df.loc[df.airline_sentiment == lab, "n_words"], ax=ax, color=C.PALETTE[lab],
                    label=f"{lab.capitalize()} (median {df.loc[df.airline_sentiment == lab, 'n_words'].median():.0f})",
                    linewidth=2, bw_adjust=1.2, clip=(0, 40))
    ax.set_xlabel("Words per tweet"); ax.set_ylabel("Density")
    ax.set_title("Tweet length by sentiment"); ax.legend()
    fig.savefig(C.FIG_DIR / "fig4_tweet_length.png"); plt.close(fig)

    # ---------- Fig 5: tweets per day ---------------------------------------
    daily = (df.assign(day=df["tweet_created"].dt.date)
               .groupby(["day", "airline_sentiment"]).size().unstack().reindex(columns=C.LABELS).fillna(0))
    daily.to_csv(C.TABLE_DIR / "tweets_per_day.csv")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for lab in C.LABELS:
        ax.plot(range(len(daily)), daily[lab], marker="o", markersize=5, linewidth=2,
                color=C.PALETTE[lab], label=lab.capitalize())
    ax.set_xticks(range(len(daily)))
    ax.set_xticklabels([d.strftime("%b %d") for d in daily.index], rotation=0, fontsize=8.5)
    ax.set_ylabel("Tweets per day"); ax.set_title("Daily tweet volume by sentiment (Feb 2015)")
    ax.legend(ncol=3)
    fig.savefig(C.FIG_DIR / "fig5_tweets_per_day.png"); plt.close(fig)
    print("[eda] figures written to", C.FIG_DIR)
    return stats


if __name__ == "__main__":
    run()
