"""Summarise and plot learning curves from train.py / finetune.py runs made with --train-frac.

A run set is a directory of frac_<f>/ run directories, each holding metrics.json
(for the training-set sizes) and oof_predictions.csv (out-of-fold predictions of
every head and seed). For every head and training size the script reports

* macro-F1 against the LLM (silver) labels over all periods, and
* with --expert-dir, Cohen's kappa against the periods both doctors agree on,

and for every head the change per doubling of the training size: the OLS slope of
the metric on log2(training periods) over all (size, seed) runs, and the slope of
the gap to the text-free baseline head "count".

95% CIs come from one bootstrap that resamples authors (clusters of periods; the
test periods are a sample of authors too) together with seed indices. A seed index
is drawn once per replicate and used at every size and for every head, because seed
s gives the same dev authors and nested training subsets at all sizes and for all
heads (train.split_authors); the paired gap to the baseline uses the same draw.

    python -m src.trend_model.learning_curve runs/trend_model/lc \\
        --extra runs/trend_model/lc_ft \\
        --expert-dir data/expert_review \\
        --out runs/trend_model/lc_summary
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .data import STATE_LABELS, TREND_LABELS, load_expert_labels

# Display names of the heads and axes: English by default, "ja" for the Japanese figures.
LABEL_SETS = {
    "en": {"count": "Post-count baseline", "mean": "Mean pooling", "gru": "GRU", "transformer": "Transformer",
           "finetune": "ModernBERT", "_f1": "Macro-F1", "_silver": "pseudo-labels", "_ci": "95% CI",
           "_x": "Training periods (mean per fold)", "_doc": "{task} ({n} periods, both psychiatrists agree)",
           "_y": "{a} ({b})", "_kappa": "Cohen's kappa", "trend": "Trend direction", "state": "Dominant state"},
    "ja": {"count": "投稿量モデル", "mean": "平均プーリング", "gru": "GRU", "transformer": "Transformer",
           "finetune": "ModernBERT", "_f1": "マクロ平均F1", "_silver": "疑似ラベル", "_ci": "95%信頼区間",
           "_x": "学習に用いた期間数（1分割あたりの平均）", "_doc": "{task}（両ラベル一致の{n}期間）", "_y": "{a}（{b}）",
           "_kappa": "Cohen の κ", "trend": "トレンド方向", "state": "優勢状態"},
}
LABELS = dict(LABEL_SETS["en"])
BASELINE = "count"
# head -> (colour, marker, line style)
HEAD_STYLES = {"count": ("0.45", "o", "--"), "mean": ("#1F4E79", "s", "-."), "gru": ("#C65911", "^", "-"),
               "transformer": ("#2E7D32", "D", "-"), "finetune": ("#7030A0", "v", (0, (5, 1.5)))}
# task -> (column of oof_predictions.csv, label space, display name)
SILVER_TASKS = {"trend": ("trend", TREND_LABELS, "trend"), "state": ("state", STATE_LABELS, "state")}
# Trend first, like SILVER_TASKS.
DOCTOR_TASKS = {"trend": ("trend", TREND_LABELS, "trend"), "dominant": ("state", STATE_LABELS, "state")}
FRAC_DIR = re.compile(r"frac_(\d+(?:\.\d+)?)$")
FONT_FILE: Path | None = None  # --font-file; Hiragino (the default) cannot be embedded in PDF output


# ---------------------------------------------------------------- loading

@dataclass
class Curve:
    """Out-of-fold predictions of one head over the training sizes."""
    fracs: list[float]
    n_train: np.ndarray            # sizes x seeds, mean training periods per fold
    pred: dict[str, np.ndarray]    # column ("trend" / "state") -> sizes x seeds x periods, label strings


def _frac_dirs(root: Path, fracs: set[float] | None) -> list[tuple[float, Path]]:
    out = []
    for d in root.iterdir():
        m = FRAC_DIR.match(d.name)
        if d.is_dir() and m and (fracs is None or float(m.group(1)) in fracs):
            out.append((float(m.group(1)), d))
    return sorted(out)


def load_run_sets(roots: list[Path], fracs: set[float] | None = None) -> tuple[dict[str, Curve], dict]:
    """Return {head: Curve} and the scored periods {record_ids, author_ids, silver: {column: labels}}."""
    raw: dict = {}   # head -> frac -> seed -> {root, n_train, pred}
    periods: dict | None = None
    for root in roots:
        for frac, d in _frac_dirs(root, fracs):
            mfile, pfile = d / "metrics.json", d / "oof_predictions.csv"
            if not (mfile.exists() and pfile.exists()):
                continue
            heads = {h: r for h, r in json.loads(mfile.read_text())["heads"].items() if "+cal" not in h}
            rows: dict = {}
            with open(pfile, newline="") as fh:
                for row in csv.DictReader(fh):
                    if row["head"] in heads:
                        rows.setdefault((row["head"], int(row["seed"])), []).append(row)
            for (head, seed), rs in rows.items():
                rs.sort(key=lambda r: int(r["record_id"]))
                ids = [int(r["record_id"]) for r in rs]
                if periods is None:
                    periods = {"record_ids": ids, "author_ids": [int(r["author_id"]) for r in rs],
                               "silver": {c: [r[f"{c}_silver"] for r in rs] for c in ("trend", "state")}}
                if ids != periods["record_ids"]:
                    raise SystemExit(f"{d}/{head}/seed {seed} covers other periods (a --limit / --only-folds run?)")
                prev = raw.get(head, {}).get(frac, {}).get(seed)
                if prev is not None and prev["root"] != root:
                    raise SystemExit(f"head {head!r} at frac {frac} appears in more than one run set")
                raw.setdefault(head, {}).setdefault(frac, {})[seed] = {
                    "root": root, "n_train": float(np.mean(heads[head]["runs"][seed]["n_train"])),
                    "pred": {c: [r[f"{c}_pred"] for r in rs] for c in ("trend", "state")}}
    if periods is None:
        raise SystemExit("no run with metrics.json and oof_predictions.csv found")

    curves = {}
    for head, by_frac in raw.items():
        fr = sorted(by_frac)
        seeds = sorted(by_frac[fr[0]])
        if any(sorted(by_frac[f]) != seeds for f in fr):
            raise SystemExit(f"head {head!r} has different seeds at different sizes")
        curves[head] = Curve(
            fracs=fr,
            n_train=np.asarray([[by_frac[f][s]["n_train"] for s in seeds] for f in fr]),
            pred={c: np.asarray([[by_frac[f][s]["pred"][c] for s in seeds] for f in fr]) for c in ("trend", "state")})
    return curves, periods


def agreed_labels(expert_dir: Path) -> dict[str, dict[int, str]]:
    """Labels of the periods where both doctors agree (trend: UNCERTAIN dropped, as in train.expert_metrics)."""
    experts = load_expert_labels(expert_dir / "records.json", expert_dir / "users.json")
    ref: dict[str, dict[int, str]] = {"dominant": {}, "trend": {}}
    for rid, lab in experts.items():
        if "A" not in lab or "B" not in lab:
            continue
        if lab["A"]["dominant"] == lab["B"]["dominant"]:
            ref["dominant"][rid] = lab["A"]["dominant"]
        if lab["A"]["trend"] == lab["B"]["trend"] and lab["A"]["trend"] != "UNCERTAIN":
            ref["trend"][rid] = lab["A"]["trend"]
    return ref


# ---------------------------------------------------------------- metrics

def macro_f1(y: np.ndarray, p: np.ndarray, k: int, n_classes: int) -> float:
    """Macro-F1 over the first n_classes codes, absent classes scoring 0 (as train.macro_f1)."""
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)[:n_classes, :n_classes]
    tp = np.diag(cm)
    den = np.bincount(y, minlength=k)[:n_classes] + np.bincount(p, minlength=k)[:n_classes]
    return float(np.mean(np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)))


def kappa(y: np.ndarray, p: np.ndarray, k: int, n_classes: int) -> float:
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k).astype(float)
    n = cm.sum()
    po, pe = np.trace(cm) / n, (cm.sum(0) @ cm.sum(1)) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Slope of y on x over all finite points."""
    x, y = np.ravel(x), np.ravel(y)
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    xc = x - x.mean()
    return float(xc @ (y - y.mean()) / (xc @ xc))


# ---------------------------------------------------------------- bootstrap

def evaluate(curves: dict[str, Curve], periods: dict, column: str, labels: list[str], ref: dict[int, str],
             metric, n_boot: int = 2000, seed: int = 0) -> dict:
    """Per head: metric per (size, seed), slope per doubling and gap slope to the baseline, with bootstrap CIs.

    ref maps record_id -> reference label; only these periods are scored. labels is the
    model's label space (macro-F1 averages over it); reference labels outside it (a
    doctor's UNCERTAIN dominant state) get extra codes.
    """
    rids = periods["record_ids"]
    keep = [i for i, r in enumerate(rids) if r in ref]
    space = list(dict.fromkeys([*labels, *sorted(set(ref.values()) - set(labels))]))
    code = {lab: i for i, lab in enumerate(space)}
    k = len(space)
    y = np.asarray([code[ref[rids[i]]] for i in keep])
    pred = {h: np.vectorize(code.__getitem__)(c.pred[column][:, :, keep]) for h, c in curves.items()}
    authors = np.asarray(periods["author_ids"])[keep]
    groups = [np.flatnonzero(authors == a) for a in np.unique(authors)]
    rng = np.random.default_rng(seed)

    def table(idx: np.ndarray, seed_draw: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
        """head -> sizes x drawn seeds metric values on the periods idx."""
        yy = y[idx]
        return {h: np.asarray([[metric(yy, p[f, j][idx], k, len(labels)) for j in seed_draw[p.shape[1]]]
                               for f in range(p.shape[0])])
                for h, p in pred.items()}

    def slopes(m: dict[str, np.ndarray], seed_draw: dict[int, np.ndarray]) -> dict:
        res = {}
        for h, c in curves.items():
            x = np.log2(c.n_train[:, seed_draw[c.n_train.shape[1]]])
            res[h] = {"slope": ols_slope(x, m[h])}
            b = curves.get(BASELINE)
            if h == BASELINE or b is None or c.n_train.shape[1] != b.n_train.shape[1]:
                continue
            common = [i for i, f in enumerate(c.fracs) if f in b.fracs]
            if len(common) < 3:
                continue
            gap = m[h][common] - m[BASELINE][[b.fracs.index(c.fracs[i]) for i in common]]
            res[h]["gap"] = ols_slope(x[common], gap)
            res[h]["gap_ends"] = [float(np.nanmean(gap[0])), float(np.nanmean(gap[-1]))]
        return res

    n_seeds = {c.n_train.shape[1] for c in curves.values()}
    all_idx = np.arange(len(y))
    ident = {s: np.arange(s) for s in n_seeds}
    point = table(all_idx, ident)
    point_slopes = slopes(point, ident)
    boot_m: dict[str, list] = {h: [] for h in curves}
    boot_s: dict[str, dict] = {h: {"slope": [], "gap": []} for h in curves}
    for _ in range(n_boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        draw = {s: rng.integers(0, s, s) for s in n_seeds}
        m = table(idx, draw)
        for h, r in slopes(m, draw).items():
            boot_m[h].append(np.nanmean(m[h], 1))
            for key in ("slope", "gap"):
                if key in r:
                    boot_s[h][key].append(r[key])

    def ci(v) -> list[float]:
        return [float(q) for q in np.nanpercentile(v, [2.5, 97.5])]

    out = {}
    for h, c in curves.items():
        bm = np.asarray(boot_m[h])
        out[h] = {
            "n_periods": len(keep), "n_authors": len(groups),
            "points": [{"frac": f, "n_train": float(c.n_train[i].mean()),
                        "mean": float(np.nanmean(point[h][i])),
                        "std": float(np.nanstd(point[h][i], ddof=1)) if point[h].shape[1] > 1 else float("nan"),
                        "runs": [float(v) for v in point[h][i]], "ci95": ci(bm[:, i])}
                       for i, f in enumerate(c.fracs)],
            "slope_per_doubling": {"estimate": point_slopes[h]["slope"], "ci95": ci(boot_s[h]["slope"])},
        }
        if "gap" in point_slopes[h]:
            out[h]["gap_to_baseline"] = {"estimate": point_slopes[h]["gap"], "ci95": ci(boot_s[h]["gap"]),
                                         "first_last": point_slopes[h]["gap_ends"]}
    return out


# ---------------------------------------------------------------- plots

def _pyplot():
    import logging

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    families = ["Hiragino Sans", "Noto Sans CJK JP", "DejaVu Sans"]
    if FONT_FILE is not None:
        from matplotlib import font_manager
        font_manager.fontManager.addfont(str(FONT_FILE))
        families.insert(0, font_manager.FontProperties(fname=str(FONT_FILE)).get_name())
    plt.rcParams["font.family"] = families
    plt.rcParams["pdf.fonttype"] = 3  # Type 42 would wrap CFF fonts such as Harano Aji as TrueType
    return plt


def _size_axis(ax, sizes: list[float]) -> None:
    """Log2 x-axis ticked at the training sizes themselves."""
    ticks = sorted({round(x) for x in sizes})
    ax.set_xscale("log", base=2)
    ax.set_xlim(min(sizes) / 1.25, max(sizes) * 1.25)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(LABELS["_x"])
    ax.grid(alpha=0.3)


def plot(results: dict[str, dict], titles: dict[str, str], ylabel: str, out_file: Path,
         band: str, zero_line: bool = False) -> None:
    """One panel per task; error bars are the seed std (band="std") or the bootstrap CI (band="ci")."""
    plt = _pyplot()
    from matplotlib.colors import to_rgba
    # Sized for the text width (about 6.3 in for two panels) so that the font sizes are the printed sizes.
    plt.rcParams["font.size"] = 8
    fig, axes = plt.subplots(1, len(results), figsize=(3.15 * len(results), 2.75), squeeze=False)
    axes = axes[0]
    for ax, (task, res) in zip(axes, results.items()):
        heads = list(res)
        for j, head in enumerate(heads):
            pts = res[head]["points"]
            mu = np.asarray([p["mean"] for p in pts])
            if band == "std":
                err, off, bar = [p["std"] for p in pts], 1.0, dict(capsize=2)
            else:
                err = np.abs(np.asarray([p["ci95"] for p in pts]).T - mu)
                off = 1 + 0.04 * (j - (len(heads) - 1) / 2)  # keep overlapping CIs apart
                bar = dict(capsize=0, elinewidth=0.9)  # wide intervals: thin, faded bars keep the means readable
            # Colour, marker shape and line style all differ per head, so the lines stay apart in greyscale print.
            color, marker, ls = HEAD_STYLES.get(head, (f"C{j}", "o", "-"))
            style = dict(color=color, marker=marker, ls=ls, ecolor=to_rgba(color, 1.0 if band == "std" else 0.4))
            ax.errorbar([p["n_train"] * off for p in pts], mu, yerr=err, ms=4, lw=1.2,
                        label=LABELS.get(head, head), **style, **bar)
        if zero_line:
            ax.axhline(0, color="0.8", lw=0.8)
        _size_axis(ax, [p["n_train"] for h in heads for p in res[h]["points"]])
        ax.set_title(titles[task], fontsize=9.5)
    axes[0].set_ylabel(ylabel)
    # One shared legend under the panels, so that it never covers the curves.
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=len(names), fontsize=8, frameon=False,
               columnspacing=1.2, handlelength=2.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_file, dpi=200)


# ---------------------------------------------------------------- main

def _fmt(s: dict) -> str:
    return f"{s['estimate']:+.4f}  95% CI [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]"


def _print(title: str, results: dict[str, dict], decimals: int = 3) -> None:
    print(f"\n== {title}")
    for task, res in results.items():
        for head, r in res.items():
            pts = "  ".join(f"{p['mean']:.{decimals}f}" for p in r["points"])
            print(f"  {task:8s} {head:12s} n={r['n_periods']}  {pts}   slope {_fmt(r['slope_per_doubling'])}")
            if "gap_to_baseline" in r:
                g = r["gap_to_baseline"]
                print(f"  {'':8s} {'':12s} gap to {LABELS[BASELINE]} {g['first_last'][0]:+.3f} -> "
                      f"{g['first_last'][1]:+.3f}   slope {_fmt(g)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="run set with frac_*/ directories (train.py runs incl. the count baseline)")
    p.add_argument("--extra", type=Path, nargs="*", default=[], help="more run sets, e.g. the finetune.py runs")
    p.add_argument("--expert-dir", type=Path, default=None,
                   help="Argilla snapshot (records.json, users.json); adds the doctor-agreed kappa curves")
    p.add_argument("--fracs", type=float, nargs="*", default=None, help="only use these training fractions")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--labels", choices=sorted(LABEL_SETS), default="en", help="display names in the plots")
    p.add_argument("--format", default="png", help="plot file format (png, pdf, ...)")
    p.add_argument("--font-file", type=Path, default=None,
                   help="CJK font file for the plots, e.g. HaranoAjiGothic-Regular.otf (needed for PDF output)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    LABELS.update(LABEL_SETS[args.labels])
    global FONT_FILE
    FONT_FILE = args.font_file

    curves, periods = load_run_sets([args.root, *args.extra], set(args.fracs) if args.fracs else None)
    args.out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"silver_macro_f1": {}, "doctor_agreed_kappa": {}}

    for task, (col, labels, _) in SILVER_TASKS.items():
        ref = dict(zip(periods["record_ids"], periods["silver"][col]))
        summary["silver_macro_f1"][task] = evaluate(curves, periods, col, labels, ref, macro_f1, args.n_boot)
    _print("silver macro-F1 (per size: mean over seeds; slope per doubling, 95% CI over authors and seeds)",
           summary["silver_macro_f1"])
    plot(summary["silver_macro_f1"], {t: LABELS[v[2]] for t, v in SILVER_TASKS.items()},
         LABELS["_y"].format(a=LABELS["_f1"], b=LABELS["_silver"]), args.out / f"learning_curve.{args.format}", band="std")

    if args.expert_dir:
        agreed = agreed_labels(args.expert_dir)
        for task, (col, labels, _) in DOCTOR_TASKS.items():
            summary["doctor_agreed_kappa"][task] = evaluate(curves, periods, col, labels, agreed[task], kappa,
                                                            args.n_boot)
        _print("doctor-agreed kappa", summary["doctor_agreed_kappa"], decimals=2)
        res = summary["doctor_agreed_kappa"]
        plot(res, {t: LABELS["_doc"].format(task=LABELS[v[2]], n=next(iter(res[t].values()))["n_periods"])
                   for t, v in DOCTOR_TASKS.items()},
             LABELS["_y"].format(a=LABELS["_kappa"], b=LABELS["_ci"]), args.out / f"learning_curve_doctor.{args.format}", band="ci",
             zero_line=True)

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nwrote {args.out}/summary.json and the plots")


if __name__ == "__main__":
    main()
