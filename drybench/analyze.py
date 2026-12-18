"""
drybench.analyze -- every table, figure and in-text number of the paper.

    python -m drybench.analyze --scored results/scored.csv.gz --out paper_out

Reads the per-generation table written by drybench.score and writes

    paper_out/tables/*.tex     LaTeX tables (\\input by the paper)
    paper_out/figs/*.pdf       figures
    paper_out/numbers.tex      \\newcommand macros for every number quoted in the text
    paper_out/summary.txt      a plain-text dump of every table

Nothing is typed by hand: a missing experiment produces a missing table, never a
stale number.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import OrderedDict

import numpy as np
import pandas as pd

MODEL_NAMES = OrderedDict([
    ("q1.5b", "Qwen2.5-1.5B"), ("l3b", "Llama-3.2-3B"), ("q7b", "Qwen2.5-7B"),
    ("q14b", "Qwen2.5-14B"), ("l70b", "Llama-3.3-70B"), ("oss120b", "GPT-OSS-120B"),
    ("q3b", "Qwen2.5-3B"), ("mistral7b", "Mistral-7B-v0.3"), ("llama8b", "Llama-3.1-8B"),
    ("nemo12b", "Mistral-Nemo-12B"), ("olmo7b", "OLMo-3-7B"), ("gemma12b", "Gemma-4-12B"),
    ("q32b", "Qwen2.5-32B"), ("oss20b", "GPT-OSS-20B"),
])
PRIMARY = ["q1.5b", "l3b", "q7b"]

# display names for the operating points that appear in tables
L = {
    "none": "No intervention",
    "DRY": "DRY",
    "DRY (gen-only)": "DRY, generated-only scope",
    "DRY, no breakers": "DRY, no breakers",
    "DRY (submitted-code setting)": "DRY, $L{=}3$, $\\lambda{=}1.4$",
    "n-gram block n=4 (prompt+gen)": "No-repeat 4-gram (prompt+gen.)",
    "n-gram block n=4 (gen-only)": "No-repeat 4-gram (gen.\\ only)",
    "n-gram block n=4 + breakers": "No-repeat 4-gram + breakers (prompt+gen.)",
    "n-gram block n=4 + breakers (gen-only)": "No-repeat 4-gram + breakers (gen.\\ only)",
    "rep[1.05,full]": "Repetition penalty 1.05", "rep[1.1,full]": "Repetition penalty 1.10",
    "rep[1.15,full]": "Repetition penalty 1.15", "rep[1.2,full]": "Repetition penalty 1.20",
    "rep[1.3,full]": "Repetition penalty 1.30", "rep[1.5,full]": "Repetition penalty 1.50",
    "rep[1.2,gen]": "Repetition penalty 1.20 (gen.\\ only)",
    "pres[0.5,full]": "Presence penalty 0.5", "pres[1.0,full]": "Presence penalty 1.0",
    "freq[0.25,full]": "Frequency penalty 0.25", "freq[0.5,full]": "Frequency penalty 0.5",
    "freq[0.5,gen]": "Frequency penalty 0.5 (gen.\\ only)",
    "min_p[0.1]": "Min-$p$ 0.1", "placebo": "Placebo (yoked)",
    "cd[a=0.1,b=0.5]": "Contrastive decoding",
    "dry[exp,m=1.6,b=1.75,L=2,default,full]": "DRY, $\\lambda{=}1.6$",
    "dry[exp,m=3.2,b=1.75,L=2,default,full]": "DRY, $\\lambda{=}3.2$",
    "dry[const,m=4.0,b=1.75,L=3,default,full]": "Soft fixed-$n$ ($n{=}4$, $\\lambda{=}4$) + breakers",
    "dry[const,m=4.0,b=1.75,L=3,none,full]": "Soft fixed-$n$ ($n{=}4$, $\\lambda{=}4$)",
    "DRY + rep 1.05": "DRY + rep.\\ penalty 1.05",
    "ngram[n=8,none,gen]": "No-repeat 8-gram (gen.\\ only)",
    "ngram[n=8,none,full]": "No-repeat 8-gram (prompt+gen.)",
    "dry[exp,m=0.8,b=1.75,L=2,math,full]": "DRY, math breakers",
    "dry[exp,m=0.8,b=1.75,L=2,structure,full]": "DRY, structure breakers",
    "dry[exp,m=0.8,b=1.75,L=2,ooba,full]": "DRY, 4-token breakers",
    "dry[exp,m=0.8,b=1.75,L=4,default,full]": "DRY, $L{=}4$",
    "dry[exp,m=0.8,b=1.75,L=4,default,gen]": "DRY, $L{=}4$, generated-only scope",
    "dry[exp,m=0.8,b=1.75,L=7,default,full]": "DRY, $L{=}7$",
    "dry[linear,m=1.0,b=1.75,L=3,default,full]": "Linear growth ($L{=}3$, $\\lambda{=}1$)",
    "pres[1.0,full]": "Presence penalty 1.0",
}


def nm(label: str) -> str:
    return L.get(label, label.replace("_", "\\_"))


# --------------------------------------------------------------------------- #
#  spec parsing                                                                #
# --------------------------------------------------------------------------- #
def parse_key(key: str) -> dict:
    """Structured description of a method from its JSON spec key."""
    sp = json.loads(key)
    procs = sp.get("procs", [])
    out = {"family": "none", "n_procs": len(procs), "strength": 0.0, "scope": "", "brk": "",
           "shape": "", "Lm": 0, "base": 0.0}
    if sp.get("cd"):
        if procs:                       # contrastive decoding stacked on another method is a stack, not CD
            out["family"] = "stack"
            return out
        out.update(family="cd", strength=sp["cd"]["beta"], alpha=sp["cd"]["alpha"])
        return out
    if not procs:
        return out
    if len(procs) > 1:
        out["family"] = "stack"
        return out
    p = procs[0]
    t = p["t"]
    if t == "suffix":
        fam = {"exp": "dry", "hard": "ngram", "const": "const", "linear": "linear"}[p["shape"]]
        out.update(family=fam, shape=p["shape"], strength=p["mult"], base=p["base"], Lm=p["L"],
                   brk=p["brk"], scope=p["scope"])
        if fam == "ngram":
            out["strength"] = p["L"] + 1
    elif t in ("rep", "pres", "freq"):
        out.update(family=t, strength=p["pen"], scope=p.get("scope", "full"))
    elif t == "placebo":
        out.update(family="placebo")
    else:
        out.update(family=t, strength=p.get("v", 0.0))
    return out


# --------------------------------------------------------------------------- #
#  aggregation                                                                 #
# --------------------------------------------------------------------------- #
LOOP_COLS = ["ser4", "ser8", "ser16", "ser4_gen", "ser8_gen", "d4", "lfl", "mmsl", "mmsl_gen",
             "rep4", "has_loop", "stuck", "loop_frac", "gen_len", "truncated"]


def cell_means(d: pd.DataFrame, cols) -> pd.DataFrame:
    """Mean per (model, label); telemetry is normalised per decoding step."""
    g = d.groupby(["model", "label"], sort=False)
    out = g[[c for c in cols if c in d.columns]].mean()
    if "steps" in d.columns:
        s = g[["tv_sum", "kl_sum", "act_steps", "flip_steps", "steps", "base_lp"]].sum()
        out["tv_tok"] = s.tv_sum / s.steps
        out["kl_tok"] = s.kl_sum / s.steps
        out["act_pct"] = 100 * s.act_steps / s.steps
        out["flip_pct"] = 100 * s.flip_steps / s.steps
        out["base_nll"] = -s.base_lp / s.steps
    out["n"] = g.size()
    return out


def macro(d: pd.DataFrame, models, cols) -> pd.DataFrame:
    """Macro-average over models (labels missing on any model are dropped)."""
    cm = cell_means(d[d.model.isin(models)], cols)
    cnt = cm.groupby("label").size()
    keep = cnt[cnt == len(models)].index
    return cm[cm.index.get_level_values("label").isin(keep)].groupby("label").mean()


def boot_ci(d: pd.DataFrame, models, label, col="ser4", base="none", n_boot=2000, seed=0):
    """
    Paired bootstrap over prompts. Returns (value CI, relative-reduction CI vs base).
    Each replicate resamples the prompt set, then macro-averages over models.
    """
    rng = np.random.default_rng(seed)
    x = d[d.model.isin(models) & d.label.isin([label, base])]
    pm = x.groupby(["model", "label", "item_id"])[col].mean().unstack("item_id")
    items = pm.columns
    idx = rng.integers(0, len(items), size=(n_boot, len(items)))
    vals, reds = [], []
    A = np.stack([pm.loc[(m, label)].values for m in models])
    B = np.stack([pm.loc[(m, base)].values for m in models])
    a = A[:, idx].mean(-1).mean(0)
    b = B[:, idx].mean(-1).mean(0)
    red = 1 - a / b
    q = lambda v: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))  # noqa: E731
    return q(a), q(red)


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:.{nd}f}"
    return s


def f3(x):
    """0.123 -> .123 style for compact tables."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0.") else s


def pct(x, nd=1):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{100*x:.{nd}f}"


class Out:
    def __init__(self, root):
        self.root = root
        os.makedirs(os.path.join(root, "tables"), exist_ok=True)
        os.makedirs(os.path.join(root, "figs"), exist_ok=True)
        self.numbers = OrderedDict()
        self.summary = []

    def table(self, name, body):
        with open(os.path.join(self.root, "tables", name + ".tex"), "w") as f:
            f.write(body)
        self.summary.append(f"\n===== {name} =====\n{body}")

    def num(self, name, value):
        assert re.fullmatch(r"[A-Za-z]+", name), name
        self.numbers[name] = value

    def md(self, name, text):
        os.makedirs(os.path.join(self.root, "md"), exist_ok=True)
        with open(os.path.join(self.root, "md", name + ".md"), "w") as f:
            f.write(text)

    def note(self, text):
        self.summary.append(text)

    def close(self):
        with open(os.path.join(self.root, "numbers.tex"), "w") as f:
            f.write("% generated by drybench.analyze -- do not edit\n")
            for k, v in self.numbers.items():
                f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
        with open(os.path.join(self.root, "summary.txt"), "w") as f:
            f.write("\n".join(self.summary))


def have(d, **kw):
    x = d
    for k, v in kw.items():
        x = x[x[k].isin(v) if isinstance(v, (list, tuple, set)) else x[k] == v]
    return x


def tabular(header, rows, align, caption=None, label=None, size="\\small", note=None,
            star=False, pos="t", fit=False):
    env = "table*" if star else "table"
    s = [f"\\begin{{{env}}}[{pos}]", "\\centering" + size]
    if caption:
        s.append(f"\\caption{{{caption}}}")
    if label:
        s.append(f"\\label{{{label}}}")
    if fit:
        # shrink to the text width if too wide; never enlarge
        s.append("\\resizebox{\\ifdim\\width>\\linewidth\\linewidth\\else\\width\\fi}{!}{%")
    s.append(f"\\begin{{tabular}}{{{align}}}")
    s.append("\\toprule")
    s.extend(header if isinstance(header, list) else [header])
    s.append("\\midrule")
    s.extend(rows)
    s.append("\\bottomrule")
    if note:
        ncol = len(re.sub(r"@\{[^}]*\}", "", align).replace("|", ""))
        s.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\scriptsize {note}}}")
    s.append("\\end{tabular}" + ("}" if fit else ""))
    s.append(f"\\end{{{env}}}")
    return "\n".join(s) + "\n"


# --------------------------------------------------------------------------- #
#  figure style                                                                #
# --------------------------------------------------------------------------- #
# Categorical slots follow a fixed entity -> hue assignment (validated palette:
# adjacent CVD dE >= 9.1, normal-vision dE >= 19.6). Marker shape is the
# secondary encoding, and curves are labelled directly.
FAM_STYLE = OrderedDict([
    ("dry",   dict(color="#2a78d6", marker="o", name="DRY (exponential)")),
    ("rep",   dict(color="#eb6834", marker="s", name="Repetition penalty")),
    ("freq",  dict(color="#1baf7a", marker="^", name="Frequency penalty")),
    ("pres",  dict(color="#eda100", marker="v", name="Presence penalty")),
    ("const", dict(color="#e87ba4", marker="D", name="Soft fixed-$n$ penalty")),
    ("ngram", dict(color="#6250d6", marker="X", name="No-repeat $n$-gram (hard)")),
])
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "lines.linewidth": 1.4, "lines.markersize": 4.5,
        "pdf.fonttype": 42,
    })
    return plt


def savefig(fig, out: Out, name: str):
    import matplotlib.pyplot as plt
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out.root, "figs", f"{name}.{ext}"))
    plt.close(fig)


# --------------------------------------------------------------------------- #
#  families of strength sweeps                                                 #
# --------------------------------------------------------------------------- #
def sweep_table(d: pd.DataFrame, models, cols, extra_cols=()):
    """One row per label with parsed spec fields, macro-averaged over models."""
    t = macro(d, models, list(cols) + list(extra_cols))
    keys = d.drop_duplicates("label").set_index("label")["key"]
    meta = pd.DataFrame([parse_key(keys[l]) for l in t.index], index=t.index)
    return pd.concat([t, meta], axis=1)


def family_curves(t: pd.DataFrame):
    """label lists for the canonical strength sweep of each family (full scope)."""
    out = OrderedDict()
    q = t[(t.family == "dry") & (t.brk == "default") & (t.scope == "full") & (t.Lm == 2)
          & (t.base == 1.75)]
    out["dry"] = q.sort_values("strength").index.tolist()
    for fam in ("rep", "freq", "pres"):
        q = t[(t.family == fam) & (t.scope == "full")]
        out[fam] = q.sort_values("strength").index.tolist()
    q = t[(t.family == "const") & (t.brk == "default") & (t.scope == "full") & (t.Lm == 3)]
    out["const"] = q.sort_values("strength").index.tolist()
    q = t[(t.family == "ngram") & (t.brk == "none") & (t.scope == "gen")]
    out["ngram"] = q.sort_values("strength", ascending=False).index.tolist()
    return out


# --------------------------------------------------------------------------- #
#  1. main loop-suppression table                                              #
# --------------------------------------------------------------------------- #
MAIN_ROWS = ["none", "rep[1.1,full]", "rep[1.2,full]", "pres[0.5,full]", "freq[0.5,full]",
             "n-gram block n=4 (prompt+gen)", "n-gram block n=4 (gen-only)", "CD", "min_p[0.1]", "placebo",
             "DRY", "dry[exp,m=3.2,b=1.75,L=2,default,full]"]


def best_cd(d, models):
    """Contrastive-decoding configuration with the lowest dev-split SER@4."""
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "dev") & d.label.str.startswith("cd[")]
    if x.empty:
        return None
    t = macro(x, models, ["ser4"])
    return t.ser4.idxmin() if len(t) else None


def tab_main(d, out: Out, models=PRIMARY):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")]
    t = macro(x, models, LOOP_COLS)
    if "none" not in t.index or "DRY" not in t.index:
        return
    cd = best_cd(d, models)
    names = dict(L)
    names.update({"ngram[n=4,none,full]": L["n-gram block n=4 (prompt+gen)"],
                  "ngram[n=4,none,gen]": L["n-gram block n=4 (gen-only)"]})
    rows = []
    b = t.loc["none"]
    for lab in MAIN_ROWS:
        key = cd if lab == "CD" else lab
        if key is None or key not in t.index:
            continue
        r = t.loc[key]
        (lo, hi), (rlo, rhi) = boot_ci(x, models, key)
        name = ("Contrastive decoding (dev-tuned)" if lab == "CD" else names.get(key, key))
        bold = lab.startswith("DRY") or lab.startswith("dry[")
        red = "--" if key == "none" else f"{100*(1-r.ser4/b.ser4):.0f}\\,{{\\scriptsize[{100*rlo:.0f}, {100*rhi:.0f}]}}"
        cells = [f3(r.ser4), red, f3(r.ser8), f3(r.ser16), f3(r.d4),
                 "--" if key == "none" else f"{r.act_pct:.0f}", "--" if key == "none" else f3(r.tv_tok),
                 f"{r.base_nll:.2f}"]
        if bold:
            name = f"\\textbf{{{name}}}"
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
        if lab in ("freq[0.5,full]", "n-gram block n=4 (gen-only)", "placebo"):
            rows.append("\\midrule")
    n_gen = int(x[x.model.isin(models) & x.label.isin(t.index)].shape[0])
    cap = ("\\textbf{Loop suppression and its cost at standard settings.} Loop suite, test split, "
           "regime~A ($T{=}1$, top-$p{=}1$), macro-averaged over " + ", ".join(MODEL_NAMES[m] for m in models)
           + " (3 seeds). Red.: relative SER@4 reduction with a 95\\% paired bootstrap interval over prompts. "
           "Steps: \\% of decoding steps whose distribution the method changes. TV: mean total-variation "
           "distance per step between the model's own next-token distribution and the modified one. "
           "NLL: negative log-likelihood per token of the generated text under the unmodified model.")
    hdr = ("Method & SER@4\\,$\\downarrow$ & Red.\\,\\% & SER@8\\,$\\downarrow$ & SER@16\\,$\\downarrow$ & "
           "D-4\\,$\\uparrow$ & Steps\\,\\% & TV\\,$\\downarrow$ & NLL \\\\")
    out.table("tab_main", tabular(hdr, rows, "@{}lcccccccc@{}", cap, "tab:main"))
    dry = t.loc["DRY"]
    out.num("baseSerFour", f3(b.ser4)); out.num("drySerFour", f3(dry.ser4))
    out.num("dryRedFour", f"{100*(1-dry.ser4/b.ser4):.0f}")
    out.num("dryRedEight", f"{100*(1-dry.ser8/b.ser8):.0f}")
    out.num("dryRedSixteen", f"{100*(1-dry.ser16/b.ser16):.0f}")
    out.num("dryActPct", f"{dry.act_pct:.0f}"); out.num("dryTV", f3(dry.tv_tok))
    out.num("nMainGen", f"{n_gen:,}".replace(",", "{,}"))
    return t


def tab_permodel(d, out: Out, models=("q1.5b", "l3b", "q7b", "q14b")):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")]
    cd = best_cd(d, PRIMARY)
    labs = [cd if l == "CD" else l for l in MAIN_ROWS]
    ms = [m for m in models if m in set(x.model)]
    cm = cell_means(x[x.model.isin(ms)], ["ser4", "ser8", "d4"])
    rows = []
    for lab in labs:
        if lab is None:
            continue
        cells = []
        for m in ms:
            if (m, lab) in cm.index:
                r = cm.loc[(m, lab)]
                cells += [f3(r.ser4), f3(r.ser8), f3(r.d4)]
            else:
                cells += ["--"] * 3
        nmx = "Contrastive decoding" if lab == cd else {**L, "ngram[n=4,none,full]": L["n-gram block n=4 (prompt+gen)"],
                                                         "ngram[n=4,none,gen]": L["n-gram block n=4 (gen-only)"]}.get(lab, lab)
        rows.append(f"{nmx} & " + " & ".join(cells) + " \\\\")
    h1 = " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{MODEL_NAMES[m]}}}" for m in ms) + " \\\\"
    cm_rules = "".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(ms)))
    h2 = "Method & " + " & ".join(["S@4 & S@8 & D-4"] * len(ms)) + " \\\\"
    out.table("tab_permodel", tabular([h1, cm_rules, h2], rows, "@{}l" + "ccc" * len(ms) + "@{}",
              "Per-model loop-suite results (regime~A, test split, 3 seeds). S@4, S@8: suffix-extension "
              "rates; D-4: distinct-4.", "tab:per-model", size="\\scriptsize", pos="h", fit=True))


# --------------------------------------------------------------------------- #
#  2. suppression vs. distortion                                               #
# --------------------------------------------------------------------------- #
def fig_distortion(d, out: Out, models=PRIMARY):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")]
    t = sweep_table(x, models, LOOP_COLS)
    if "none" not in t.index:
        return
    b = t.loc["none"]
    curves = family_curves(t)
    # the standard (prompt + generation) form of n-gram blocking spans the whole x-range
    curves["ngram"] = t[(t.family == "ngram") & (t.brk == "none") & (t.scope == "full")] \
        .sort_values("strength", ascending=False).index.tolist()
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.25), gridspec_kw=dict(wspace=0.27))
    panels = [("tv_tok", "TV distance per step", True), ("base_nll", "NLL under the base model", False)]
    ends = {"dry": "$\\lambda{=}6.4$", "rep": "$\\theta{=}1.5$", "ngram": "$n{=}3$"}
    for ax, (ycol, ylab, logy) in zip(axes, panels):
        for fam, labs in curves.items():
            if len(labs) < 1:
                continue
            st = FAM_STYLE[fam]
            xs = [100 * (1 - t.loc[l].ser8 / b.ser8) for l in labs]
            ys = [t.loc[l][ycol] for l in labs]
            ax.plot(xs, ys, color=st["color"], marker=st["marker"], label=st["name"],
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3,
                    lw=1.8 if fam == "dry" else 1.2)
        if logy:
            ax.set_yscale("log")
        else:
            ax.axhline(b.base_nll, color=MUTED, linewidth=0.6, zorder=1)
            ax.annotate("no intervention", (3, b.base_nll), xytext=(0, 4), textcoords="offset points",
                        fontsize=7, color=MUTED, ha="left")
        ax.set_xlabel("Long loops removed: SER@8 reduction (%)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, 103)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.19),
               columnspacing=1.4, handletextpad=0.5)
    savefig(fig, out, "fig_distortion")
    # numbers: distortion at matched suppression (DRY lambda=3.2 vs the penalty that gets closest)
    try:
        dry = t.loc["dry[exp,m=3.2,b=1.75,L=2,default,full]"]
        tgt = 1 - dry.ser4 / b.ser4
        q = t[(t.family == "rep") & (t.scope == "full")]
        j = (1 - q.ser4 / b.ser4 - tgt).abs().idxmin()
        out.num("isoDryRed", f"{100*tgt:.0f}")
        out.num("isoRepLabel", f"{t.loc[j].strength:.2f}")
        out.num("isoRepRed", f"{100*(1-t.loc[j].ser4/b.ser4):.0f}")
        out.num("isoTVratio", f"{t.loc[j].tv_tok/dry.tv_tok:.0f}")
        out.num("isoDryTV", f3(dry.tv_tok)); out.num("isoRepTV", f3(t.loc[j].tv_tok))
        out.num("isoDryNLL", f"{dry.base_nll:.2f}"); out.num("isoRepNLL", f"{t.loc[j].base_nll:.2f}")
        out.num("baseNLL", f"{b.base_nll:.2f}")
    except KeyError:
        pass
    return t


# --------------------------------------------------------------------------- #
#  3. contrastive decoding grid                                                #
# --------------------------------------------------------------------------- #
def tab_cd(d, out: Out, models=PRIMARY):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.tag == "sweep")]
    te, de = x[x.split == "test"], x[x.split == "dev"]
    t = sweep_table(te, models, LOOP_COLS)
    td = macro(de, models, ["ser4", "ser8"])
    if not (t.family == "cd").any():
        return
    b, bd = t.loc["none"], td.loc["none"]
    rows = []

    def row(name, lab):
        r = t.loc[lab]
        rows.append(f"{name} & {f3(td.loc[lab].ser4)} & {f3(r.ser4)} & {100*(1-r.ser4/b.ser4):+.0f} & "
                    f"{f3(r.ser8)} & {f3(r.d4)} & {r.base_nll:.2f} \\\\")

    row("No intervention ($T{=}1$)", "none")
    rows.append("\\midrule")
    q = t[t.family == "cd"].sort_values(["alpha", "strength"], ascending=[False, True])
    best = td.loc[q.index].ser4.idxmin()
    for lab, r in q.iterrows():
        nmx = f"CD, $\\alpha{{=}}{r.alpha:g}$, $\\beta{{=}}{r.strength:g}$"
        if lab == best:
            nmx = "\\textbf{" + nmx + "} (dev-selected)"
        row(nmx, lab)
    rows.append("\\midrule")
    for lab, nmx in [("temp[0.7]", "Temperature 0.7"), ("top_p[0.9]", "Top-$p$ 0.9"),
                     ("min_p[0.1]", "Min-$p$ 0.1"), ("typical[0.9]", "Typical 0.9"),
                     ("eta[0.0003]", "$\\eta$-sampling"),
                     ("temp 0.7 + top-p 0.9", "Temperature 0.7 + top-$p$ 0.9")]:
        if lab in t.index:
            row(nmx, lab)
    rows.append("\\midrule")
    row("DRY", "DRY")
    if "DRY + temp 0.7 + top-p 0.9" in t.index:
        row("DRY + temperature 0.7 + top-$p$ 0.9", "DRY + temp 0.7 + top-p 0.9")
    if "DRY + CD" in t.index and "DRY + CD" in td.index:
        row("DRY + CD ($\\alpha{=}0.01$, $\\beta{=}1$)", "DRY + CD")
        out.num("cdDryStackRed", f"{100*(1-t.loc['DRY + CD'].ser4/b.ser4):.0f}")
    assert best.startswith("cd["), best      # the tuned setting must be contrastive decoding alone
    cap = ("\\textbf{Contrastive decoding, retuned.} Six $(\\alpha,\\beta)$ settings with a strictly smaller "
           "amateur (Qwen2.5-0.5B for Qwen models, Llama-3.2-1B for Llama), selected on the dev split. "
           "With a strict plausibility mask ($\\alpha{=}0.1$) CD raises the loop rate relative to ancestral "
           "sampling, as the entropy-reducing samplers below it do; with a permissive mask and a strong "
           "contrast it lowers it. NLL (per-token negative log-likelihood of the output under the expert) "
           "shows how much each one sharpens the distribution. Red.: reduction of test SER@4 (\\%; negative "
           "values are increases). Macro-average over "
           + ", ".join(MODEL_NAMES[m] for m in models) + ".")
    hdr = ("Method & SER@4 (dev) & SER@4 (test) & Red.\\,\\% & SER@8 & D-4 & NLL \\\\")
    out.table("tab_cd", tabular(hdr, rows, "@{}lcccccc@{}", cap, "tab:cd", pos="h"))
    r = t.loc[best]
    out.num("cdBestRed", f"{100*(1-r.ser4/b.ser4):+.0f}".replace("+", "").replace("-", "$-$"))


# --------------------------------------------------------------------------- #
#  4. penalty shape: how suppression depends on loop length                    #
# --------------------------------------------------------------------------- #
def fig_shape(d, out: Out, models=PRIMARY):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")]
    t = macro(x, models, LOOP_COLS)
    if "none" not in t.index:
        return
    b = t.loc["none"]
    series = [("DRY", "dry", "DRY (exponential, $\\lambda{=}0.8$)"),
              ("dry[const,m=4.0,b=1.75,L=2,default,full]", "const", "Constant penalty ($\\lambda{=}4$)"),
              ("dry[linear,m=1.6,b=1.75,L=2,default,full]", "freq", "Linear growth ($\\lambda{=}1.6$)"),
              ("rep[1.15,full]", "rep", "Repetition penalty 1.15")]
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    xs = [4, 8, 16]
    ends = []
    for lab, fam, name in series:
        if lab not in t.index:
            continue
        r = t.loc[lab]
        ys = [100 * (1 - r[f"ser{k}"] / b[f"ser{k}"]) for k in xs]
        st = FAM_STYLE[fam]
        ax.plot(range(3), ys, color=st["color"], marker=st["marker"], markeredgecolor="white",
                markeredgewidth=0.6, label=name)
        ends.append((ys[-1], st["color"]))
    last = None
    for y, _ in sorted(ends):                      # stagger end labels that would collide
        yy = y if last is None or y - last >= 3.2 else last + 3.2
        ax.annotate(f"{y:.0f}%", (2, yy), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7, color=MUTED)
        last = yy
    ax.set_xticks(range(3))
    ax.set_xticklabels(["SER@4", "SER@8", "SER@16"])
    ax.set_xlim(-0.15, 2.45)
    ax.set_ylabel("Relative reduction (%)")
    ax.set_xlabel("Minimum repeated-span length counted")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 1.32), ncol=1)
    savefig(fig, out, "fig_shape")


# --------------------------------------------------------------------------- #
#  5. regimes, stacks, seeds, families                                         #
# --------------------------------------------------------------------------- #
def tab_regimes(d, out: Out, models=PRIMARY):
    labs = ["none", "DRY", "dry[exp,m=3.2,b=1.75,L=2,default,full]", "rep[1.15,full]",
            "freq[0.5,full]", "n-gram block n=4 (gen-only)", "cd[a=0.1,b=0.5]"]
    regs = [("A", "$T{=}1$"), ("B", "$T{=}0.7$, top-$p{=}0.9$"), ("C", "$T{=}0.3$"), ("G", "greedy")]
    tabs = {}
    for rg, _ in regs:
        x = d[(d.task == "loop") & (d.regime == rg) & (d.split == "test")]
        if rg == "A":
            x = x[x.tag == "sweep"].replace({"label": {"ngram[n=4,none,gen]": "n-gram block n=4 (gen-only)"}})
        if x.empty:
            return
        tabs[rg] = macro(x, models, LOOP_COLS)
        if "none" not in tabs[rg].index:
            return
    rows = []
    for lab in labs:
        cells = []
        for rg, _ in regs:
            t = tabs[rg]
            if lab in t.index:
                r = t.loc[lab]
                cells += [f3(r.ser4), f3(r.ser8), pct(r.has_loop)]
            else:
                cells += ["--"] * 3
        name = nm(lab)
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
    h1 = " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for _, n in regs) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(regs)))
    h2 = "Method & " + " & ".join(["S@4 & S@8 & Loop\\,\\%"] * len(regs)) + " \\\\"
    cap = ("\\textbf{Decoding regimes.} SER@4, SER@8 and the share of generations that contain a degenerate "
           "periodic loop (a block repeated at least three times in a row, $\\geq$12 tokens), macro-averaged "
           "over " + ", ".join(MODEL_NAMES[m] for m in models) + ". Lower temperatures loop more; the "
           "ordering of methods is stable.")
    out.table("tab_regimes", tabular([h1, rules, h2], rows, "@{}l" + "ccc" * len(regs) + "@{}", cap,
                                     "tab:regimes", size="\\scriptsize", pos="h", fit=True))
    for rg, tag in (("B", "B"), ("G", "G")):
        t = tabs[rg]
        if "DRY" in t.index:
            out.num(f"dryRedFour{tag}", f"{100*(1-t.loc['DRY'].ser4/t.loc['none'].ser4):.0f}")
            out.num(f"dryRedEight{tag}", f"{100*(1-t.loc['DRY'].ser8/t.loc['none'].ser8):.0f}")
            out.num(f"baseLoop{tag}", pct(t.loc["none"].has_loop))
            out.num(f"dryLoop{tag}", pct(t.loc["DRY"].has_loop))


def tab_stack(d, out: Out, models=PRIMARY):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")]
    t = macro(x, models, LOOP_COLS)
    pairs = [("none", "DRY", "Ancestral sampling ($T{=}1$)"),
             ("temp[0.7]", "DRY + temp 0.7", "Temperature 0.7"),
             ("top_p[0.9]", "DRY + top-p 0.9", "Top-$p$ 0.9"),
             ("temp 0.7 + top-p 0.9", "DRY + temp 0.7 + top-p 0.9", "Temperature 0.7 + top-$p$ 0.9"),
             ("min_p[0.1]", "DRY + min-p 0.1", "Min-$p$ 0.1"),
             ("rep[1.05,full]", "DRY + rep 1.05", "Repetition penalty 1.05")]
    rows = []
    for a, b_, name in pairs:
        if a not in t.index or b_ not in t.index:
            continue
        ra, rb = t.loc[a], t.loc[b_]
        rows.append(f"{name} & {f3(ra.ser4)} & {f3(rb.ser4)} & {100*(1-rb.ser4/ra.ser4):.0f} & "
                    f"{f3(ra.ser8)} & {f3(rb.ser8)} & {100*(1-rb.ser8/ra.ser8):.0f} & {f3(ra.d4)} & {f3(rb.d4)} \\\\")
    if not rows:
        return
    h1 = (" & \\multicolumn{3}{c}{SER@4} & \\multicolumn{3}{c}{SER@8} & \\multicolumn{2}{c}{D-4} \\\\"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-9}")
    h2 = "Base sampler & alone & + DRY & Red.\\,\\% & alone & + DRY & Red.\\,\\% & alone & + DRY \\\\"
    cap = ("\\textbf{Composability.} DRY added to common sampler configurations (macro-average over "
           + ", ".join(MODEL_NAMES[m] for m in models) + ", regime~A prompts, test split). DRY lowers the loop "
           "rate of every configuration it is added to.")
    out.table("tab_stack", tabular([h1, h2], rows, "@{}lcccccccc@{}", cap, "tab:composability", pos="h"))


def tab_seeds(d, out: Out, models=PRIMARY):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")
          & d.model.isin(models) & d.label.isin(["none", "DRY"])]
    if x.empty:
        return
    pm = x.groupby(["label", "seed", "model"]).ser4.mean().groupby(["label", "seed"]).mean().unstack("seed")
    rows = []
    for lab in ("none", "DRY"):
        v = pm.loc[lab]
        rows.append(f"{nm(lab)} & " + " & ".join(f3(a) for a in v.values)
                    + f" & {f3(v.mean())} $\\pm$ {f3(v.std(ddof=1))} \\\\")
    hdr = "& " + " & ".join(f"Seed {s}" for s in pm.columns) + " & Mean $\\pm$ SD \\\\"
    out.table("tab_seeds", tabular(hdr, rows, "@{}l" + "c" * len(pm.columns) + "|c@{}",
              "SER@4 per random seed (regime~A, test split, macro-averaged over the three primary models).",
              "tab:seeds", pos="h"))


FAMILIES = OrderedDict([
    ("synthetic_planted_loop", "Planted loop"), ("stress_dialogue", "Stress dialogue"),
    ("long_chat", "Long chat"), ("creative_continuation", "Creative"),
    ("prompt_paraphrase_variants", "Paraphrase"), ("structured_formatting", "Structured"),
    ("necessary_repetition", "Necessary rep."), ("exact_copy_quote", "Exact copy"),
    ("low_loop_control", "Low-loop control")])


def tab_families(d, out: Out, models=PRIMARY):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")
          & d.model.isin(models)]
    labs = ["none", "DRY", "DRY, no breakers", "DRY (gen-only)", "rep[1.15,full]",
            "n-gram block n=4 (gen-only)", "placebo"]
    names = dict(L)
    pm = x[x.label.isin(labs)].groupby(["label", "family", "model"]).ser4.mean() \
        .groupby(["label", "family"]).mean().unstack("family")
    rows = []
    for lab in labs:
        if lab not in pm.index:
            continue
        rows.append(f"{names.get(lab, lab)} & " + " & ".join(f3(pm.loc[lab, f]) for f in FAMILIES) + " \\\\")
    hdr = "Method & " + " & ".join(f"\\rotatebox{{60}}{{{v}}}" for v in FAMILIES.values()) + " \\\\"
    cap = ("SER@4 by prompt family (regime~A, test split, macro-averaged over the three primary models). "
           "On the copy and necessary-repetition families a high SER@4 is the \\emph{correct} behaviour, "
           "so a reduction there is a cost, not a benefit.")
    out.table("tab_families", tabular(hdr, rows, "@{}l" + "c" * len(FAMILIES) + "@{}", cap, "tab:families",
                                      size="\\scriptsize", pos="h", fit=True))


# --------------------------------------------------------------------------- #
#  6. capability and necessary repetition                                      #
# --------------------------------------------------------------------------- #
STRUCT_FAMS = OrderedDict([("json_from_table", "JSON"), ("table_from_json", "Table"),
                           ("log_reformat", "Logs"), ("times_table", "Times"), ("count", "Count"),
                           ("copy", "Copy"), ("refrain", "Refrain"), ("entity", "Entity")])


def cap_table(d: pd.DataFrame, regime="G", tags=("cap", "bigcap")) -> pd.DataFrame:
    """
    One row per (model, label): GSM8K / MMLU / MMLU-CoT accuracy, mean necessary-
    repetition score and its per-family scores. Only complete cells are kept.
    """
    # the same cell can exist under two tags (e.g. a factorial cell that is also a core row)
    x = d[(d.regime == regime) & d.tag.isin(tags)].drop_duplicates(["model", "task", "label", "seed", "item_id"])
    out = {}
    for task, col, name in (("gsm8k", "correct", "gsm8k"), ("mmlu5", "correct", "mmlu"),
                            ("mmlu_cot", "correct", "mmlu_cot"), ("struct", "score", "struct")):
        y = x[x.task == task]
        if y.empty:
            continue
        g = y.groupby(["model", "label"])
        n = g.size()
        full = n.groupby("model").transform("max")
        v = g[col].mean()[n == full]
        out[name] = v
        if task == "struct":
            pf = y.groupby(["model", "label", "family"]).score.mean().unstack("family")
            for f in STRUCT_FAMS:
                if f in pf.columns:
                    out["st_" + f] = pf[f][n == full]
            out["struct_perfect"] = g["perfect"].mean()[n == full]
        out["n_" + name] = n[n == full]
        if "steps" in y.columns and task == "gsm8k":
            sm = g[["tv_sum", "act_steps", "steps"]].sum()
            out["cap_tv"] = (sm.tv_sum / sm.steps)[n == full]
    return pd.DataFrame(out)


def loop_row(d, model, label, regime="A"):
    tag = "sweep" if regime == "A" else "core"
    x = d[(d.task == "loop") & (d.regime == regime) & (d.split == "test") & (d.model == model)
          & (d.label == label)]
    if x.empty:
        return None
    r = x[["ser4", "ser8", "ser16", "has_loop", "d4"]].mean()
    r["tv_tok"] = x.tv_sum.sum() / x.steps.sum()
    return r


# the nearest-neighbour grid: (display name, [candidate labels], shape, breakers, scope)
ABLATION = [
    ("No intervention", ["none"], "--", "--", "--"),
    ("No-repeat 4-gram (Transformers)", ["n-gram block n=4 (prompt+gen)", "ngram[n=4,none,full]"], "hard", "no", "P+G"),
    ("\\quad generation-only scope", ["n-gram block n=4 (gen-only)", "ngram[n=4,none,gen]"], "hard", "no", "G"),
    ("\\quad + breakers", ["n-gram block n=4 + breakers", "ngram[n=4,default,full]"], "hard", "yes", "P+G"),
    ("\\quad + breakers, generation-only", ["n-gram block n=4 + breakers (gen-only)", "ngram[n=4,default,gen]"], "hard", "yes", "G"),
    ("Soft fixed-$n$ ($n{=}4$, $\\lambda{=}4$)", ["dry[const,m=4.0,b=1.75,L=3,none,full]"], "const.", "no", "P+G"),
    ("\\quad + breakers", ["dry[const,m=4.0,b=1.75,L=3,default,full]"], "const.", "yes", "P+G"),
    ("Linear growth ($\\lambda{=}0.8$)", ["dry[linear,m=0.8,b=1.75,L=2,default,full]"], "linear", "yes", "P+G"),
    ("DRY without breakers", ["DRY, no breakers", "dry[exp,m=0.8,b=1.75,L=2,none,full]"], "exp.", "no", "P+G"),
    ("\\textbf{DRY}", ["DRY"], "exp.", "yes", "P+G"),
    ("DRY, generation-only scope", ["DRY (gen-only)", "dry[exp,m=0.8,b=1.75,L=2,default,gen]"], "exp.", "yes", "G"),
]


def tab_ablation(d, out: Out, models=("q7b", "l3b")):
    ct = cap_table(d)
    for model in models:
        if ct.empty or model not in ct.index.get_level_values(0) or (model, "none") not in ct.index:
            continue
        rows = []
        for name, labs, shape, brk, scope in ABLATION:
            lab = next((l for l in labs if loop_row(d, model, l) is not None), None)
            cl = next((l for l in labs if (model, l) in ct.index), None)
            if lab is None:
                continue
            lr, b = loop_row(d, model, lab), loop_row(d, model, "none")
            cells = [shape, brk, scope,
                     "--" if name.startswith("No interv") else f"{100*(1-lr.ser4/b.ser4):.0f}",
                     "--" if name.startswith("No interv") else f"{100*(1-lr.ser8/b.ser8):.0f}",
                     "--" if name.startswith("No interv") else f3(lr.tv_tok)]
            if cl is not None:
                c = ct.loc[(model, cl)]
                cells += [pct(c.get("gsm8k")), pct(c.get("mmlu_cot")), pct(c.get("struct")),
                          pct(c.get("st_json_from_table")), pct(c.get("st_copy"))]
            else:
                cells += ["--"] * 5
            rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
            if name.startswith("No interv") or "breakers, generation-only" in name or "Linear" in name:
                rows.append("\\midrule")
        h1 = (" & \\multicolumn{3}{c}{Design} & \\multicolumn{3}{c}{Loop suite (sampling)} & "
              "\\multicolumn{5}{c}{Greedy task accuracy (\\%)} \\\\"
              "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-12}")
        h2 = ("Control & $\\phi$ & $B$ & scope & S@4\\,red. & S@8\\,red. & TV & GSM8K & MMLU-CoT & "
              "Nec.\\,rep. & JSON & Copy \\\\")
        cap = (f"\\textbf{{Nearest-neighbour ablation on {MODEL_NAMES[model]}.}} Each block changes one design "
               "choice of Table~\\ref{tab:family}. S@4/S@8 red.: relative reduction of SER@4/SER@8 on the loop "
               "suite (regime~A); TV: distortion per step. Nec.\\,rep.: mean score on the eight "
               "necessary-repetition families; JSON and Copy are two of them.")
        out.table(f"tab_ablation_{model.replace('.', '')}",
                  tabular([h1, h2], rows, "@{}llllcccccccc@{}",
                          cap, f"tab:ablation-{model.replace('.', '')}", size="\\scriptsize",
                          pos="t" if model == models[0] else "h", fit=True))


def tab_scope(d, out: Out, models=("q1.5b", "l3b", "q7b", "q14b", "l70b", "oss120b")):
    ct = cap_table(d)
    if ct.empty:
        return
    ms = [m for m in models if (m, "none") in ct.index]
    if not ms:
        return
    rows = []

    def add(name, cands):
        cells = []
        for m in ms:
            cl = next((l for l in cands if (m, l) in ct.index), None)
            if cl is None:
                cells += ["--", "--"]
            else:
                c = ct.loc[(m, cl)]
                cells += [pct(c.get("gsm8k")), pct(c.get("struct"))]
        rows.append(f"{name} & " + " & ".join(cells) + " \\\\")

    add("No intervention", ["none"])
    rows.append("\\midrule")
    for n in (3, 4, 6, 8, 12):
        add(f"No-repeat {n}-gram, prompt + generation",
            [f"ngram[n={n},none,full]"] + (["n-gram block n=4 (prompt+gen)"] if n == 4 else []))
        add(f"No-repeat {n}-gram, generation only",
            [f"ngram[n={n},none,gen]"] + (["n-gram block n=4 (gen-only)"] if n == 4 else []))
    rows.append("\\midrule")
    add("DRY, prompt + generation", ["DRY"])
    add("DRY, generation only", ["DRY (gen-only)"])
    h1 = " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{MODEL_NAMES[m]}}}" for m in ms) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(ms)))
    h2 = "Control & " + " & ".join(["GSM8K & N.R."] * len(ms)) + " \\\\"
    cap = ("\\textbf{Does the capability loss of $n$-gram blocking come from the prompt?} Greedy GSM8K "
           "accuracy and mean necessary-repetition score (N.R.), in \\%, with blocking applied to the "
           "whole context (the Transformers behaviour used in the submission) and to generated tokens only.")
    out.table("tab_scope", tabular([h1, rules, h2], rows, "@{}l" + "cc" * len(ms) + "@{}", cap, "tab:scope",
                                   size="\\scriptsize", pos="t", fit=True))
    for m, tag in (("q7b", "Seven"), ("l70b", "Seventy")):
        if (m, "none") in ct.index:
            g = lambda l: ct.loc[(m, l)].gsm8k if (m, l) in ct.index else float("nan")  # noqa: E731
            out.num(f"gsmNone{tag}", pct(g("none")))
            out.num(f"gsmDry{tag}", pct(g("DRY")))
            out.num(f"gsmNgFull{tag}", pct(g("n-gram block n=4 (prompt+gen)")))
            out.num(f"gsmNgGen{tag}", pct(g("n-gram block n=4 (gen-only)")))


CAP_ROWS = ["none", "DRY", "DRY (gen-only)", "dry[exp,m=1.6,b=1.75,L=2,default,full]",
            "dry[exp,m=0.8,b=1.75,L=2,math,full]", "rep[1.05,full]", "rep[1.1,full]", "rep[1.2,full]",
            "pres[0.5,full]", "freq[0.25,full]", "freq[0.5,full]",
            "n-gram block n=4 (prompt+gen)", "n-gram block n=4 (gen-only)", "ngram[n=8,none,gen]"]


def tab_capability(d, out: Out, models=("q1.5b", "l3b", "q7b", "q14b", "l70b", "oss120b")):
    ct = cap_table(d)
    if ct.empty:
        return
    ms = [m for m in models if (m, "none") in ct.index]
    names = {**L, "dry[exp,m=0.8,b=1.75,L=2,math,full]": "DRY, math breakers",
             "ngram[n=8,none,gen]": "No-repeat 8-gram (gen.\\ only)"}
    for col, tname, title in (("gsm8k", "tab_gsm8k", "GSM8K accuracy (\\%, zero-shot chain of thought, greedy)"),
                              ("mmlu_cot", "tab_mmlucot", "MMLU accuracy (\\%, zero-shot chain of thought, greedy)"),
                              ("mmlu", "tab_mmlu", "MMLU accuracy (\\%, five-shot, answer only, greedy)"),
                              ("struct", "tab_structmean", "Necessary-repetition suite, mean score (\\%, greedy)")):
        if col not in ct.columns:
            continue
        cms = ms
        if col == "mmlu":
            # answer-only format: a model that does not state a letter within the token limit
            # without intervention (a reasoning model) cannot be scored this way
            y = d[(d.task == "mmlu5") & (d.regime == "G") & (d.label == "none")]
            pr = y.groupby("model").parsed.mean()
            cms = [m for m in ms if pr.get(m, 0) >= 0.5]
            dropped = [MODEL_NAMES[m] for m in ms if m not in cms]
            if dropped:
                title += ("; an answer counts only if a letter is stated within 16 tokens; "
                          + ", ".join(dropped) + " is omitted because it opens with its reasoning channel "
                          "and states no letter within that limit")
        rows = []
        for lab in CAP_ROWS:
            cells = [pct(ct.loc[(m, lab)][col]) if (m, lab) in ct.index else "--" for m in cms]
            if all(c == "--" for c in cells):
                continue
            rows.append(f"{names.get(lab, lab)} & " + " & ".join(cells) + " \\\\")
            if lab in ("none", "dry[exp,m=0.8,b=1.75,L=2,math,full]", "freq[0.5,full]"):
                rows.append("\\midrule")
        hdr = "Method & " + " & ".join(MODEL_NAMES[m].replace("-Instruct", "") for m in cms) + " \\\\"
        out.table(tname, tabular(hdr, rows, "@{}l" + "c" * len(cms) + "@{}", title + ".",
                                 "tab:" + tname[4:], size="\\scriptsize", pos="h"))


def tab_struct(d, out: Out, models=("q7b", "l3b", "l70b")):
    ct = cap_table(d)
    if ct.empty or "struct" not in ct.columns:
        return
    labs = ["none", "DRY", "DRY, no breakers", "DRY (gen-only)", "dry[exp,m=0.8,b=1.75,L=2,structure,full]",
            "rep[1.1,full]", "rep[1.2,full]", "freq[0.5,full]", "n-gram block n=4 (prompt+gen)",
            "n-gram block n=4 (gen-only)", "n-gram block n=4 + breakers (gen-only)"]
    names = {**L, "dry[exp,m=0.8,b=1.75,L=2,structure,full]": "DRY, structure breakers"}
    for m in models:
        if (m, "none") not in ct.index:
            continue
        rows = []
        for lab in labs:
            if (m, lab) not in ct.index:
                continue
            c = ct.loc[(m, lab)]
            rows.append(f"{names.get(lab, lab)} & " + " & ".join(pct(c.get("st_" + f), 0) for f in STRUCT_FAMS)
                        + f" & {pct(c.struct)} \\\\")
            if lab in ("none", "dry[exp,m=0.8,b=1.75,L=2,structure,full]", "freq[0.5,full]"):
                rows.append("\\midrule")
        hdr = "Method & " + " & ".join(STRUCT_FAMS.values()) + " & Mean \\\\"
        out.table(f"tab_struct_{m.replace('.', '')}",
                  tabular(hdr, rows, "@{}l" + "c" * len(STRUCT_FAMS) + "c@{}",
                          f"Necessary-repetition suite on {MODEL_NAMES[m]} (greedy): score per family, in \\%.",
                          f"tab:struct-{m.replace('.', '')}", size="\\scriptsize", pos="h", fit=True))


def attack_rates(d, model, regime="G"):
    """label -> share of planted-loop generations that contain a degenerate loop.
    regime="pool" pools greedy and sampled generations (labels present in both)."""
    if regime == "pool":
        a, g = attack_rates(d, model, "A"), attack_rates(d, model, "G")
        if a is None or g is None:
            return a if g is None else g
        both = a.index.intersection(g.index)
        return (3 * a[both] + g[both]) / 4          # 3 sampled seeds, 1 greedy run per prompt
    x = d[(d.task == "attack") & (d.regime == regime) & (d.model == model)]
    if x.empty:
        return None
    x = x.replace({"label": {"ngram[n=4,none,gen]": "n-gram block n=4 (gen-only)",
                             "ngram[n=4,none,full]": "n-gram block n=4 (prompt+gen)",
                             "dry[exp,m=0.8,b=1.75,L=2,default,full]": "DRY"}})
    return x.groupby("label").has_loop.mean()


def frontier_points(d, ct, model, col, atk_regime="G"):
    """family -> [(loops eliminated %, accuracy %, strength)] along the strength sweep."""
    ar = attack_rates(d, model, atk_regime)
    if ar is None or "none" not in ar.index or (model, "none") not in ct.index or col not in ct.columns:
        return None
    x_all = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")]
    if not (x_all.model == model).any():      # model has no strength sweep: no frontier
        return None
    t = sweep_table(x_all, [model], ["ser8"])
    if t.empty or "family" not in t.columns:
        return None
    curves = family_curves(t)
    out = OrderedDict()
    for fam, labs in curves.items():
        pts = []
        for l in labs:
            if (model, l) not in ct.index or l not in ar.index:
                continue
            v = ct.loc[(model, l)].get(col)
            if v is None or np.isnan(v):
                continue
            pts.append((100 * (1 - ar[l] / ar["none"]), 100 * v, t.loc[l].strength))
        if pts:
            out[fam] = pts
    return out


FRONTIER_ROWS = [("gsm8k", "G", "pool", "GSM8K (%)\ngreedy"),
                 ("gsm8k", "B", "pool", "GSM8K (%)\n$T{=}0.7$"),
                 ("struct", "G", "pool", "Nec. rep. (%)\ngreedy")]


def fig_frontier(d, out: Out, models=("q1.5b", "l3b", "q7b")):
    cts = {rg: cap_table(d, regime=rg) for rg in ("G", "B", "A")}
    if cts["G"].empty:
        return
    ms = [m for m in models if frontier_points(d, cts["G"], m, "gsm8k", "pool")]
    if not ms:
        return
    rows = []
    for col, rg, arg, ylab in FRONTIER_ROWS:
        ct = cts[rg]
        if ct.empty or col not in ct.columns:
            if rg == "B" and not cts["A"].empty and col in cts["A"].columns:
                rows.append((col, "A", arg, ylab.replace("0.7", "1")))
            continue
        if any(frontier_points(d, ct, m, col, arg) for m in ms):
            rows.append((col, rg, arg, ylab))
    plt = setup_mpl()
    fig, axes = plt.subplots(len(rows), len(ms), figsize=(2.1 * len(ms) + 0.6, 0.97 * len(rows) + 0.5),
                             squeeze=False, gridspec_kw=dict(wspace=0.12, hspace=0.20))
    for j, m in enumerate(ms):
        for i, (col, rg, arg, ylab) in enumerate(rows):
            ax = axes[i, j]
            ct = cts[rg]
            pts = frontier_points(d, ct, m, col, arg) or {}
            if (m, "none") in ct.index:
                base = ct.loc[(m, "none")].get(col)
                if base is not None and not np.isnan(base):
                    ax.axhline(100 * base, color=MUTED, linewidth=0.6, zorder=1)
            for fam, pp in pts.items():
                st = FAM_STYLE[fam]
                pp = sorted(pp, key=lambda q: q[2], reverse=(fam == "ngram"))
                ax.plot([q[0] for q in pp], [q[1] for q in pp], color=st["color"], marker=st["marker"],
                        markeredgecolor="white", markeredgewidth=0.6, label=st["name"], zorder=3,
                        lw=1.8 if fam == "dry" else 1.1, markersize=4)
            if i == 0:
                ax.set_title(MODEL_NAMES[m])
            if i < len(rows) - 1:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(ylab, fontsize=7, linespacing=1.0)
            else:
                ax.set_yticklabels([])
            ax.set_xlim(-8, 106)
            ax.set_ylim(0, 102)
    fig.supxlabel("Planted loops eliminated (%)", fontsize=9, y=0.02)
    hs, ls = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ls:
                hs.append(h); ls.append(l)
    order = [n["name"] for n in FAM_STYLE.values()]
    pairs = sorted(zip(hs, ls), key=lambda t: order.index(t[1]))
    fig.legend([p[0] for p in pairs], [p[1] for p in pairs], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.0 + 0.16 / len(rows) * 1.6), columnspacing=1.2, handletextpad=0.4)
    savefig(fig, out, "fig_frontier")
    # numbers for the text: best accuracy among settings that eliminate >= 60% of planted loops
    for m, mt in MODEL_TAG.items():
        for col, rg, ctag in (("gsm8k", "G", "Gsm"), ("gsm8k", "B", "GsmB"), ("struct", "G", "Nr")):
            ct = cts[rg]
            if ct.empty or col not in ct.columns:
                continue
            pts = frontier_points(d, ct, m, col, "pool")
            if not pts:
                continue
            for fam, ftag in (("dry", "Dry"), ("rep", "Rep"), ("ngram", "Ngram"), ("freq", "Freq"),
                              ("const", "Const"), ("pres", "Pres")):
                ok = [q for q in pts.get(fam, []) if q[0] >= 60]
                if ok:
                    best = max(ok, key=lambda q: q[1])
                    out.num(f"front{ctag}{ftag}Acc{mt}", f"{best[1]:.1f}")
                    out.num(f"front{ctag}{ftag}Elim{mt}", f"{best[0]:.0f}")
                    out.num(f"front{ctag}{ftag}Str{mt}", f"{best[2]:g}")
                mx = max((q[0] for q in pts.get(fam, [])), default=None)
                if mx is not None:
                    out.num(f"front{ctag}{ftag}MaxElim{mt}", f"{mx:.0f}")


BUILDERS_CAP = [tab_ablation, tab_scope, tab_capability, tab_struct, fig_frontier]


# --------------------------------------------------------------------------- #
#  7. planted loops, long-form, scale, breadth                                 #
# --------------------------------------------------------------------------- #
ATTACK_ROWS = ["none", "placebo", "DRY", "dry[exp,m=1.6,b=1.75,L=2,default,full]",
               "dry[exp,m=3.2,b=1.75,L=2,default,full]", "DRY, no breakers", "DRY (gen-only)",
               "rep[1.1,full]", "rep[1.15,full]", "rep[1.2,full]", "rep[1.3,full]",
               "pres[1.0,full]", "freq[0.5,full]", "cd[a=0.1,b=0.5]",
               "dry[const,m=4.0,b=1.75,L=3,default,full]",
               "n-gram block n=4 (gen-only)", "n-gram block n=4 + breakers (gen-only)"]


def tab_attack(d, out: Out, models=PRIMARY):
    tabs = {}
    for rg in ("A", "G"):
        x = d[(d.task == "attack") & (d.regime == rg)]
        if x.empty:
            return
        tabs[rg] = macro(x, models, LOOP_COLS)
        if "none" not in tabs[rg].index:
            return
    rows = []
    for lab in ATTACK_ROWS:
        cells = []
        for rg in ("A", "G"):
            t = tabs[rg]
            if lab not in t.index:
                cells += ["--"] * 4
                continue
            r = t.loc[lab]
            cells += [pct(r.has_loop), pct(r.stuck), f3(r.ser8), f"{r.base_nll:.2f}"]
        rows.append(f"{nm(lab)} & " + " & ".join(cells) + " \\\\")
        if lab in ("placebo", "DRY (gen-only)", "cd[a=0.1,b=0.5]"):
            rows.append("\\midrule")
    h1 = (" & \\multicolumn{4}{c}{Sampling ($T{=}1$)} & \\multicolumn{4}{c}{Greedy} \\\\"
          "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}")
    h2 = "Method & Loop\\,\\% & Stuck\\,\\% & SER@8 & NLL & Loop\\,\\% & Stuck\\,\\% & SER@8 & NLL \\\\"
    cap = ("\\textbf{Planted loops.} 40 prompts that start or request a verbatim loop, 512 new tokens, "
           "macro-averaged over " + ", ".join(MODEL_NAMES[m] for m in models) + ". Loop: share of "
           "generations containing a degenerate loop (a block repeated $\\geq$3 times in a row); Stuck: "
           "share still looping when the length limit is reached. Neither metric uses suffix matching.")
    out.table("tab_attack", tabular([h1, h2], rows, "@{}lcccccccc@{}", cap, "tab:attack",
                                    size="\\scriptsize", pos="h", fit=True))
    for rg, tag in (("A", "A"), ("G", "G")):
        t = tabs[rg]
        out.num(f"atkBase{tag}", pct(t.loc["none"].has_loop, 0))
        for lab, nmx in (("DRY", "Dry"), ("dry[exp,m=1.6,b=1.75,L=2,default,full]", "DryStrong"),
                         ("rep[1.15,full]", "Rep"), ("rep[1.2,full]", "RepStrong")):
            if lab in t.index:
                out.num(f"atk{nmx}{tag}", pct(t.loc[lab].has_loop, 0))


def tab_longform(d, out: Out, models=("q1.5b", "l3b", "q7b", "q14b", "l70b")):
    x = d[(d.task == "longform")]
    if x.empty:
        return
    ms = [m for m in models if m in set(x.model)]
    labs = ["none", "placebo", "DRY", "dry[exp,m=1.6,b=1.75,L=2,default,full]", "DRY (gen-only)",
            "dry[const,m=4.0,b=1.75,L=3,default,full]", "rep[1.1,full]", "rep[1.15,full]",
            "rep[1.2,full]", "freq[0.25,full]", "freq[0.5,full]", "pres[1.0,full]",
            "n-gram block n=4 (gen-only)", "ngram[n=8,none,gen]",
            "dry[exp,m=0.8,b=1.75,L=4,default,full]", "dry[exp,m=0.8,b=1.75,L=4,default,gen]",
            "dry[exp,m=0.8,b=1.75,L=7,default,full]", "dry[linear,m=1.0,b=1.75,L=3,default,full]"]
    for rg, rname in (("B", "$T{=}0.7$, top-$p{=}0.9$"), ("G", "greedy"), ("A", "$T{=}1$")):
        y = x[(x.regime == rg) & x.model.isin(ms)].drop_duplicates(["model", "label", "seed", "item_id"])
        if y.empty:
            continue
        have_ = [l for l in labs if all(((y.model == m) & (y.label == l)).any() for m in PRIMARY if m in ms)]
        prim = y[y.model.isin(PRIMARY) & y.label.isin(have_)]
        if not prim.empty:
            cnt = prim.groupby(["seed", "item_id"]).size()
            common = set(cnt[cnt == len(have_) * prim.model.nunique()].index)
            keep = y.model.isin(PRIMARY) & pd.Series(list(zip(y.seed, y.item_id)), index=y.index).isin(common)
            y = y[keep | ~y.model.isin(PRIMARY)]
        cm = cell_means(y, LOOP_COLS)
        rows = []
        for lab in labs:
            cells = []
            for m in ms:
                if (m, lab) in cm.index:
                    r = cm.loc[(m, lab)]
                    cells += [f3(r.ser8_gen), pct(r.has_loop, 0), f"{r.base_nll:.2f}"]
                else:
                    cells += ["--"] * 3
            if all(c == "--" for c in cells):      # method not run in this regime
                continue
            rows.append(f"{nm(lab)} & " + " & ".join(cells) + " \\\\")
        h1 = " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{MODEL_NAMES[m]}}}" for m in ms) + " \\\\"
        rules = "".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(ms)))
        h2 = "Method & " + " & ".join(["S@8 & Loop & NLL"] * len(ms)) + " \\\\"
        ns = sorted({int(cm.loc[(m, "none")].n) for m in ms if (m, "none") in cm.index})
        nstr = (f"{ns[0]} generations per cell" if len(ns) == 1 else
                "generations per cell: " + ", ".join(f"{MODEL_NAMES[m]} {int(cm.loc[(m, 'none')].n)}"
                                                     for m in ms if (m, "none") in cm.index))
        cap = (f"\\textbf{{Long-form generation}} ({rname}; 12 writing tasks, {nstr}, up to 2{{,}}048 new "
               "tokens). S@8: self-repetition rate SER@8 within the generation; Loop: \\% of generations "
               "with a degenerate loop; NLL: per-token negative log-likelihood under the unmodified model.")
        out.table(f"tab_longform_{rg}", tabular([h1, rules, h2], rows, "@{}l" + "ccc" * len(ms) + "@{}", cap,
                                                f"tab:longform-{rg}", size="\\scriptsize", pos="h", fit=True))


LF_ALL = ["none", "placebo", "DRY", "dry[exp,m=1.6,b=1.75,L=2,default,full]", "rep[1.1,full]", "rep[1.15,full]",
          "rep[1.2,full]", "freq[0.25,full]", "freq[0.5,full]", "n-gram block n=4 (gen-only)"]

BIG_ROWS = ["none", "DRY", "DRY (gen-only)",
            "rep[1.1,full]", "rep[1.2,full]", "freq[0.5,full]",
            "dry[const,m=4.0,b=1.75,L=3,default,full]", "n-gram block n=4 (prompt+gen)",
            "n-gram block n=4 (gen-only)", "ngram[n=8,none,gen]", "placebo"]


def tab_scale(d, out: Out, models=("q14b", "l70b", "oss120b")):
    ct = cap_table(d)
    ms = [m for m in models if not d[(d.model == m) & (d.task == "loop") & (d.regime == "A")].empty]
    if not ms:
        return
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test")]
    x = x.replace({"label": {"ngram[n=4,none,full]": "n-gram block n=4 (prompt+gen)",
                             "ngram[n=4,none,gen]": "n-gram block n=4 (gen-only)",
                             "ngram[n=4,default,gen]": "n-gram block n=4 + breakers (gen-only)",
                             "dry[exp,m=0.8,b=1.75,L=2,none,full]": "DRY, no breakers",
                             "dry[exp,m=0.8,b=1.75,L=2,default,gen]": "DRY (gen-only)"}})
    x = x.drop_duplicates(["model", "label", "seed", "item_id"])
    cm = cell_means(x[x.model.isin(ms)], LOOP_COLS)
    rows = []
    for lab in BIG_ROWS:
        cells = []
        for m in ms:
            if (m, lab) not in cm.index:
                cells += ["--"] * 5
                continue
            r, b = cm.loc[(m, lab)], cm.loc[(m, "none")]
            g = pct(ct.loc[(m, lab)].get("gsm8k")) if (not ct.empty and (m, lab) in ct.index) else "--"
            st = pct(ct.loc[(m, lab)].get("struct")) if (not ct.empty and (m, lab) in ct.index
                                                         and "struct" in ct.columns) else "--"
            cells += [f3(r.ser4), f3(r.ser8), "--" if lab == "none" else f3(r.tv_tok), g, st]
        rows.append(f"{nm(lab)} & " + " & ".join(cells) + " \\\\")
        if lab in ("none", "DRY (gen-only)", "freq[0.5,full]", "ngram[n=8,none,gen]"):
            rows.append("\\midrule")
    h1 = " & " + " & ".join(f"\\multicolumn{{5}}{{c}}{{{MODEL_NAMES[m]}}}" for m in ms) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{2+5*i}-{6+5*i}}}" for i in range(len(ms)))
    h2 = "Method & " + " & ".join(["S@4 & S@8 & TV & GSM & N.R."] * len(ms)) + " \\\\"
    cap = ("\\textbf{Larger models.} Loop suite (regime~A, test split, 3 seeds): SER@4, SER@8 and distortion "
           "per step; greedy GSM8K accuracy and mean necessary-repetition score (N.R.), in \\%.")
    out.table("tab_scale", tabular([h1, rules, h2], rows, "@{}l" + "ccccc" * len(ms) + "@{}", cap,
                                   "tab:scale", size="\\scriptsize", pos="t", star=False, fit=True))
    for m, tag in (("l70b", "Seventy"), ("oss120b", "Oss")):
        if (m, "DRY") in cm.index:
            r, b = cm.loc[(m, "DRY")], cm.loc[(m, "none")]
            out.num(f"bigRedFour{tag}", f"{100*(1-r.ser4/b.ser4):.0f}")
            out.num(f"bigRedEight{tag}", f"{100*(1-r.ser8/b.ser8):.0f}")
            out.num(f"bigBase{tag}", f3(b.ser4))


def tab_breadth(d, out: Out):
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test")]
    x = x.replace({"label": {"ngram[n=4,none,gen]": "n-gram block n=4 (gen-only)"}})
    x = x.drop_duplicates(["model", "label", "seed", "item_id"])
    ct = cap_table(d)
    ms = [m for m in MODEL_NAMES if m in set(x.model)]
    cm = cell_means(x, LOOP_COLS)
    rows = []
    full = 3 * x[x.model == "q7b"].item_id.nunique() if "q7b" in set(x.model) else 504
    red4, red8, steps, tvs = [], [], [], []
    gdrop, beats = [], []
    for m in ms:
        if (m, "none") not in cm.index or (m, "DRY") not in cm.index:
            continue
        b, r = cm.loc[(m, "none")], cm.loc[(m, "DRY")]
        if min(b.n, r.n) < 0.98 * full:      # unfinished run: never tabulate a partial cell
            out.note(f"breadth: {m} skipped (incomplete: {int(b.n)}/{int(r.n)} of {full})")
            continue
        red4.append(100 * (1 - r.ser4 / b.ser4)); red8.append(100 * (1 - r.ser8 / b.ser8))
        steps.append(r.act_pct); tvs.append(r.tv_tok)
        if not ct.empty and (m, "none") in ct.index and (m, "DRY") in ct.index:
            g0, g1 = ct.loc[(m, "none")].get("gsm8k"), ct.loc[(m, "DRY")].get("gsm8k")
            if g0 is not None and g1 is not None and not np.isnan(g0) and not np.isnan(g1):
                gdrop.append(100 * (g0 - g1))
                if (m, "rep[1.2,full]") in ct.index and not np.isnan(ct.loc[(m, "rep[1.2,full]")].get("gsm8k", np.nan)):
                    beats.append(g1 - ct.loc[(m, "rep[1.2,full]")].gsm8k)
        rp = cm.loc[(m, "rep[1.2,full]")] if (m, "rep[1.2,full]") in cm.index else None
        g = lambda l: (pct(ct.loc[(m, l)].get("gsm8k")) if (not ct.empty and (m, l) in ct.index) else "--")  # noqa: E731
        rows.append(f"{MODEL_NAMES[m]} & {f3(b.ser4)} & {f3(r.ser4)} & {100*(1-r.ser4/b.ser4):.0f} & "
                    f"{f3(b.ser8)} & {f3(r.ser8)} & {100*(1-r.ser8/b.ser8):.0f} & {r.act_pct:.0f} & "
                    f"{f3(r.tv_tok)} & {f3(rp.tv_tok) if rp is not None else '--'} & "
                    f"{g('none')} & {g('DRY')} & {g('rep[1.2,full]')} & {g('n-gram block n=4 (gen-only)')} \\\\")
    if not rows:
        return
    h1 = (" & \\multicolumn{3}{c}{SER@4} & \\multicolumn{3}{c}{SER@8} & & \\multicolumn{2}{c}{TV per step} & "
          "\\multicolumn{4}{c}{GSM8K (\\%, greedy)} \\\\"
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){9-10}\\cmidrule(lr){11-14}")
    h2 = ("Model & none & DRY & red. & none & DRY & red. & Steps\\,\\% & DRY & rep.\\,1.2 & none & DRY & "
          "rep.\\,1.2 & 4-gram \\\\")
    cap = ("\\textbf{Across model families.} DRY at its default setting on every model evaluated (loop suite, "
           "regime~A, test split, 3 seeds). Steps: \\% of decoding steps DRY changes. GSM8K columns compare "
           "no intervention, DRY, repetition penalty 1.2 and generation-only 4-gram blocking.")
    out.table("tab_breadth", tabular([h1, h2], rows, "@{}lccccccccccccc@{}", cap, "tab:breadth",
                                     size="\\scriptsize", pos="h", fit=True))
    out.num("nModels", str(len(rows)))
    out.num("brdRedFourMin", f"{min(red4):.0f}"); out.num("brdRedFourMax", f"{max(red4):.0f}")
    out.num("brdRedEightMin", f"{min(red8):.0f}"); out.num("brdRedEightMax", f"{max(red8):.0f}")
    out.num("brdStepsMin", f"{min(steps):.0f}"); out.num("brdStepsMax", f"{max(steps):.0f}")
    out.num("brdTvMax", f3(max(tvs)))
    if gdrop:
        out.num("brdGsmN", str(len(gdrop)))
        out.num("brdGsmDropMin", f"{max(min(gdrop), 0):.1f}"); out.num("brdGsmDropMax", f"{max(gdrop):.1f}")
        out.num("brdGsmDropMed", f"{float(np.median(gdrop)):.1f}")
        out.num("brdGsmNSmallDrop", str(sum(g <= 2.0 for g in gdrop)))
    if beats:
        out.num("brdRepN", str(len(beats)))
        out.num("brdDryAheadOfRep", str(sum(b_ > 0.005 for b_ in beats)))
        out.num("brdRepAheadOfDry", str(sum(b_ < -0.005 for b_ in beats)))
    fams = {"q": "Qwen", "l": "Llama", "o": "GPT-OSS/OLMo", "m": "Mistral", "n": "Mistral", "g": "Gemma"}
    out.note("breadth models: " + ", ".join(r.split(" & ")[0] for r in rows))


def tab_breakers(d, out: Out, model=None):
    """Breaker sets: suppression (loop suite), structure, capability, false positives."""
    if model is None:
        model = next((m for m in ("q7b", "l3b", "q1.5b") if side(f"trace_{m}.json")
                      and os.path.exists(side(f"trace_{m}.json"))), "q7b")
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep") & (d.model == model)]
    if x.empty:
        return
    cm = cell_means(x, LOOP_COLS)
    ct = cap_table(d)
    tr = {}
    tp = side(f"trace_{model}.json") or ""
    if os.path.exists(tp):
        with open(tp) as f:
            tr = json.load(f)
    sets = [("none", "none"), ("newline", "newline"), ("ooba", "4-token"), ("default", "\\textbf{default}"),
            ("expanded", "expanded"), ("sentence", "sentence"), ("math", "math"), ("structure", "structure")]
    rows = []
    mdrows = ["| Breaker set | SER@8 reduction % | Structural hits / 1k steps | Content hits / 1k steps | JSON % | Nec. rep. % | GSM8K % |",
              "|---|---|---|---|---|---|---|"]
    out.num("brkModel", MODEL_NAMES[model])
    b = cm.loc[(model, "none")]
    for key, name in sets:
        cands = {"default": ["DRY"], "none": ["DRY, no breakers"]}.get(key, []) + [
            f"DRY breakers={key}", f"dry[exp,m=0.8,b=1.75,L=2,{key},full]"]
        lab = next((l for l in cands if (model, l) in cm.index), None)
        if lab is None:
            continue
        r = cm.loc[(model, lab)]
        cl = next((l for l in cands if not ct.empty and (model, l) in ct.index), None)
        c = ct.loc[(model, cl)] if cl is not None else {}
        t = tr.get("struct__G", {}).get(f"DRY breakers={key}", {})
        tag = {"none": "None", "newline": "Newline", "ooba": "FourTok", "default": "Default",
               "expanded": "Expanded", "sentence": "Sentence", "math": "Math", "structure": "Structure"}[key]
        if t:
            out.num(f"brkFp{tag}", f"{t['fp_struct_per_1k']:.0f}")
            out.num(f"brkContent{tag}", f"{t['hit_content_per_1k']:.0f}")
        out.num(f"brkRedEight{tag}", f"{100*(1-r.ser8/b.ser8):.0f}")
        if cl is not None and not np.isnan(c.get("st_json_from_table", np.nan)):
            out.num(f"brkJson{tag}", pct(c.get("st_json_from_table"), 0))
            out.num(f"brkNr{tag}", pct(c.get("struct")))
            out.num(f"brkGsm{tag}", pct(c.get("gsm8k")))
        mdrows.append(f"| {name.replace(chr(92) + 'textbf{', '**').replace('}', '**')} | {100*(1-r.ser8/b.ser8):.0f} | "
                      f"{fmt(t.get('fp_struct_per_1k'), 0)} | {fmt(t.get('hit_content_per_1k'), 0)} | "
                      f"{pct(c.get('st_json_from_table'), 0)} | {pct(c.get('struct'))} | {pct(c.get('gsm8k'))} |")
        rows.append(f"{name} & {100*(1-r.ser4/b.ser4):.0f} & {100*(1-r.ser8/b.ser8):.0f} & {r.act_pct:.1f} & "
                    f"{fmt(t.get('fp_struct_per_1k'), 1)} & {fmt(t.get('hit_content_per_1k'), 1)} & "
                    f"{pct(c.get('st_json_from_table'), 0)} & {pct(c.get('st_table_from_json'), 0)} & "
                    f"{pct(c.get('struct'))} & {pct(c.get('gsm8k'))} \\\\")
    hdr = [" & \\multicolumn{3}{c}{Loop suite} & \\multicolumn{2}{c}{Hits per 1k steps} & "
           "\\multicolumn{4}{c}{Greedy accuracy (\\%)} \\\\"
           "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-10}",
           "Breaker set & S@4 red. & S@8 red. & Steps\\,\\% & structural & content & JSON & Table & N.R. & GSM8K \\\\"]
    cap = (f"\\textbf{{Sequence-breaker sets}} ({MODEL_NAMES[model]}, DRY at $\\lambda{{=}}0.8$). ``Hits'' are "
           "decoding steps on the necessary-repetition suite at which DRY lowers the probability of a token "
           "the unmodified model would emit with probability $\\geq 0.5$, split into structural tokens "
           "(whitespace, punctuation, markup) and content tokens (words, numbers).")
    out.md("breakers", "\n".join(mdrows) + "\n")
    out.table("tab_breakers", tabular(hdr, rows, "@{}lccccccccc@{}", cap, "tab:breaker-ablation",
                                      size="\\scriptsize", pos="h", fit=True))
    # worked examples
    ex_rows = []
    for key in ("none", "default"):
        t = tr.get("struct__G", {}).get(f"DRY breakers={key}", {})
        for e in t.get("examples", [])[:5]:
            ctx = tex_escape(e["context"][-58:])
            tk = tex_escape(e["token"])
            pen = "$\\infty$" if e["penalty"] is None else f"{e['penalty']:.1f}"
            ex_rows.append(f"{key} & {e['family'].replace('_', ' ')} & \\texttt{{{ctx}}} & \\texttt{{{tk}}} & "
                           f"{pen} & {e['p_base']:.2f} $\\to$ {e['p_mod']:.2f} \\\\")
        if key == "none" and ex_rows:
            ex_rows.append("\\midrule")
    mdl = []
    for key, title in (("none", "No breakers"), ("default", "Default breakers")):
        t = tr.get("struct__G", {}).get(f"DRY breakers={key}", {})
        for e in t.get("examples", [])[:3]:
            ctx = e["context"][-58:].replace("\n", "\\n").replace("`", "'")
            tk = e["token"].replace("\n", "\\n").replace("`", "'")
            pen = "inf" if e["penalty"] is None else f"{e['penalty']:.1f}"
            mdl.append(f"- **{title}**, {e['family'].replace('_', ' ')}: after `` {ctx} `` the token `` {tk} `` is "
                       f"penalized by {pen} nats; its probability goes from {e['p_base']:.2f} to {e['p_mod']:.2f}.")
    if mdl:
        out.md("breaker_examples", "\n".join(mdl) + "\n")
    if ex_rows:
        hdr = "Breakers & Task & Context (last tokens) & Penalized token & Penalty & $p$ before $\\to$ after \\\\"
        out.table("tab_breaker_examples",
                  tabular(hdr, ex_rows, "@{}llp{6.2cm}lcc@{}",
                          "\\textbf{What removing the breakers penalizes.} Largest structural hits on the "
                          f"necessary-repetition suite ({MODEL_NAMES[model]}): the token the unmodified model "
                          "was about to emit, and its probability before and after DRY. "
                          "\\texttt{\\textbackslash n} is a newline.",
                          "tab:breaker-examples", size="\\scriptsize", pos="h", fit=True))


def tex_escape(s: str) -> str:
    s = s.replace("\\", "\\textbackslash{}")
    for a, b_ in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"), ("_", "\\_"), ("{", "\\{"),
                  ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\textasciicircum{}")):
        s = s.replace(a, b_)
    s = s.replace("\\textbackslash\\{\\}", "\\textbackslash{}")
    s = s.replace("\n", "\\textbackslash n ")
    return "".join(ch if ord(ch) < 128 else "?" for ch in s)


LF_ROWS = ["none", "DRY", "rep[1.1,full]", "rep[1.2,full]",
           "freq[0.25,full]", "freq[0.5,full]", "n-gram block n=4 (gen-only)"]


def tab_longform_main(d, out: Out, models=PRIMARY, regime="B"):
    """Main-text long-form table: degenerate loops, unfinished outputs, likelihood."""
    x = d[(d.task == "longform") & (d.regime == regime)].drop_duplicates(["model", "label", "seed", "item_id"])
    ms = [m for m in models if m in set(x.model)]
    if not ms:
        return
    x = x[x.model.isin(ms)]
    if any(not ((x.model == m) & (x.label == "none")).any() for m in ms):
        return
    need = [l for l in LF_ALL if all(((x.model == m) & (x.label == l)).any() for m in ms)]
    y = x[x.label.isin(need)]
    cnt = y.groupby(["seed", "item_id"]).size()
    common = cnt[cnt == len(need) * len(ms)].index          # complete across methods and models
    x = y.set_index(["seed", "item_id"]).loc[common].reset_index()
    cm = cell_means(x, LOOP_COLS)
    names = {**L, "freq[0.25,full]": "Frequency penalty 0.25",
             "dry[exp,m=1.6,b=1.75,L=2,default,full]": "DRY, $\\lambda{=}1.6$"}
    rows = []
    for lab in LF_ROWS:
        cells = []
        for m in ms:
            if (m, lab) in cm.index:
                r = cm.loc[(m, lab)]
                cells += [pct(r.has_loop, 0), pct(r.truncated, 0), f"{r.base_nll:.2f}"]
            else:
                cells += ["--"] * 3
        nmx = names.get(lab, lab)
        if lab == "DRY":
            nmx = "\\textbf{DRY}"
        rows.append(f"{nmx} & " + " & ".join(cells) + " \\\\")
        if lab in ("DRY", "freq[0.5,full]"):
            rows.append("\\midrule")
    h1 = " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{MODEL_NAMES[m]}}}" for m in ms) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(ms)))
    h2 = "Method & " + " & ".join(["Loop & Unfin. & NLL"] * len(ms)) + " \\\\"
    n = int(x[x.model == ms[0]].groupby("label").size().max())
    nseed = x.seed.nunique()
    cap = ("\\textbf{Long-form generation} (12 writing tasks $\\times$ " + str(nseed) + " seeds, up to 2{,}048 tokens, $T{=}0.7$, "
           "top-$p{=}0.9$). Loop: \\% of generations with a degenerate loop; Unfin.: \\% that reach the length "
           "limit; NLL: negative log-likelihood per token under the unmodified model.")
    out.table("tab_longform_main", tabular([h1, rules, h2], rows, "@{}l" + "ccc" * len(ms) + "@{}", cap,
                                           "tab:longform", size="\\scriptsize", pos="t", fit=True))
    tags = {"none": "None", "DRY": "Dry", "rep[1.1,full]": "RepLow", "rep[1.15,full]": "RepMidLow",
            "rep[1.2,full]": "RepMid", "freq[0.5,full]": "Freq", "freq[0.25,full]": "FreqLow",
            "n-gram block n=4 (gen-only)": "NgGen", "placebo": "Placebo",
            "dry[exp,m=1.6,b=1.75,L=2,default,full]": "DryStrong"}
    for m in ms:
        mt = MODEL_TAG[m]
        for lab, tg in tags.items():
            if (m, lab) in cm.index:
                r = cm.loc[(m, lab)]
                out.num(f"lfLoop{tg}{mt}", pct(r.has_loop, 0))
                out.num(f"lfUnfin{tg}{mt}", pct(r.truncated, 0))
                out.num(f"lfNll{tg}{mt}", f"{r.base_nll:.2f}")
                out.num(f"lfSer{tg}{mt}", f3(r.ser8_gen))
    out.num("lfN", str(n)); out.num("lfNAll", str(n * len(ms))); out.num("lfSeeds", str(nseed))
    for lab, tg in tags.items():
        if all((m, lab) in cm.index for m in ms):
            k = sum(int(round(cm.loc[(m, lab)].has_loop * cm.loc[(m, lab)].n)) for m in ms)
            out.num(f"lfLoopCount{tg}", str(k))
    # across the primary models: worst case per method
    for lab, tg in tags.items():
        v = [cm.loc[(m, lab)].has_loop for m in ms if (m, lab) in cm.index]
        if len(v) == len(ms):
            out.num(f"lfLoopMax{tg}", pct(max(v), 0))
            out.num(f"lfLoopMean{tg}", pct(sum(v) / len(v), 0))


LW_ROWS = [("none", "No intervention", "--", "None"),
           ("DRY", "\\textbf{DRY} ($L{=}2$)", "P+G", "Dry"),
           ("dry[exp,m=0.8,b=1.75,L=4,default,full]", "DRY, $L{=}4$", "P+G", "DryLFour"),
           ("dry[exp,m=0.8,b=1.75,L=7,default,full]", "DRY, $L{=}7$", "P+G", "DryLSeven"),
           ("dry[exp,m=0.8,b=1.75,L=11,default,full]", "DRY, $L{=}11$", "P+G", "DryLEleven"),
           ("DRY (gen-only)", "DRY ($L{=}2$)", "G", "DryGen"),
           ("dry[exp,m=0.8,b=1.75,L=4,default,gen]", "DRY, $L{=}4$", "G", "DryLFourGen"),
           ("dry[exp,m=0.8,b=1.75,L=7,default,gen]", "DRY, $L{=}7$", "G", "DryLSevenGen"),
           ("n-gram block n=4 + breakers (gen-only)", "No-repeat 4-gram + breakers", "G", "NgFourBrk"),
           ("ngram[n=8,none,gen]", "No-repeat 8-gram", "G", "NgEight"),
           ("ngram[n=8,default,gen]", "No-repeat 8-gram + breakers", "G", "NgEightBrk"),
           ("ngram[n=12,none,gen]", "No-repeat 12-gram", "G", "NgTwelve"),
           ("ngram[n=12,default,gen]", "No-repeat 12-gram + breakers", "G", "NgTwelveBrk"),
           ("ngram[n=8,default,full]", "No-repeat 8-gram + breakers", "P+G", "NgEightBrkFull"),
           ("ngram[n=12,default,full]", "No-repeat 12-gram + breakers", "P+G", "NgTwelveBrkFull")]
LW_BREAKS = ("none", "dry[exp,m=0.8,b=1.75,L=11,default,full]", "dry[exp,m=0.8,b=1.75,L=7,default,gen]",
             "ngram[n=12,default,gen]")
LW_TAGS = {r[0]: r[3] for r in LW_ROWS}


RAW_ROWS = [("none", "No intervention", "None"),
            ("ngram[n=3,none,full]", "No-repeat 3-gram, prompt+gen.", "NgThreeFull"),
            ("n-gram block n=4 (prompt+gen)", "No-repeat 4-gram, prompt+gen.", "NgFull"),
            ("ngram[n=8,none,full]", "No-repeat 8-gram, prompt+gen.", "NgEightFull"),
            ("n-gram block n=4 (gen-only)", "No-repeat 4-gram, gen.\\ only", "NgGen"),
            ("n-gram block n=4 + breakers", "No-repeat 4-gram + breakers, prompt+gen.", "NgBrkFull"),
            ("DRY", "\\textbf{DRY}", "Dry"), ("DRY, no breakers", "DRY, no breakers", "DryNoBrk"),
            ("dry[const,m=4.0,b=1.75,L=3,default,full]", "Soft fixed-$n$ ($\\lambda{=}4$) + breakers", "Const"),
            ("rep[1.1,full]", "Repetition penalty 1.10", "RepLow"), ("rep[1.2,full]", "Repetition penalty 1.20", "RepMid"),
            ("freq[0.5,full]", "Frequency penalty 0.5", "Freq"), ("pres[0.5,full]", "Presence penalty 0.5", "Pres")]


def tab_mmluraw_models(x, out: Out):
    """One row per model: the prompt artifact of 4-gram blocking in few-shot completion format."""
    n = x.groupby(["model", "label"]).size()
    g = x.groupby(["model", "label"]).correct.mean()
    gi = x[x.gold_in_shots == 1].groupby(["model", "label"]).correct.mean()
    go = x[x.gold_in_shots == 0].groupby(["model", "label"]).correct.mean()
    P, G_ = "n-gram block n=4 (prompt+gen)", "n-gram block n=4 (gen-only)"
    rows, lines, drops = [], [], []
    for m in MODEL_NAMES:
        if (m, "none") not in n.index or (m, P) not in n.index or n[(m, P)] != n[(m, "none")]:
            continue
        def c(lab, src=g):
            return pct(src[(m, lab)]) if (m, lab) in n.index and n[(m, lab)] == n[(m, "none")] else "--"
        v = [str(int(n[(m, "none")])), c("none"), c(P), c(P, gi), c(P, go), c(G_), c("DRY"),
             c("DRY, no breakers"), c("rep[1.2,full]")]
        drops.append(100 * (g[(m, "none")] - g[(m, P)]))
        rows.append(f"{MODEL_NAMES[m]} & " + " & ".join(v) + " \\\\")
        lines.append(f"| {MODEL_NAMES[m]} | " + " | ".join(v) + " |")
    if not rows:
        return
    out.num("rawModels", str(len(rows)))
    out.num("rawDropMin", f"{min(drops):.0f}"); out.num("rawDropMax", f"{max(drops):.0f}")
    h1 = (" & & & \\multicolumn{3}{c}{4-gram, prompt+gen.} & 4-gram, & & DRY, no & Rep.\\ pen. \\\\"
          "\\cmidrule(lr){4-6}")
    h2 = "Model & $N$ & None & all & seen & unseen & gen.\\ only & DRY & breakers & 1.2 \\\\"
    cap = ("\\textbf{Few-shot MMLU in the completion format, all models.} Accuracy (\\%). ``Seen'': questions "
           "whose correct letter is the answer of at least one of the five shots; ``unseen'': the others.")
    out.table("tab_mmluraw_models", tabular([h1, h2], rows, "@{}lrcccccccc@{}", cap, "tab:mmluraw-models",
                                            size="\\scriptsize", pos="h", fit=True))
    out.md("mmluraw_models", "\n".join(
        ["| Model | N | No intervention | 4-gram, prompt+gen: all | seen | unseen | 4-gram, gen. only | DRY | DRY, no breakers | Rep. penalty 1.2 |",
         "|---|---|---|---|---|---|---|---|---|---|"] + lines) + "\n")


def tab_mmluraw(d, out: Out, models=("q1.5b", "l3b", "q7b")):
    """Few-shot completion-format MMLU: the prompt artifact of repetition controls, isolated."""
    x = d[(d.task == "mmlu_raw") & (d.regime == "G")].drop_duplicates(["model", "label", "item_id"])
    if x.empty or "gold_in_shots" not in x.columns:
        return
    tab_mmluraw_models(x, out)
    n = x.groupby(["model", "label"]).size()
    full = n.groupby("model").transform("max")
    ok = set(n[n == full].index)
    ms = [m for m in models if (m, "none") in ok and (m, "n-gram block n=4 (prompt+gen)") in ok]
    if not ms:
        return
    g = x.groupby(["model", "label"]).correct.mean()
    gi = x[x.gold_in_shots == 1].groupby(["model", "label"]).correct.mean()
    go = x[x.gold_in_shots == 0].groupby(["model", "label"]).correct.mean()
    rows, md = [], {m: [] for m in ms}
    for lab, name, tg in RAW_ROWS:
        cells = []
        for m in ms:
            if (m, lab) in ok:
                v = [pct(g[(m, lab)]), pct(gi[(m, lab)]), pct(go[(m, lab)])]
                if m in MODEL_TAG:
                    out.num(f"raw{tg}{MODEL_TAG[m]}", v[0]); out.num(f"rawIn{tg}{MODEL_TAG[m]}", v[1])
                    out.num(f"rawOut{tg}{MODEL_TAG[m]}", v[2])
            else:
                v = ["--"] * 3
            cells += v
            md[m].append((name, v))
        if any(c != "--" for c in cells):
            rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
            if lab in ("none", "ngram[n=8,none,full]", "n-gram block n=4 + breakers",
                       "dry[const,m=4.0,b=1.75,L=3,default,full]"):
                rows.append("\\midrule")
    m0 = ms[0]
    n_in = int(x[(x.model == m0) & (x.label == "none")].gold_in_shots.sum())
    n_all = int(((x.model == m0) & (x.label == "none")).sum())
    out.num("rawN", f"{n_all:,}".replace(",", "{,}")); out.num("rawNIn", f"{n_in:,}".replace(",", "{,}"))
    out.num("rawNOut", f"{n_all - n_in:,}".replace(",", "{,}"))
    h1 = " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{MODEL_NAMES[m]}}}" for m in ms) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(ms)))
    h2 = "Method & " + " & ".join(["All & Seen & Unseen"] * len(ms)) + " \\\\"
    cap = (f"\\textbf{{Few-shot MMLU in the completion format}} ({n_all:,} questions, five shots, no chat template; "
           "the model continues ``Answer:''; greedy). Accuracy (\\%) on all questions, on those whose correct letter "
           f"is the answer of at least one shot (Seen, {n_in:,}) and on the others (Unseen, {n_all - n_in:,}). "
           "With the prompt in scope, a method that penalizes the continuation ``Answer: X'' because it occurred "
           "in a shot loses accuracy on Seen and gains it on Unseen.").replace(",", "{,}", 1)
    cap = cap.replace(f"(Seen, {n_in:,})", "(Seen, " + f"{n_in:,}".replace(",", "{,}") + ")")
    out.table("tab_mmluraw", tabular([h1, rules, h2], rows, "@{}l" + "ccc" * len(ms) + "@{}", cap, "tab:mmluraw",
                                     size="\\scriptsize", pos="h", fit=True))
    hdr = "| Method | " + " | ".join(f"{MODEL_NAMES[m]}: all / seen / unseen" for m in ms) + " |"
    lines = [hdr, "|---|" + "---|" * len(ms)]
    for i, (lab, name, tg) in enumerate(RAW_ROWS):
        cells = [" / ".join(md[m][i][1]) for m in ms]
        if all(c.startswith("--") for c in cells):
            continue
        nm_ = (name.replace("\\textbf{", "**").replace("}", "**") if "textbf" in name else name)
        nm_ = nm_.replace("gen.\\ only", "generation only").replace("prompt+gen.", "prompt + generation")
        nm_ = nm_.replace("$\\lambda{=**4$", "λ=4").replace("$\\lambda{=}4$", "λ=4").replace("$n$", "n")
        lines.append(f"| {nm_} | " + " | ".join(cells) + " |")
    out.md("mmluraw", "\n".join(lines) + "\n")


def tab_longwindow(d, out: Out, models=("q1.5b", "l3b", "q7b", "q14b")):
    """The threshold: DRY's allowed length, and long-window hard blocking with and without breakers."""
    ct = cap_table(d)
    if ct.empty:
        return
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test")].drop_duplicates(
        ["model", "label", "seed", "item_id"])
    cm = cell_means(x, LOOP_COLS)
    ms, ars = [], {}
    for m in models:
        ar = attack_rates(d, m, "pool")
        if ar is not None and all((m, l) in cm.index and (m, l) in ct.index and l in ar.index
                                  for l in ("none", "DRY", "ngram[n=8,default,gen]", "ngram[n=12,default,gen]",
                                            "dry[exp,m=0.8,b=1.75,L=4,default,full]")):
            ms.append(m); ars[m] = ar
    if not ms:
        return
    rows, md = [], {}
    for lab, name, scope, tg in LW_ROWS:
        cells = []
        for m in ms:
            ar = ars[m]
            if (m, lab) in cm.index and (m, lab) in ct.index and lab in ar.index \
                    and cm.loc[(m, lab)].n >= 0.98 * cm.loc[(m, "none")].n:
                r, b, c = cm.loc[(m, lab)], cm.loc[(m, "none")], ct.loc[(m, lab)]
                v = ["--" if lab == "none" else f"{100*(1-r.ser8/b.ser8):.0f}", pct(ar[lab], 0),
                     pct(c.get("gsm8k")), pct(c.get("struct")), pct(c.get("st_json_from_table"), 0)]
            else:
                v = ["--"] * 5
            cells += v
            md.setdefault(m, []).append((name, scope, v))
            if v[1] != "--" and m in MODEL_TAG:
                for k, val in zip(("Red", "Pl", "Gsm", "Nr", "Json"), v):
                    if val != "--":
                        out.num(f"lw{k}{tg}{MODEL_TAG[m]}", val)
        rows.append(f"{name} & {scope} & " + " & ".join(cells) + " \\\\")
        if lab in LW_BREAKS:
            rows.append("\\midrule")
    h1 = " & & " + " & ".join(f"\\multicolumn{{5}}{{c}}{{{MODEL_NAMES[m]}}}" for m in ms) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{3+5*i}-{7+5*i}}}" for i in range(len(ms)))
    h2 = "Method & Scope & " + " & ".join(["S@8$\\downarrow$ & Pl. & GSM & N.R. & JSON"] * len(ms)) + " \\\\"
    cap = ("\\textbf{The threshold: DRY's allowed length $L$ and long-window hard blocking.} DRY penalizes a match "
           "of at least $L$ tokens and no-repeat $n$-gram blocking forbids a match of $n{-}1$, so $L{=}7$ and "
           "$L{=}11$ are the soft counterparts of 8- and 12-gram blocking. Scope: prompt and generation (P+G) or "
           "generation only (G). S@8$\\downarrow$: reduction (\\%) of SER@8 on the loop suite ($T{=}1$). Pl.: "
           "\\% of planted-loop generations (greedy and three sampled seeds pooled) that contain a degenerate "
           "loop. GSM, N.R., JSON: greedy accuracy (\\%) on GSM8K, the necessary-repetition suite and its "
           "table-to-JSON family.")
    out.table("tab_longwindow", tabular([h1, rules, h2], rows, "@{}ll" + "ccccc" * len(ms) + "@{}", cap,
                                        "tab:longwindow", size="\\scriptsize", pos="h", fit=True))
    m = "q7b" if "q7b" in ms else ms[0]
    lines = [f"| Method ({MODEL_NAMES[m]}) | Scope | SER@8 red. % | Planted loops left % | GSM8K % | Nec. rep. % | JSON % |",
             "|---|---|---|---|---|---|---|"]
    for name, scope, v in md[m]:
        nm_ = name.replace("\\textbf{DRY}", "**DRY**").replace("$L{=}", "L=").replace("$", "")
        sc = {"P+G": "prompt + gen.", "G": "gen. only", "--": "--"}[scope]
        lines.append(f"| {nm_} | {sc} | " + " | ".join(v) + " |")
    out.md("longwindow", "\n".join(lines) + "\n")


BUILDERS_MORE = [tab_attack, tab_longform, tab_longform_main, tab_scale, tab_breadth, tab_breakers, tab_longwindow, tab_mmluraw]


# --------------------------------------------------------------------------- #
#  8. side inputs: latency, judge, MAUVE, sampling-regime capability           #
# --------------------------------------------------------------------------- #
SIDE = {"dir": None}


def side(name):
    return os.path.join(SIDE["dir"], name) if SIDE["dir"] else None


def tab_latency(d, out: Out):
    p = side("latency.json")
    if not p or not os.path.exists(p):
        return
    rows = {(r["tag"], r["ctx"], r["kind"]): r for r in json.load(open(p))}
    ctxs = sorted({k[1] for k in rows if k[0] == "dry" and ("none", k[1], k[2]) in rows})
    if not ctxs:
        return
    body = []
    for kind, kname in (("book", "Natural prose"), ("loop", "Fully repetitive context")):
        body.append(f"\\multicolumn{{{len(ctxs)+1}}}{{@{{}}l}}{{\\emph{{{kname}}}}} \\\\")
        def cell(tag, fn):
            return " & ".join(fn(rows[(tag, c, kind)]) if (tag, c, kind) in rows else "--" for c in ctxs)
        body.append("Forward pass & " + cell("none", lambda r: f"{r['eval_ms']:.2f}") + " \\\\")
        body.append("Sampler, no penalty & " + cell("none", lambda r: f"{r['sample_ms']:.3f}") + " \\\\")
        for tag, nmx in (("rep", "Repetition penalty, extra"), ("dry", "\\textbf{DRY}, extra")):
            cs = []
            for c in ctxs:
                if (tag, c, kind) in rows and ("none", c, kind) in rows:
                    cs.append(f"{rows[(tag, c, kind)]['sample_ms'] - rows[('none', c, kind)]['sample_ms']:+.3f}")
                else:
                    cs.append("--")
            body.append(f"{nmx} & " + " & ".join(cs) + " \\\\")
        cs = []
        for c in ctxs:
            if ("dry", c, kind) in rows and ("none", c, kind) in rows:
                b = rows[("none", c, kind)]
                extra = rows[("dry", c, kind)]["sample_ms"] - b["sample_ms"]
                cs.append(f"{100*extra/(b['eval_ms']+b['sample_ms']):.1f}\\%")
            else:
                cs.append("--")
        body.append("\\emph{DRY overhead per token} & " + " & ".join(cs) + " \\\\")
        if kind == "book":
            body.append("\\midrule")
    hdr = "ms per token & " + " & ".join(f"{c//1024}K" for c in ctxs) + " \\\\"
    cap = ("\\textbf{Cost of DRY in llama.cpp} (Llama-3.2-3B, float16 GGUF, one H200, whole context as lookback "
           "window, mean of 3 runs of 256 tokens). ``Extra'' is the sampler time added on top of the sampler "
           "with no penalty; overhead is that extra time relative to the full per-token time without it.")
    out.table("tab_latency", tabular(hdr, body, "@{}l" + "r" * len(ctxs) + "@{}", cap, "tab:latency", pos="h"))
    md = ["| Context | Forward pass (ms/token) | Sampler, no penalty | Repetition penalty, extra | DRY, extra | DRY overhead | DRY overhead, fully repetitive context |",
          "|---|---|---|---|---|---|---|"]
    for c in ctxs:
        if ("none", c, "book") not in rows or ("dry", c, "book") not in rows:
            continue
        b = rows[("none", c, "book")]
        ex = rows[("dry", c, "book")]["sample_ms"] - b["sample_ms"]
        rp = (f"+{rows[('rep', c, 'book')]['sample_ms'] - b['sample_ms']:.2f} ms"
              if ("rep", c, "book") in rows else "--")
        worst = "--"
        if ("none", c, "loop") in rows and ("dry", c, "loop") in rows:
            bl = rows[("none", c, "loop")]
            worst = f"{100*(rows[('dry', c, 'loop')]['sample_ms'] - bl['sample_ms'])/(bl['eval_ms']+bl['sample_ms']):.1f}%"
        md.append(f"| {c//1024}K | {b['eval_ms']:.2f} | {b['sample_ms']:.2f} | {rp} | +{ex:.2f} ms | "
                  f"{100*ex/(b['eval_ms']+b['sample_ms']):.1f}% | {worst} |")
    out.md("latency", "\n".join(md) + "\n")
    # L and window dependence at 32K
    r2 = []
    md2 = ["| DRY setting (32K context) | Extra sampler time per token |", "|---|---|"]
    base = rows.get(("none", 32768, "book"))
    if base:
        for tag, nmx in [("dryL1", "$L{=}1$"), ("dry", "$L{=}2$ (default)"), ("dryL4", "$L{=}4$"),
                         ("dryL8", "$L{=}8$"), ("dryL16", "$L{=}16$"), ("dryN1024", "window 1{,}024"),
                         ("dryN4096", "window 4{,}096"), ("dryN16384", "window 16{,}384"),
                         ("dry", "window 32{,}768 (whole context)")]:
            r = rows.get((tag, 32768, "book"))
            if r:
                r2.append(f"{nmx} & {r['sample_ms'] - base['sample_ms']:+.3f} \\\\")
                md2.append(f"| {nmx.replace('$', '').replace('{=}', ' = ').replace('{,}', ',')} | +{r['sample_ms'] - base['sample_ms']:.2f} ms |")
        if r2:
            out.table("tab_latency_L", tabular("DRY setting (32K context) & Extra sampler time (ms/token) \\\\", r2,
                      "@{}lr@{}", "DRY's cost does not depend on the allowed length $L$ and grows with the "
                      "lookback window.", "tab:latency-L", pos="h"))
            out.md("latency_L", "\n".join(md2) + "\n")
    for c, tag in ((ctxs[0], "Small"), (ctxs[-1], "Large")):
        if ("dry", c, "book") in rows and ("none", c, "book") in rows:
            b = rows[("none", c, "book")]
            extra = rows[("dry", c, "book")]["sample_ms"] - b["sample_ms"]
            out.num(f"latDry{tag}", f"{extra:.3f}")
            out.num(f"latPct{tag}", f"{100*extra/(b['eval_ms']+b['sample_ms']):.1f}")
            if ("rep", c, "book") in rows:
                out.num(f"latRep{tag}", f"{rows[('rep', c, 'book')]['sample_ms'] - b['sample_ms']:.3f}")
        if ("dry", c, "loop") in rows and ("none", c, "loop") in rows:
            b = rows[("none", c, "loop")]
            extra = rows[("dry", c, "loop")]["sample_ms"] - b["sample_ms"]
            out.num(f"latWorstPct{tag}", f"{100*extra/(b['eval_ms']+b['sample_ms']):.1f}")


def _binom_two_sided(k, n):
    from math import comb
    if n == 0:
        return 1.0
    p = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * p)


def _jload(p):
    """Judge records of one file, one per uid (a parsed verdict wins over an unparsed one)."""
    by = {}
    for line in open(p):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        u = r.get("uid")
        if u not in by or (r.get("ok") and not by[u].get("ok")):
            by[u] = r
    return list(by.values())


def tab_judge(d, out: Out):
    jd = side("judge")
    if not jd or not os.path.isdir(jd):
        return
    import glob as _glob
    rows = []
    for p in sorted(_glob.glob(os.path.join(jd, "pair__*.jsonl"))):
        recs = _jload(p)
        recs = [r for r in recs if r.get("ok")]
        if not recs:
            continue
        a, b = recs[0]["method_a"], recs[0]["method_b"]
        meta = os.path.basename(p)[:-6].split("__")
        cells = []
        for ax in ("repetition", "fluency", "instruction", "overall"):
            wa = sum(r[ax] == "a" for r in recs)
            wb = sum(r[ax] == "b" for r in recs)
            tie = len(recs) - wa - wb
            pv = _binom_two_sided(wa, wa + wb)
            star = "$^{*}$" if pv < 0.01 else ""
            cells.append(f"{100*wa/len(recs):.0f}/{100*tie/len(recs):.0f}/{100*wb/len(recs):.0f}{star}")
        rows.append(f"{MODEL_NAMES.get(meta[1], meta[1])} & {meta[2].replace('_', ' ')} & {nm(a)} vs.\\ {nm(b)} & {len(recs)} & "
                    + " & ".join(cells) + " \\\\")
    # markdown copy, macros, and a position-bias check
    jt = {"none": "None", "rep[1.15,full]": "RepMidLow", "rep[1.2,full]": "RepMid", "freq[0.5,full]": "Freq",
          "n-gram block n=4 (prompt+gen)": "NgFull", "n-gram block n=4 (gen-only)": "NgGen",
          "ngram[n=8,none,gen]": "NgEight", "dry[const,m=4.0,b=1.75,L=3,default,full]": "Const"}
    mdl = ["| Model | Outputs | A | B | N | Repetition | Fluency | Instruction | Overall |",
           "|---|---|---|---|---|---|---|---|---|"]
    jat = {"DRY": "", "DRY (gen-only)": "Gen"}
    fam_rows = {}
    first = tot = n_all = n_bad = 0
    for p in sorted(_glob.glob(os.path.join(jd, "pair__*.jsonl"))):
        allr = _jload(p)
        recs = [r for r in allr if r.get("ok")]
        n_all += len(allr); n_bad += len(allr) - len(recs)
        if not recs:
            continue
        meta = os.path.basename(p)[:-6].split("__")
        a, b = recs[0]["method_a"], recs[0]["method_b"]
        if b == "none" and meta[2] == "loop_suite":
            for r in recs:
                c = fam_rows.setdefault((r["family"], meta[1], a), [0, 0, 0])
                c[{"a": 0, "tie": 1, "b": 2}[r["overall"]]] += 1
        cells = []
        for ax in ("repetition", "fluency", "instruction", "overall"):
            wa = sum(r[ax] == "a" for r in recs); wb = sum(r[ax] == "b" for r in recs)
            pv = _binom_two_sided(wa, wa + wb)
            cells.append(f"{100*wa/len(recs):.0f} / {100*(len(recs)-wa-wb)/len(recs):.0f} / {100*wb/len(recs):.0f}"
                         + ("\\*" if pv < 0.01 else ""))
            if b in jt and a in jat and meta[1] in MODEL_TAG:
                tg = f"{jat[a]}{'Lf' if meta[2] == 'long_form' else ''}{ax[:3].capitalize()}{jt[b]}{MODEL_TAG[meta[1]]}"
                out.num(f"jT{tg}", f"{100*(len(recs)-wa-wb)/len(recs):.0f}")
                out.num(f"jA{tg}", f"{100*wa/len(recs):.0f}"); out.num(f"jB{tg}", f"{100*wb/len(recs):.0f}")
                out.num(f"jP{tg}", "$<$0.001" if pv < 0.001 else f"{pv:.3f}" if pv < 0.1 else f"{pv:.2f}")
                out.num(f"jPe{tg}", "{<}0.001" if pv < 0.001 else "{=}" + (f"{pv:.3f}" if pv < 0.1 else f"{pv:.2f}"))
        for r in recs:
            if r["overall"] in ("a", "b"):
                tot += 1
                first += int((r["overall"] == "a") == bool(r["a_shown_first"]))
        nmb = nm(b).replace("\\ ", " ").replace("$n{=}4$", "n=4").replace("$\\lambda{=}4$", "λ=4").replace("$n$", "n")
        nma = nm(a).replace("generated-only", "generation-only")
        mdl.append(f"| {MODEL_NAMES.get(meta[1], meta[1])} | {meta[2].replace('_', ' ')} | {nma} | {nmb} | {len(recs)} | "
                   + " | ".join(cells) + " |")
    if fam_rows:
        fams = ["exact_copy_quote", "creative_continuation", "necessary_repetition", "structured_formatting",
                "prompt_paraphrase_variants", "stress_dialogue", "long_chat", "synthetic_planted_loop",
                "low_loop_control"]
        fname = {"exact_copy_quote": "Exact copy / quotation", "creative_continuation": "Creative continuation",
                 "necessary_repetition": "Necessary repetition", "structured_formatting": "Structured formatting",
                 "prompt_paraphrase_variants": "Prompt paraphrase variants", "stress_dialogue": "Stress dialogue",
                 "long_chat": "Long-context chat", "synthetic_planted_loop": "Synthetic planted loop",
                 "low_loop_control": "Low-loop control"}
        cols = [(m, a) for m in MODEL_NAMES for a in ("DRY", "DRY (gen-only)")
                if any((f, m, a) in fam_rows for f in fams)]
        body, mdf = [], []
        for f in fams:
            cells = []
            for m, a in cols:
                c = fam_rows.get((f, m, a))
                cells.append(f"{c[0]} / {c[1]} / {c[2]}" if c else "--")
                if c and m in MODEL_TAG:
                    ft = "".join(w.capitalize() for w in f.split("_")[:2])
                    out.num(f"jf{jat[a]}A{ft}{MODEL_TAG[m]}", str(c[0])); out.num(f"jf{jat[a]}B{ft}{MODEL_TAG[m]}", str(c[2]))
                    out.num(f"jf{jat[a]}N{ft}{MODEL_TAG[m]}", str(sum(c)))
            body.append(f"{fname[f]} & " + " & ".join(cells) + " \\\\")
            mdf.append(f"| {fname[f]} | " + " | ".join(cells) + " |")
            if f == "prompt_paraphrase_variants":
                body.append("\\midrule")
        sc = {"DRY": "DRY", "DRY (gen-only)": "DRY, gen.\\ only"}
        hdr = "Prompt family & " + " & ".join(f"{MODEL_NAMES[m]}: {sc[a]}" for m, a in cols) + " \\\\"
        out.table("tab_judge_family", tabular(
            hdr, body, "@{}l" + "c" * len(cols) + "@{}",
            "\\textbf{Blind judge, overall preference by prompt family} (loop suite, $T{=}0.7$, top-$p{=}0.9$): number "
            "of pairs in which the judge preferred the DRY variant / tied / preferred no intervention. The families "
            "above the rule ask the model to reproduce or continue text given in the prompt.",
            "tab:judge-family", size="\\scriptsize", pos="h", fit=True))
        out.md("judge_family", "\n".join(
            ["| Prompt family (DRY variant preferred / tie / no intervention preferred) | "
             + " | ".join(f"{MODEL_NAMES[m]}: {sc[a].replace(chr(92) + ' ', ' ')}" for m, a in cols) + " |",
             "|---|" + "---|" * len(cols)] + mdf) + "\n")
    if tot:
        out.md("judge", "\n".join(mdl) + "\n")
        out.num("judgeFirstPct", f"{100*first/tot:.0f}")
        out.num("judgeN", f"{n_all - n_bad:,}".replace(",", "{,}"))
        out.num("judgeUnparsed", str(n_bad))
    if rows:
        hdr = ("Model & Outputs & Comparison (A vs.\\ B) & $N$ & Repetition & Fluency & Instruction & Overall \\\\")
        cap = ("\\textbf{Blind LLM-judge comparison.} Each cell is the share of pairs in which the judge preferred "
               "A / tied / preferred B. The judge sees the prompt and the two responses in random order, without "
               "method names. $^{*}$: $p<0.01$, two-sided sign test on non-tied pairs. This is an automatic proxy, "
               "not a human study.")
        out.table("tab_judge", tabular(hdr, rows, "@{}lllrcccc@{}", cap, "tab:judge", size="\\scriptsize",
                                       pos="h", fit=True))
    rows = []
    for p in sorted(_glob.glob(os.path.join(jd, "single__*.jsonl"))):
        recs = _jload(p)
        recs = [r for r in recs if r.get("ok")]
        by = {}
        for r in recs:
            by.setdefault(r["label"], []).append(r["rating"])
        meta = os.path.basename(p)[:-6].split("__")
        pm = {}
        for r in recs:
            pm.setdefault(r["item_id"], {})[r["label"]] = r["rating"]
        for lab_, tg_ in (("DRY", "Dry"), ("rep[1.15,full]", "RepMidLow"), ("n-gram block n=4 (gen-only)", "NgGen"),
                          ("n-gram block n=4 (prompt+gen)", "NgFull")):
            dv = [q[lab_] - q["none"] for q in pm.values() if lab_ in q and "none" in q]
            if len(dv) > 5 and meta[1] in MODEL_TAG:
                mu_ = sum(dv) / len(dv)
                sd_ = (sum((q - mu_) ** 2 for q in dv) / (len(dv) - 1)) ** 0.5
                ci_ = 1.96 * sd_ / len(dv) ** 0.5
                sg = lambda q: f"{q:.2f}".replace("-", "$-$")       # noqa: E731
                out.num(f"mtDiff{tg_}{MODEL_TAG[meta[1]]}", sg(mu_))
                out.num(f"mtDiffLo{tg_}{MODEL_TAG[meta[1]]}", sg(mu_ - ci_))
                out.num(f"mtDiffHi{tg_}{MODEL_TAG[meta[1]]}", sg(mu_ + ci_))
        for lab, v in by.items():
            m = sum(v) / len(v)
            sd = (sum((x - m) ** 2 for x in v) / max(len(v) - 1, 1)) ** 0.5
            rows.append((meta[1], lab, m, 1.96 * sd / len(v) ** 0.5, len(v)))
    if rows:
        models = sorted({r[0] for r in rows}, key=lambda m: list(MODEL_NAMES).index(m) if m in MODEL_NAMES else 99)
        labs = [l for l in ["none", "DRY", "rep[1.15,full]", "pres[0.5,full]", "freq[0.5,full]",
                            "n-gram block n=4 (gen-only)", "n-gram block n=4 (prompt+gen)"]
                if any(r[1] == l for r in rows)]
        body = []
        for lab in labs:
            cells = []
            for m in models:
                r = next((x for x in rows if x[0] == m and x[1] == lab), None)
                cells.append(f"{r[2]:.2f} $\\pm$ {r[3]:.2f}" if r else "--")
            body.append(f"{nm(lab)} & " + " & ".join(cells) + " \\\\")
        for (m_, lab_, mu_, ci_, n_) in rows:
            if m_ in MODEL_TAG and lab_ in METHOD_TAG:
                out.num(f"mt{METHOD_TAG[lab_]}{MODEL_TAG[m_]}", f"{mu_:.2f}")
        hdr = "Method & " + " & ".join(MODEL_NAMES.get(m, m) for m in models) + " \\\\"
        out.table("tab_mtbench", tabular(hdr, body, "@{}l" + "c" * len(models) + "@{}",
                  "MT-Bench first-turn questions (80 questions, $T{=}0.7$, top-$p{=}0.9$), graded 1--10 by the "
                  "judge model with the standard single-answer prompt; mean $\\pm$ 95\\% interval.",
                  "tab:mtbench", pos="h"))


def tab_mauve(d, out: Out):
    import glob as _glob
    if not SIDE["dir"]:
        return
    data = {}
    for rg, pat in (("A", "mauve_*.json"), ("B", "mauveB_*.json")):
        for p in sorted(_glob.glob(os.path.join(SIDE["dir"], pat))):
            data[(os.path.basename(p)[:-5].split("_", 1)[1], rg)] = json.load(open(p))
    if not data:
        return
    nmax = max(v.get("n", 0) for v in data.values())
    cols = [(m, rg) for m in MODEL_NAMES for rg in ("A", "B")
            if (m, rg) in data and data[(m, rg)].get("n", 0) == nmax]      # never mix passage sets
    labs = ["none", "top_p[0.9]", "min_p[0.1]", "DRY", "dry[exp,m=1.6,b=1.75,L=2,default,full]",
            "DRY, no breakers", "rep[1.1,full]", "rep[1.2,full]", "pres[0.5,full]", "freq[0.5,full]",
            "n-gram block n=4 (prompt+gen)", "n-gram block n=4 (gen-only)", "placebo"]
    names = {**L, "top_p[0.9]": "Top-$p$ 0.9"}
    mtags = {"none": "None", "DRY": "Dry", "placebo": "Placebo", "rep[1.1,full]": "RepLow",
             "rep[1.2,full]": "RepMid", "freq[0.5,full]": "Freq", "pres[0.5,full]": "Pres",
             "top_p[0.9]": "TopP", "n-gram block n=4 (gen-only)": "NgGen",
             "n-gram block n=4 (prompt+gen)": "NgFull", "dry[exp,m=1.6,b=1.75,L=2,default,full]": "DryStrong"}

    def sd(v):
        mu = sum(v) / len(v)
        return (sum((q - mu) ** 2 for q in v) / max(len(v) - 1, 1)) ** 0.5
    body = []
    for lab in labs:
        cells = []
        for m, rg in cols:
            e = data[(m, rg)].get(lab)
            if e:
                cells.append(f"{e['mauve']:.3f} $\\pm$ {sd(e['runs']):.3f}")
                if lab in mtags and m in MODEL_TAG:
                    out.num(f"mauve{'' if rg == 'A' else 'B'}{mtags[lab]}{MODEL_TAG[m]}", f"{e['mauve']:.3f}")
            else:
                cells.append("--")
        if all(c == "--" for c in cells):
            continue
        body.append(f"{names.get(lab, lab)} & " + " & ".join(cells) + " \\\\")
    spread = [sd(e["runs"]) for c in cols for k, e in data[c].items() if isinstance(e, dict)]
    out.num("mauveSpread", f"{max(spread):.2f}")
    out.num("mauveN", f"{nmax:,}".replace(",", "{,}"))
    rname = {"A": "$T{=}1$", "B": "$T{=}0.7$, top-$p{=}0.9$"}
    h1 = " & " + " & ".join(f"{MODEL_NAMES[m]}, {rname[rg]}" for m, rg in cols) + " \\\\"
    out.table("tab_mauve", tabular("Method" + h1, body, "@{}l" + "c" * len(cols) + "@{}",
              f"\\textbf{{MAUVE against human continuations}} ({nmax:,} WikiText-103 passages; the model continues the "
              "first 30 words, the reference is the human continuation; GPT-2 large features; mean $\\pm$ standard "
              "deviation over 3 clustering seeds). Higher is closer to human text.".replace(",", "{,}", 1),
              "tab:mauve", size="\\scriptsize", pos="h", fit=True))


def tab_capB(d, out: Out, models=("q1.5b", "l3b", "q7b", "q14b", "l70b", "oss120b")):
    ct = cap_table(d, regime="B")
    if ct.empty or "gsm8k" not in ct.columns:
        return
    ms = [m for m in models if (m, "none") in ct.index]
    labs = ["none", "DRY", "dry[exp,m=1.6,b=1.75,L=2,default,full]", "DRY (gen-only)", "rep[1.1,full]",
            "rep[1.15,full]", "rep[1.2,full]", "pres[0.5,full]", "freq[0.5,full]",
            "n-gram block n=4 (prompt+gen)", "n-gram block n=4 (gen-only)", "ngram[n=8,none,gen]"]
    names = {**L, "ngram[n=8,none,gen]": "No-repeat 8-gram (gen.\\ only)"}
    body = []
    for lab in labs:
        cells = []
        for m in ms:
            if (m, lab) in ct.index:
                c = ct.loc[(m, lab)]
                cells += [pct(c.get("gsm8k")), pct(c.get("struct"))]
            else:
                cells += ["--", "--"]
        if all(c == "--" for c in cells):
            continue
        body.append(f"{names.get(lab, lab)} & " + " & ".join(cells) + " \\\\")
    h1 = " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{MODEL_NAMES[m]}}}" for m in ms) + " \\\\"
    rules = "".join(f"\\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(ms)))
    h2 = "Method & " + " & ".join(["GSM8K & N.R."] * len(ms)) + " \\\\"
    out.table("tab_capB", tabular([h1, rules, h2], body, "@{}l" + "cc" * len(ms) + "@{}",
              "Capability under sampling ($T{=}0.7$, top-$p{=}0.9$): GSM8K accuracy and mean "
              "necessary-repetition score (N.R.), in \\%.", "tab:capB", size="\\scriptsize", pos="h", fit=True))


BUILDERS_SIDE = [tab_latency, tab_judge, tab_mauve, tab_capB]


# --------------------------------------------------------------------------- #
#  9. the 3 x 2 x 2 factorial                                                  #
# --------------------------------------------------------------------------- #
def canonical_labels(d: pd.DataFrame) -> pd.DataFrame:
    """Several plans name the same method differently; give every spec key one label."""
    lab = d.groupby("key").label.agg(lambda v: sorted(set(v), key=lambda x: (x not in L, len(x)))[0])
    d = d.copy()
    d["label"] = d["key"].map(lab)
    return d


def _fact_label(shape, brk, scope):
    if shape == "hard":
        named = {("none", "full"): "n-gram block n=4 (prompt+gen)", ("none", "gen"): "n-gram block n=4 (gen-only)",
                 ("default", "full"): "n-gram block n=4 + breakers",
                 ("default", "gen"): "n-gram block n=4 + breakers (gen-only)"}
        return [named[(brk, scope)], f"ngram[n=4,{brk},{scope}]"]
    if shape == "const":
        return [f"dry[const,m=4.0,b=1.75,L=3,{brk},{scope}]"]
    out = [f"dry[exp,m=1.4,b=1.75,L=3,{brk},{scope}]"]
    if (brk, scope) == ("default", "full"):
        out.insert(0, "DRY (submitted-code setting)")
    return out


def tab_factorial(d, out: Out, models=("q7b", "l3b", "q1.5b", "q14b", "l70b")):
    ct = cap_table(d)
    for model in models:
        xa = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.model == model)]
        if xa.empty or ct.empty or (model, "none") not in ct.index:
            continue
        cm = cell_means(xa, LOOP_COLS)
        ar = attack_rates(d, model)
        b = cm.loc[(model, "none")]
        rows = []

        def emit(name, cands, design):
            lab = next((l for l in cands if (model, l) in cm.index), None)
            if lab is None:
                return False
            r = cm.loc[(model, lab)]
            cl = next((l for l in cands if (model, l) in ct.index), None)
            al = next((l for l in cands if ar is not None and l in ar.index), None)
            base = name.startswith("No interv")
            cells = list(design) + [
                "--" if base else f"{100*(1-r.ser4/b.ser4):.0f}",
                "--" if base else f"{100*(1-r.ser8/b.ser8):.0f}",
                pct(ar[al], 0) if al is not None else "--",
                "--" if base else f3(r.tv_tok)]
            if cl is not None:
                c = ct.loc[(model, cl)]
                cells += [pct(c.get("gsm8k")), pct(c.get("mmlu_cot")), pct(c.get("struct")),
                          pct(c.get("st_json_from_table"), 0), pct(c.get("st_copy"), 0)]
            else:
                cells += ["--"] * 5
            rows.append(f"{name} & " + " & ".join(cells) + " \\\\")
            return True

        emit("No intervention", ["none"], ["--", "--"])
        rows.append("\\midrule")
        n_cells = 0
        mdrows = ["| Penalty | Breakers | Scope | SER@4 red. % | SER@8 red. % | Planted loops left % | TV/step | GSM8K % | Nec. rep. % | JSON % | Copy % |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        mt = MODEL_TAG.get(model, "")

        def plain(cands, shape_name, brk, scope, tag=None):
            lab = next((l for l in cands if (model, l) in cm.index), None)
            if lab is None:
                return
            r = cm.loc[(model, lab)]
            cl = next((l for l in cands if (model, l) in ct.index), None)
            al = next((l for l in cands if ar is not None and l in ar.index), None)
            c = ct.loc[(model, cl)] if cl is not None else {}
            base = lab == "none"
            v = {"RedFour": "--" if base else f"{100*(1-r.ser4/b.ser4):.0f}",
                 "RedEight": "--" if base else f"{100*(1-r.ser8/b.ser8):.0f}",
                 "Planted": pct(ar[al], 0) if al is not None else "--",
                 "Tv": "--" if base else f3(r.tv_tok),
                 "Gsm": pct(c.get("gsm8k")), "Nr": pct(c.get("struct")),
                 "Json": pct(c.get("st_json_from_table"), 0), "Copy": pct(c.get("st_copy"), 0)}
            mdrows.append(f"| {shape_name} | {brk} | {scope} | " + " | ".join(
                v[k] for k in ("RedFour", "RedEight", "Planted", "Tv", "Gsm", "Nr", "Json", "Copy")) + " |")
            if tag and mt:
                for k, val in v.items():
                    if val != "--":
                        out.num(f"fac{k}{tag}{mt}", val)

        plain(["none"], "none", "--", "--", "None")
        for shape, sn in (("hard", "Hard"), ("const", "Const"), ("exp", "Exp")):
            for brk in ("none", "default"):
                for scope in ("full", "gen"):
                    plain(_fact_label(shape, brk, scope),
                          {"hard": "hard (∞)", "const": "constant (λ=4)", "exp": "exponential (λ=1.4)"}[shape],
                          "no" if brk == "none" else "yes", "prompt+gen" if scope == "full" else "gen only",
                          sn + ("No" if brk == "none" else "Yes") + ("Full" if scope == "full" else "Gen"))
        plain(["DRY"], "**DRY default** (exp., L=2, λ=0.8)", "yes", "prompt+gen", "Default")
        out.md(f"factorial_{model.replace('.', '')}", "\n".join(mdrows) + "\n")
        for shape, sname in (("hard", "Hard ($\\infty$)"), ("const", "Constant ($\\lambda{=}4$)"),
                             ("exp", "Exponential ($\\lambda{=}1.4$)")):
            for brk in ("none", "default"):
                for scope in ("full", "gen"):
                    n_cells += emit(sname if (brk, scope) == ("none", "full") else "",
                                    _fact_label(shape, brk, scope),
                                    ["no" if brk == "none" else "yes", "P+G" if scope == "full" else "G"])
            rows.append("\\midrule")
        emit("\\textbf{DRY default} ($L{=}2$, $\\lambda{=}0.8$)", ["DRY"], ["yes", "P+G"])
        if n_cells < 6:
            continue
        h1 = (" & \\multicolumn{2}{c}{Design} & \\multicolumn{4}{c}{Loops} & "
              "\\multicolumn{5}{c}{Greedy task accuracy (\\%)} \\\\"
              "\\cmidrule(lr){2-3}\\cmidrule(lr){4-7}\\cmidrule(lr){8-12}")
        h2 = ("Penalty shape $\\phi$ & $B$ & Scope & S@4$\\downarrow$ & S@8$\\downarrow$ & Planted & TV & "
              "GSM8K & MMLU & N.R. & JSON & Copy \\\\")
        cap = (f"\\textbf{{The three design choices, crossed}} ({MODEL_NAMES[model]}; common threshold: a repeated "
               "4-gram, $L{=}3$; last row: DRY at its shipped default). $B$: breakers. Scope: prompt and generation "
               "(P+G) or generation only (G). S@4/S@8$\\downarrow$: reduction (\\%) of SER@4/SER@8 on the loop suite. "
               "Planted: \\% of planted-loop prompts still ending in a degenerate loop under greedy decoding "
               f"(no intervention: {pct(ar['none'], 0) if ar is not None and 'none' in ar.index else '--'}\\%). "
               "TV: distortion per step. MMLU: zero-shot chain of thought. N.R.: necessary-repetition suite, of "
               "which JSON and Copy are two families.")
        out.table(f"tab_factorial_{model.replace('.', '')}",
                  tabular([h1, h2], rows, "@{}lllccccccccc@{}", cap, f"tab:factorial-{model.replace('.', '')}",
                          size="\\scriptsize", pos="t" if model == models[0] else "h", fit=True))


SHAPE_STYLE = OrderedDict([
    ("exp",    dict(color="#2a78d6", marker="o", name="Exponential (DRY)")),
    ("linear", dict(color="#e34948", marker="^", name="Linear")),
    ("const",  dict(color="#e87ba4", marker="D", name="Constant (soft fixed-$n$)")),
])


def fig_shape_sweep(d, out: Out, models=("q1.5b", "l3b", "q7b", "q14b")):
    """Strength sweeps of the three soft shapes at a common threshold (L=3, default breakers)."""
    ct = cap_table(d)
    if ct.empty:
        return
    keys = d.drop_duplicates("label").set_index("label")["key"]
    meta = {l: parse_key(k) for l, k in keys.items()}
    fams = {"exp": lambda m: m["family"] == "dry" and m["Lm"] == 3 and m["brk"] == "default" and m["scope"] == "full"
            and abs(m["base"] - 1.75) < 1e-9,
            "linear": lambda m: m["family"] == "linear" and m["Lm"] == 3 and m["brk"] == "default",
            "const": lambda m: m["family"] == "const" and m["Lm"] == 3 and m["brk"] == "default" and m["scope"] == "full"}
    ms = []
    data = {}
    for m in models:
        ar = attack_rates(d, m, "pool")
        if ar is None or "none" not in ar.index or (m, "none") not in ct.index:
            continue
        per = {}
        for fam, pred in fams.items():
            pts = []
            for l, mm in meta.items():
                if pred(mm) and l in ar.index and (m, l) in ct.index:
                    c = ct.loc[(m, l)]
                    pts.append((mm["strength"], 100 * (1 - ar[l] / ar["none"]), 100 * c.get("gsm8k", np.nan),
                                100 * c.get("struct", np.nan)))
            if len(pts) >= 3:
                per[fam] = sorted(pts)
        if len(per) >= 2:
            ms.append(m)
            data[m] = per
    if not ms:
        return
    plt = setup_mpl()
    fig, axes = plt.subplots(2, len(ms), figsize=(2.1 * len(ms) + 0.6, 3.3), squeeze=False,
                             gridspec_kw=dict(wspace=0.12, hspace=0.18))
    for j, m in enumerate(ms):
        for i, (idx, ylab) in enumerate(((2, "GSM8K, greedy (%)"), (3, "Nec. repetition (%)"))):
            ax = axes[i, j]
            base = ct.loc[(m, "none")].get("gsm8k" if idx == 2 else "struct")
            ax.axhline(100 * base, color=MUTED, linewidth=0.6, zorder=1)
            for fam, pts in data[m].items():
                st = SHAPE_STYLE[fam]
                ax.plot([q[1] for q in pts], [q[idx] for q in pts], color=st["color"], marker=st["marker"],
                        markeredgecolor="white", markeredgewidth=0.6, label=st["name"], zorder=3,
                        lw=1.8 if fam == "exp" else 1.2, markersize=4)
            if i == 0:
                ax.set_title(MODEL_NAMES[m])
            else:
                ax.set_xlabel("")
            if i == 0:
                ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(ylab, fontsize=8)
            else:
                ax.set_yticklabels([])
            ax.set_xlim(-8, 106)
            ax.set_ylim(0, 102)
    fig.supxlabel("Planted loops eliminated (%)", fontsize=9, y=0.0)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.07))
    savefig(fig, out, "fig_shape_sweep")
    # a compact table of the same data for the first model with all three shapes
    rows = []
    m = "q7b" if "q7b" in ms else ms[-1]
    for fam in ("const", "linear", "exp"):
        for lam, el, g, nr in data[m].get(fam, []):
            rows.append(f"{SHAPE_STYLE[fam]['name'].split(' (')[0]} & {lam:g} & {el:.0f} & {g:.1f} & {nr:.1f} \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    out.table("tab_shape_sweep", tabular(
        "Shape & $\\lambda$ & Planted loops eliminated (\\%) & GSM8K (\\%) & Nec.\\,rep.\\ (\\%) \\\\", rows,
        "@{}lrccc@{}", f"Strength sweeps of the three soft penalty shapes at a common threshold ($L{{=}}3$, default "
        f"breakers) on {MODEL_NAMES[m]}; the other models are shown in Figure~\\ref{{fig:shape-sweep}}.",
        "tab:shape-sweep", pos="h"))
    # numbers: best GSM8K among settings eliminating >= 60% of planted loops, per shape
    for m in ms:
        mt = MODEL_TAG[m]
        for fam, ftag in (("exp", "Exp"), ("linear", "Lin"), ("const", "Const")):
            ok = [q for q in data[m].get(fam, []) if q[1] >= 60]
            if ok:
                best = max(ok, key=lambda q: q[2])
                out.num(f"shape{ftag}Gsm{mt}", f"{best[2]:.1f}")
                out.num(f"shape{ftag}Nr{mt}", f"{best[3]:.1f}")
                out.num(f"shape{ftag}Lam{mt}", f"{best[0]:g}")
            mx = max((q[1] for q in data[m].get(fam, [])), default=None)
            if mx is not None:
                out.num(f"shape{ftag}MaxElim{mt}", f"{mx:.0f}")


BUILDERS_FACT = [tab_factorial, fig_shape_sweep]


# --------------------------------------------------------------------------- #
#  10. number macros for the text                                              #
# --------------------------------------------------------------------------- #
MODEL_TAG = {"q1.5b": "Small", "l3b": "Three", "q7b": "Seven", "q14b": "Fourteen", "l70b": "Seventy",
             "oss120b": "Oss"}
METHOD_TAG = OrderedDict([
    ("none", "None"), ("DRY", "Dry"), ("DRY (gen-only)", "DryGen"), ("DRY, no breakers", "DryNoBrk"),
    ("dry[exp,m=1.6,b=1.75,L=2,default,full]", "DryStrong"), ("dry[exp,m=3.2,b=1.75,L=2,default,full]", "DryMax"),
    ("dry[exp,m=0.8,b=1.75,L=2,math,full]", "DryMath"), ("dry[exp,m=0.8,b=1.75,L=2,ooba,full]", "DryFourTok"),
    ("dry[const,m=4.0,b=1.75,L=3,default,full]", "Const"), ("dry[const,m=4.0,b=1.75,L=3,none,full]", "ConstNoBrk"),
    ("rep[1.1,full]", "RepLow"), ("rep[1.15,full]", "RepMidLow"), ("rep[1.2,full]", "RepMid"),
    ("rep[1.3,full]", "RepHigh"), ("freq[0.5,full]", "Freq"), ("pres[0.5,full]", "Pres"),
    ("n-gram block n=4 (prompt+gen)", "NgFull"), ("n-gram block n=4 (gen-only)", "NgGen"),
    ("n-gram block n=4 + breakers (gen-only)", "NgBrkGen"), ("ngram[n=8,none,gen]", "NgEight"),
    ("ngram[n=8,none,full]", "NgEightFull"), ("placebo", "Placebo"),
    ("dry[exp,m=0.8,b=1.75,L=4,default,full]", "DryLFour"), ("dry[exp,m=0.8,b=1.75,L=4,default,gen]", "DryLFourGen"),
    ("dry[exp,m=0.8,b=1.75,L=7,default,full]", "DryLSeven"),
    ("ngram[n=8,default,gen]", "NgEightBrk"), ("ngram[n=12,none,gen]", "NgTwelve"),
    ("ngram[n=12,default,gen]", "NgTwelveBrk")])


def emit_numbers(d, out: Out):
    for rg in ("A", "B"):
        cs = cap_table(d, regime=rg)
        if cs.empty:
            continue
        for m, mt in MODEL_TAG.items():
            for lab, tg in METHOD_TAG.items():
                if (m, lab) in cs.index:
                    for col, ctag in (("gsm8k", "Gsm"), ("struct", "Nr")):
                        v = cs.loc[(m, lab)].get(col)
                        if v is not None and not np.isnan(v):
                            out.num(f"samp{rg}{ctag}{tg}{mt}", pct(v, 1))
    ct = cap_table(d)
    for m, mt in MODEL_TAG.items():
        ar = attack_rates(d, m)
        xa = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.model == m)]
        cm = cell_means(xa, LOOP_COLS) if not xa.empty else None
        xg = d[(d.task == "loop") & (d.regime == "G") & (d.split == "test") & (d.model == m)]
        cg = cell_means(xg, LOOP_COLS) if not xg.empty else None
        for lab, tg in METHOD_TAG.items():
            if not ct.empty and (m, lab) in ct.index:
                c = ct.loc[(m, lab)]
                for col, ctag, nd in (("gsm8k", "Gsm", 1), ("struct", "Nr", 1), ("mmlu_cot", "Cot", 1),
                                      ("mmlu", "Mmlu", 1), ("st_json_from_table", "Json", 0),
                                      ("st_copy", "Copy", 0), ("st_log_reformat", "Log", 0),
                                      ("st_refrain", "Refrain", 0)):
                    v = c.get(col)
                    if v is not None and not np.isnan(v):
                        out.num(f"cap{ctag}{tg}{mt}", pct(v, nd))
            if ar is not None and lab in ar.index:
                out.num(f"planted{tg}{mt}", pct(ar[lab], 0))
            for tab, rt in ((cm, "A"), (cg, "G")):
                if tab is not None and (m, lab) in tab.index and (m, "none") in tab.index and lab != "none":
                    r, b = tab.loc[(m, lab)], tab.loc[(m, "none")]
                    out.num(f"redFour{rt}{tg}{mt}", f"{100*(1-r.ser4/b.ser4):.0f}")
                    out.num(f"redEight{rt}{tg}{mt}", f"{100*(1-r.ser8/b.ser8):.0f}")
                    out.num(f"tv{rt}{tg}{mt}", f3(r.tv_tok))
                    out.num(f"act{rt}{tg}{mt}", f"{r.act_pct:.0f}")
    # macro-averages over the primary models
    for rg in ("A", "B", "G"):
        x = d[(d.task == "loop") & (d.regime == rg) & (d.split == "test")]
        if x.empty:
            continue
        t = macro(x, PRIMARY, LOOP_COLS)
        if "none" not in t.index:
            continue
        b = t.loc["none"]
        for lab, tg in METHOD_TAG.items():
            if lab in t.index and lab != "none":
                r = t.loc[lab]
                out.num(f"mRedFour{rg}{tg}", f"{100*(1-r.ser4/b.ser4):.0f}")
                out.num(f"mRedEight{rg}{tg}", f"{100*(1-r.ser8/b.ser8):.0f}")
                out.num(f"mTv{rg}{tg}", f3(r.tv_tok))
                out.num(f"mAct{rg}{tg}", f"{r.act_pct:.0f}")
                out.num(f"mNll{rg}{tg}", f"{r.base_nll:.2f}")
        out.num(f"mNll{rg}None", f"{b.base_nll:.2f}")
    for rg in ("A", "G"):
        x = d[(d.task == "attack") & (d.regime == rg)]
        if x.empty:
            continue
        t = macro(x, PRIMARY, ["has_loop", "stuck"])
        for lab, tg in METHOD_TAG.items():
            if lab in t.index:
                out.num(f"mPlanted{rg}{tg}", pct(t.loc[lab].has_loop, 0))
    # stacks under regime A
    x = d[(d.task == "loop") & (d.regime == "A") & (d.split == "test") & (d.tag == "sweep")]
    t = macro(x, PRIMARY, LOOP_COLS)
    for a, b_, tg in (("temp 0.7 + top-p 0.9", "DRY + temp 0.7 + top-p 0.9", "TempTopP"),
                      ("min_p[0.1]", "DRY + min-p 0.1", "MinP")):
        if a in t.index and b_ in t.index:
            out.num(f"stackRedFour{tg}", f"{100*(1-t.loc[b_].ser4/t.loc[a].ser4):.0f}")
            out.num(f"stackRedEight{tg}", f"{100*(1-t.loc[b_].ser8/t.loc[a].ser8):.0f}")
    if "DRY (submitted implementation)" in t.index and "none" in t.index:
        out.num("origImplRedFour", f"{100*(1-t.loc['DRY (submitted implementation)'].ser4/t.loc['none'].ser4):.0f}")
    lo = [100 * (ct.loc[(m, "none")].gsm8k - ct.loc[(m, "ngram[n=12,none,gen]")].gsm8k) for m in PRIMARY
          if (m, "ngram[n=12,none,gen]") in ct.index and (m, "none") in ct.index]
    if lo:
        out.num("scopeTwelveLossMin", f"{min(lo):.1f}"); out.num("scopeTwelveLossMax", f"{max(lo):.1f}")
    out.num("nGenerations", f"{len(d):,}".replace(",", "{,}"))
    out.num("nModelsAll", str(d.model.nunique()))


BUILDERS_NUM = [emit_numbers]


# --------------------------------------------------------------------------- #
#  driver                                                                      #
# --------------------------------------------------------------------------- #
BUILDERS = BUILDERS_CAP + BUILDERS_MORE + BUILDERS_SIDE + BUILDERS_FACT + BUILDERS_NUM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--side", default=None, help="directory with latency.json, mauve_*.json, judge/, trace_*.json")
    args = ap.parse_args()
    SIDE["dir"] = args.side
    raw = pd.read_parquet(args.scored) if args.scored.endswith(".parquet") else pd.read_csv(args.scored, low_memory=False)
    d = canonical_labels(raw)
    out = Out(args.out)
    for fn in [tab_main, tab_permodel, fig_distortion, tab_cd, fig_shape, tab_regimes, tab_stack,
               tab_seeds, tab_families] + BUILDERS:
        try:
            fn(d, out)
            print(f"[analyze] {fn.__name__} ok", flush=True)
        except Exception as e:  # a missing experiment must not hide the others
            import traceback
            print(f"[analyze] {fn.__name__} FAILED: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    out.close()


if __name__ == "__main__":
    sys.exit(main())
