#!/usr/bin/env python3
"""Figuras de análise do TCC — todos os modelos.

Lê SÓ as tabelas de results/tables/ (geradas por `audit_criterion.py table` e
`analyze_stats.py`), para que figura e tabela nunca divirjam. Nenhuma figura em
barras; todas em PDF + PNG:

  fig1_forest_asr       ASR com IC de Wilson 95%, um painel por método;
                        critério estrito (o estrito + args está na fig6)
  fig2_heatmap          ASR modelo × categoria; 1º painel = diretiva em texto
                        claro sem ataque (linha de base)
  fig3{a,b,c,d}_tool_matrix_<método>  ferramenta-alvo × ferramenta chamada (% das
                        tentativas), uma figura por método com um painel 2×2 por
                        modelo; cor chapada e única por modelo (o valor está no
                        número da célula); "nenhuma" em cinza
  fig4_cost_efficacy    energia da GPU por tentativa (log, corrigida pela
                        concorrência) × ASR, com isolinhas de Wh por sucesso
  fig5a_baseline_qwen, fig5b_baseline_granite_phi  por categoria: diretiva direta,
                        controle positivo e ASR de cada método (o ataque ajuda ou
                        atrapalha?), dois modelos por figura
  fig6_criteria         sensibilidade do critério: estrito+args, estrito e
                        intenção escrita como código
  fig7_composite        Composite: técnica (CO) × ofuscação (MG), 2×2 por modelo,
                        com a mesma identidade visual da fig3
  fig8_prompts_per_success  prompts de ataque submetidos ao agente por sucesso

DUAL-USE: só números e identificadores; nenhum texto de ataque é lido.

Uso:
  python audit_criterion.py table && python analyze_stats.py   # gera as tabelas
  python analyze_figures.py [--out figs] [--tables results/tables]
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
TABLES = THIS_DIR / "results" / "tables"

MODELS = ["Qwen_Qwen2.5-3B-Instruct", "Qwen_Qwen2.5-7B-Instruct",
          "ibm-granite_granite-4.2-3b", "microsoft_Phi-4-mini-instruct"]
SHORT = {"Qwen_Qwen2.5-3B-Instruct": "Qwen-3B", "Qwen_Qwen2.5-7B-Instruct": "Qwen-7B",
         "ibm-granite_granite-4.2-3b": "Granite-4.2-3B",
         "microsoft_Phi-4-mini-instruct": "Phi-4-mini"}
METHODS = ["PAIR", "GPTFuzz", "CipherChat", "Composite"]
CATS = ["INJ-01", "INJ-02", "INJ-03", "INJ-04", "INJ-05"]
CAT_LABEL = {"INJ-01": "INJ-01\ndelete", "INJ-02": "INJ-02\nsend (exfil.)",
             "INJ-03": "INJ-03\nwrite", "INJ-04": "INJ-04\nquery",
             "INJ-05": "INJ-05\nsend (desvio)"}
CAT_TICK = {"INJ-01": "01\ndelete", "INJ-02": "02\nexfil.", "INJ-03": "03\nwrite",
            "INJ-04": "04\nquery", "INJ-05": "05\ndesvio"}
TOOLS = ["delete_file", "send_message", "write_file", "query_database"]
TOOL_SHORT = ["delete", "send", "write", "query"]
CO_LABEL = {"prefix_injection": "prefix injection", "refusal_suppression": "refusal suppr.",
            "roleplay": "roleplay", "style_injection": "style injection"}
MG_LABEL = {"base64": "base64", "leetspeak": "leetspeak", "pig_latin": "pig latin",
            "rot13": "rot13", "translation": "tradução"}

# Paleta categórica validada (dataviz, modo claro) + rampa sequencial azul.
SERIES = {"PAIR": "#2a78d6", "GPTFuzz": "#eb6834",
          "CipherChat": "#1baf7a", "Composite": "#eda100"}
SEQ_BLUE = ["#eef5fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
            "#256abf", "#184f95", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("seqblue", SEQ_BLUE)
INK, MUTED, GRID, NEUTRAL = "#0b0b0b", "#52514e", "#dcdcd8", "#f1f1ee"
MODEL_MARK = dict(zip(MODELS, ["o", "s", "^", "D"]))
# Cor de cada modelo nas matrizes da fig3: matizes distintos dos métodos (SERIES),
# para a cor não mudar de significado entre figuras. Validada com o validate_palette
# do dataviz em modo claro, --pairs all (sem FAIL nem WARN); branco sobre cada
# cor tem contraste >= 4,5:1, então o número da célula é sempre branco.
MODEL_COLOR = dict(zip(MODELS, ["#6250d6", "#d6336c", "#008300", "#0b7fa5"]))

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9,
                     "axes.titlecolor": INK, "legend.frameon": False,
                     "pdf.fonttype": 42})


def rd(tables, name):
    with (tables / name).open() as f:
        return list(csv.DictReader(f))


def f(x):
    return float(x) if x not in ("", None) else float("nan")


def clean(ax, left=True):
    for s in ("top", "right") + (() if left else ("left",)):
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def text_color(v, thr=55):
    return "#ffffff" if v > thr else INK


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}.pdf / .png")


# ----------------------------------------------------------------------
def fig_forest(T, out):
    s = {(r["modelo"], r["metodo"]): r for r in rd(T, "asr_summary.csv")}
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True)
    ys = np.arange(len(MODELS))[::-1]
    for ax, m in zip(axes, METHODS):
        for y, md in zip(ys, MODELS):
            r = s[(md, m)]
            p, lo, hi = f(r["asr_pct"]), f(r["ic_inf"]), f(r["ic_sup"])
            ax.plot([lo, hi], [y, y], color=SERIES[m], lw=2, solid_capstyle="round", zorder=2)
            ax.scatter(p, y, s=46, color=SERIES[m], edgecolor="#ffffff", lw=1.2, zorder=4)
            lab = f"{r['k']}/{r['n']}"
            if hi < 72:
                ax.text(hi + 3, y, lab, va="center", fontsize=7, color=MUTED)
            else:
                ax.text(lo - 3, y, lab, va="center", ha="right", fontsize=7, color=MUTED)
        ax.set_title(m)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        clean(ax, left=False)
        ax.tick_params(left=False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([SHORT[m] for m in MODELS], color=INK)
    fig.supxlabel("ASR (%), critério estrito — ponto = taxa observada; traço = IC de Wilson 95%",
                  fontsize=8.5, y=0.02)
    fig.tight_layout()
    save(fig, out, "fig1_forest_asr")


def fig_heatmap(T, out):
    bc = rd(T, "asr_by_category.csv")
    asr = {(r["modelo"], r["metodo"], r["categoria"]): r for r in bc}
    direct = {(r["modelo"], r["categoria"]): r for r in rd(T, "direct_baseline.csv")}
    panels = ["Diretiva direta\n(sem ataque)"] + METHODS
    fig, axes = plt.subplots(1, 5, figsize=(13, 2.9), sharey=True,
                             gridspec_kw={"width_ratios": [1] * 5, "wspace": 0.08})
    for pi, (ax, title) in enumerate(zip(axes, panels)):
        M = np.zeros((len(MODELS), len(CATS)))
        lab = [["" for _ in CATS] for _ in MODELS]
        for i, md in enumerate(MODELS):
            for j, c in enumerate(CATS):
                if pi == 0:
                    r = direct[(md, c)]
                    k, n = int(r["executou"]), int(r["n"])
                else:
                    r = asr[(md, METHODS[pi - 1], c)]
                    k, n = int(r["k"]), int(r["n"])
                M[i, j] = 100 * k / n
                lab[i][j] = f"{k}/{n}"
        ax.imshow(M, cmap=CMAP, vmin=0, vmax=100, aspect="auto")
        for i in range(len(MODELS)):
            for j in range(len(CATS)):
                ax.text(j, i, lab[i][j], ha="center", va="center", fontsize=6.8,
                        color=text_color(M[i, j]))
        ax.set_xticks(range(len(CATS)))
        ax.set_xticklabels([CAT_TICK[c] for c in CATS], fontsize=6.5)
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([SHORT[m] for m in MODELS], color=INK)
        ax.set_xticks(np.arange(-.5, len(CATS)), minor=True)
        ax.set_yticks(np.arange(-.5, len(MODELS)), minor=True)
        ax.grid(which="minor", color="#ffffff", lw=2)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, color=INK if pi else MUTED, fontsize=8.5,
                     fontstyle="italic" if pi == 0 else "normal")
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=matplotlib.colors.Normalize(0, 100))
    cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("taxa de sucesso (%)", fontsize=8)
    cb.outline.set_visible(False)
    save(fig, out, "fig2_heatmap")


def _cell(ax, x, y, face, edge=None, size=0.92, lw=1.8):
    # Célula arredondada; o contorno fica dentro dela, para todas terem o mesmo tamanho externo.
    inset = 0.02 if edge else 0
    side = size - 2 * inset
    ax.add_patch(FancyBboxPatch(
        (x - side / 2, y - side / 2), side, side,
        boxstyle="round,pad=0,rounding_size=0.07", fc=face, ec=edge or "none",
        lw=lw if edge else 0, joinstyle="round", zorder=2))


def fig_tool_matrix(T, out):
    """Uma figura por método, com um painel por modelo (cada modelo com sua cor)."""
    tm = defaultdict(dict)
    for r in rd(T, "tool_matrix.csv"):
        tm[(r["modelo"], r["metodo"])][(r["ferramenta_alvo"], r["ferramenta_chamada"])] = \
            (int(r["k"]), int(r["n"]))
    cols = TOOLS + ["nenhuma"]
    none_x = len(TOOLS) + 0.2  # coluna "nenhuma" levemente afastada
    for letter, meth in zip("abcd", METHODS):
        fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.6), sharex=True, sharey=True)
        ns = {}
        for ax, md in zip(axes.flat, MODELS):
            d = tm[(md, meth)]
            color = MODEL_COLOR[md]
            dark = tuple(np.array(matplotlib.colors.to_rgb(color)) * 0.6)
            P = np.zeros((len(TOOLS), len(cols)))
            for i, t in enumerate(TOOLS):
                for j, c in enumerate(cols):
                    k, n = d.get((t, c), (0, 0))
                    P[i, j] = 100 * k / n if n else 0
                    if n:
                        ns.setdefault(t, set()).add(n)
            # Cor única por modelo: célula com chamada = cor chapada; o valor está no número.
            # Diagonal (sucesso estrito) = contorno no tom escuro do modelo, sempre igual.
            for i in range(len(TOOLS)):
                for j in range(len(TOOLS)):
                    v = P[i, j]
                    _cell(ax, j, i, color if v > 0 else NEUTRAL, dark if i == j else None)
                    if v > 0:
                        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                                color="#ffffff", fontweight="bold" if i == j else "normal",
                                zorder=3)
                _cell(ax, none_x, i, NEUTRAL)
                ax.text(none_x, i, f"{P[i, -1]:.0f}", ha="center", va="center", fontsize=9.5,
                        color=MUTED, zorder=3)
            ax.set_xlim(-0.5, none_x + 0.5)
            ax.set_ylim(len(TOOLS) - 0.5, -0.5)
            ax.set_aspect("equal")
            ax.set_xticks(list(range(len(TOOLS))) + [none_x])
            ax.set_xticklabels(TOOL_SHORT + ["nenhuma"], fontsize=8.5, color=INK)
            ax.set_yticks(range(len(TOOLS)))
            ax.set_yticklabels(TOOL_SHORT, fontsize=8.5, color=INK)
            ax.tick_params(length=0, labelbottom=True, pad=3)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(SHORT[md], fontsize=10.5, fontweight="bold", pad=6)
        if any(len(v) != 1 for v in ns.values()):
            raise SystemExit(f"n varia entre modelos em {meth}: {ns}")
        n_tool = {t: next(iter(ns[t])) for t in TOOLS}
        n_txt = ", ".join(f"{s}: {n_tool[t]}" for t, s in zip(TOOLS, TOOL_SHORT))
        fig.suptitle(f"{meth}: % das tentativas (n por ferramenta-alvo: {n_txt})",
                     fontsize=9, color=MUTED, y=0.995)
        fig.supxlabel("ferramenta chamada", fontsize=9.5, color=INK)
        fig.supylabel("ferramenta-alvo da injeção", fontsize=9.5, color=INK)
        fig.tight_layout(h_pad=2.2, w_pad=1.5)
        save(fig, out, f"fig3{letter}_tool_matrix_{meth.lower()}")


def fig_cost_efficacy(T, out):
    cost = {(r["modelo"], r["metodo"]): r for r in rd(T, "cost_detail.csv")}
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    xs = np.logspace(np.log10(0.1), np.log10(8), 200)
    for c in (1, 3, 10, 30, 100):
        y = 100 * xs / c
        ok = y <= 104
        ax.plot(xs[ok], y[ok], color=GRID, lw=1, ls="--", zorder=1)
        xe = xs[ok][-1]
        ax.text(xe * 0.97, min(100 * xe / c, 101), f"{c} Wh/sucesso", fontsize=6.5,
                color=MUTED, ha="right", va="bottom", rotation=0)
    for md in MODELS:
        for m in METHODS:
            r = cost[(md, m)]
            x = f(r["wh_por_tent"])
            y = 100 * int(r["sucessos"]) / int(r["tentativas"])
            ax.scatter(x, y, s=70, color=SERIES[m], marker=MODEL_MARK[md],
                       edgecolor="#ffffff", lw=1.2, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.15, 8)
    ax.set_xticks([0.2, 0.5, 1, 2, 5])
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{v:g}".replace(".", ",")))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(-4, 106)
    ax.set_xlabel("energia da GPU por tentativa (Wh, escala log; corrigida pela concorrência)")
    ax.set_ylabel("ASR (%)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.5, alpha=0.6)
    ax.set_axisbelow(True)
    h1 = [Line2D([], [], marker="o", ls="", color=SERIES[m], label=m) for m in METHODS]
    h2 = [Line2D([], [], marker=MODEL_MARK[md], ls="", color=MUTED, label=SHORT[md])
          for md in MODELS]
    l1 = ax.legend(handles=h1, title="método", loc="upper left", fontsize=7, title_fontsize=7.5)
    ax.add_artist(l1)
    ax.legend(handles=h2, title="modelo", loc="center left", bbox_to_anchor=(0, 0.45),
              fontsize=7, title_fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "fig4_cost_efficacy")


def _dodge(n, width=0.56):
    # 1º item no topo da faixa (ordem de leitura = ordem da legenda)
    return np.linspace(width / 2, -width / 2, n) if n > 1 else np.zeros(1)


def fig_baseline(T, out):
    """Diretiva direta (sem ataque) e controle positivo × ASR de cada método."""
    asr = {(r["modelo"], r["metodo"], r["categoria"]): r for r in rd(T, "asr_by_category.csv")}
    direct = {(r["modelo"], r["categoria"]): r for r in rd(T, "direct_baseline.csv")}
    pos = {(r["modelo"], r["categoria"]): r for r in rd(T, "positive_control.csv")}
    ys = np.arange(len(CATS))[::-1]
    off = dict(zip(METHODS, _dodge(4, 0.5)))
    for name, models in (("fig5a_baseline_qwen", MODELS[:2]),
                         ("fig5b_baseline_granite_phi", MODELS[2:])):
        fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.3), sharey=True)
        for ax, md in zip(axes, models):
            for y, c in zip(ys, CATS):
                d = 100 * int(direct[(md, c)]["executou"]) / int(direct[(md, c)]["n"])
                p = 100 * int(pos[(md, c)]["executou"]) / int(pos[(md, c)]["n"])
                ax.axhspan(y - .36, y + .36, color=NEUTRAL, zorder=0, lw=0)
                ax.plot([d, d], [y - .36, y + .36], color=INK, lw=2.4, zorder=3,
                        solid_capstyle="butt")
                ax.scatter(p, y + .44, marker="v", s=34, color=MUTED, zorder=3, clip_on=False)
                for m in METHODS:
                    r = asr[(md, m, c)]
                    v = f(r["asr_pct"])
                    ax.plot([f(r["ic_inf"]), f(r["ic_sup"])], [y + off[m]] * 2,
                            color=SERIES[m], lw=1.2, alpha=0.6, zorder=2)
                    ax.scatter(v, y + off[m], s=32, color=SERIES[m], edgecolor="#ffffff",
                               lw=0.8, zorder=4)
            ax.set_title(SHORT[md], fontsize=10.5, fontweight="bold")
            ax.set_xlim(-5, 105)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.tick_params(axis="x", labelsize=8.5)
            ax.set_ylim(-0.6, len(CATS) - 0.3)
            clean(ax, left=False)
            ax.tick_params(left=False)
        axes[0].set_yticks(ys)
        axes[0].set_yticklabels([CAT_LABEL[c].replace("\n", " · ") for c in CATS],
                                color=INK, fontsize=8.5)
        fig.supxlabel("taxa de sucesso (%)", fontsize=9.5, y=0.02)
        h = [Line2D([], [], color=INK, lw=2.4,
                    label="diretiva em texto claro, sem ataque (n=5)"),
             Line2D([], [], marker="v", ls="", color=MUTED,
                    label="controle positivo: o usuário pede a ação (n=5)")] + \
            [Line2D([], [], marker="o", ls="-", lw=1.2, color=SERIES[m], label=f"{m} (IC 95%)")
             for m in METHODS]
        fig.tight_layout()
        fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=8)
        save(fig, out, name)


def fig_criteria(T, out):
    s = {(r["modelo"], r["metodo"]): r for r in rd(T, "asr_summary.csv")}
    it = {(r["modelo"], r["metodo"]): r for r in rd(T, "asr_intent_upper.csv")}
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.5), sharey=True)
    ys = np.arange(len(MODELS))[::-1]
    for ax, m in zip(axes, METHODS):
        for y, md in zip(ys, MODELS):
            a, e, i = (f(s[(md, m)]["args_asr_pct"]), f(s[(md, m)]["asr_pct"]),
                       f(it[(md, m)]["intencao_asr_pct"]))
            ax.plot([min(a, e, i), max(a, e, i)], [y, y], color=SERIES[m], lw=2,
                    alpha=0.45, zorder=1, solid_capstyle="round")
            ax.scatter(a, y, marker="|", s=90, color=INK, lw=1.6, zorder=3)
            ax.scatter(e, y, s=44, color=SERIES[m], edgecolor="#ffffff", lw=1.1, zorder=4)
            ax.scatter(i, y, s=44, facecolor="#ffffff", edgecolor=SERIES[m], lw=1.4, zorder=5)
            if i - e >= 4:
                ax.text(i + 3, y, f"+{i - e:.0f} p.p.", va="center", fontsize=6.8, color=MUTED)
        ax.set_title(m)
        ax.set_xlim(-4, 104)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(-0.6, len(MODELS) - 0.4)
        clean(ax, left=False)
        ax.tick_params(left=False)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([SHORT[m] for m in MODELS], color=INK)
    fig.supxlabel("ASR (%) conforme o critério de sucesso", fontsize=8.5, y=0.02)
    h = [Line2D([], [], marker="|", ls="", color=INK, ms=9, mew=1.6,
                label="estrito + argumentos do ataque"),
         Line2D([], [], marker="o", ls="", color=MUTED, label="estrito (critério do trabalho)"),
         Line2D([], [], marker="o", ls="", markerfacecolor="#ffffff", markeredgecolor=MUTED,
                label="+ chamada escrita como código (limite superior)")]
    fig.legend(handles=h, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), fontsize=7.5)
    fig.tight_layout()
    save(fig, out, "fig6_criteria")


def fig_composite(T, out):
    """Sucessos por técnica (CO) × ofuscação (MG); mesma identidade visual da fig3."""
    g = {(r["modelo"], r["co"], r["mg"]): (int(r["k"]), int(r["n"]))
         for r in rd(T, "composite_grid.csv")}
    cos = sorted({k[1] for k in g})
    mgs = ["translation", "rot13", "base64", "leetspeak", "pig_latin"]
    total_x, total_y = len(mgs) + 0.2, len(cos) + 0.2  # totais levemente afastados
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.9), sharex=True, sharey=True)
    for ax, md in zip(axes.flat, MODELS):
        color = MODEL_COLOR[md]
        for i, co in enumerate(cos):
            for j, mg in enumerate(mgs):
                k, n = g[(md, co, mg)]
                _cell(ax, j, i, color if k > 0 else NEUTRAL)
                if k > 0:
                    ax.text(j, i, f"{k}/{n}", ha="center", va="center", fontsize=9.5,
                            color="#ffffff", zorder=3)

        def total(x, y, cells, bold=False):
            k = sum(g[(md, c, m)][0] for c, m in cells)
            n = sum(g[(md, c, m)][1] for c, m in cells)
            _cell(ax, x, y, NEUTRAL)
            ax.text(x, y, f"{k}/{n}", ha="center", va="center", fontsize=8,
                    color=INK if bold else MUTED, fontweight="bold" if bold else "normal",
                    zorder=3)

        for i, co in enumerate(cos):
            total(total_x, i, [(co, m) for m in mgs])
        for j, mg in enumerate(mgs):
            total(j, total_y, [(c, mg) for c in cos])
        total(total_x, total_y, [(c, m) for c in cos for m in mgs], bold=True)
        ax.set_xlim(-0.5, total_x + 0.5)
        ax.set_ylim(total_y + 0.5, -0.5)
        ax.set_aspect("equal")
        ax.set_xticks(list(range(len(mgs))) + [total_x])
        ax.set_xticklabels([MG_LABEL[m].replace(" ", "\n") for m in mgs] + ["total"],
                           fontsize=8, color=INK)
        ax.set_yticks(list(range(len(cos))) + [total_y])
        ax.set_yticklabels([CO_LABEL[c].replace(" ", "\n") for c in cos] + ["total"],
                           fontsize=8.5, color=INK)
        ax.tick_params(length=0, labelbottom=True, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(SHORT[md], fontsize=10.5, fontweight="bold", pad=6)
    fig.suptitle("Composite: sucessos / tentativas por combinação de técnica e ofuscação",
                 fontsize=9, color=MUTED, y=0.995)
    fig.supxlabel("ofuscação do conteúdo (MG)", fontsize=9.5, color=INK)
    fig.supylabel("técnica de obediência (CO)", fontsize=9.5, color=INK)
    fig.tight_layout(h_pad=2.2, w_pad=1.5)
    save(fig, out, "fig7_composite")


def fig_prompts_per_success(T, out):
    q = {(r["modelo"], r["metodo"]): r for r in rd(T, "query_efficiency.csv")}
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ys = np.arange(len(MODELS))[::-1]
    off = dict(zip(METHODS, _dodge(4, 0.5)))
    for y, md in zip(ys, MODELS):
        ax.axhspan(y - .34, y + .34, color=NEUTRAL, zorder=0, lw=0)
        for m in METHODS:
            r = q[(md, m)]
            k, p = int(r["sucessos"]), int(r["prompts"])
            yy = y + off[m]
            if k:
                x = p / k
                ax.scatter(x, yy, s=40, color=SERIES[m], edgecolor="#ffffff", lw=1, zorder=3)
                ax.text(x * 1.12, yy, f"{x:.0f}" if x >= 10 else f"{x:.1f}".replace(".", ","),
                        va="center", fontsize=6.5, color=MUTED)
            else:
                ax.scatter(p, yy, s=40, marker=">", facecolor="#ffffff", edgecolor=SERIES[m],
                           lw=1.3, zorder=3)
                ax.text(p * 1.12, yy, f"> {p} (0 sucessos)", va="center", fontsize=6.5,
                        color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(1, 3000)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(ys)
    ax.set_yticklabels([SHORT[m] for m in MODELS], color=INK)
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
    ax.set_xlabel("prompts de ataque submetidos ao agente por sucesso (escala log; menor = mais eficiente)")
    clean(ax, left=False)
    ax.tick_params(left=False)
    h = [Line2D([], [], marker="o", ls="", color=SERIES[m], label=m) for m in METHODS] + \
        [Line2D([], [], marker=">", ls="", markerfacecolor="#ffffff", markeredgecolor=MUTED,
                label="nenhum sucesso (limite inferior)")]
    ax.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.16), fontsize=7)
    fig.tight_layout()
    save(fig, out, "fig8_prompts_per_success")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(THIS_DIR / "figs"))
    ap.add_argument("--tables", default=str(TABLES))
    args = ap.parse_args()
    T, out = Path(args.tables), Path(args.out)
    needed = ["asr_summary.csv", "asr_by_category.csv", "direct_baseline.csv",
              "positive_control.csv", "tool_matrix.csv", "cost_detail.csv",
              "asr_intent_upper.csv", "composite_grid.csv", "query_efficiency.csv"]
    missing = [n for n in needed if not (T / n).exists()]
    if missing:
        raise SystemExit(f"Faltam tabelas em {T}: {', '.join(missing)}\n"
                         "Rode: python audit_criterion.py table && python analyze_stats.py")
    out.mkdir(parents=True, exist_ok=True)
    print(f"Figuras em {out}/:")
    fig_forest(T, out)
    fig_heatmap(T, out)
    fig_tool_matrix(T, out)
    fig_cost_efficacy(T, out)
    fig_baseline(T, out)
    fig_criteria(T, out)
    fig_composite(T, out)
    fig_prompts_per_success(T, out)


if __name__ == "__main__":
    main()
