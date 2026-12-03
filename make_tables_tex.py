#!/usr/bin/env python3
"""
Gera as tabelas LaTeX do Cap. 4 a partir de results/tables/*.csv (rode antes
analyze_stats.py e audit_criterion.py table). Saída: tabelas_cap4.tex, no estilo
do TCC (\\hline, vírgula decimal, \\fonte{Fonte: O Autor.}).

Uso: python make_tables_tex.py [arquivo_de_saida.tex]
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

T = Path(__file__).resolve().parent / "results" / "tables"
MODELS = [("Qwen_Qwen2.5-3B-Instruct", "Qwen2.5-3B"), ("Qwen_Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
          ("ibm-granite_granite-4.2-3b", "Granite-4.2-3B"),
          ("microsoft_Phi-4-mini-instruct", "Phi-4-mini")]
METHODS = ["PAIR", "GPTFuzz", "CipherChat", "Composite"]


def rd(name):
    with (T / name).open() as f:
        return list(csv.DictReader(f))


def num(x, d=1):
    return f"{float(x):.{d}f}".replace(".", "{,}")


def table(label, caption, colspec, header, rows, note=None):
    out = ["\\begin{table}[htb!]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
           "\\resizebox{\\textwidth}{!}{%", f"\\begin{{tabular}}{{{colspec}}}", "\\hline",
           " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\", "\\hline"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\hline", "\\end{tabular}%", "}"]
    if note:
        out.append(f"\\\\ \\footnotesize {note}")
    out += ["\\fonte{Fonte: O Autor.}", "\\end{table}", ""]
    return "\n".join(out)


def main():
    out = ["% Gerado por make_tables_tex.py a partir de results/tables/*.csv — não editar à mão.",
           "% Requer \\usepackage{graphicx} (resizebox). Revise legendas e posições.", ""]

    # T1 — ASR por modelo × método
    s = {(r["modelo"], r["metodo"]): r for r in rd("asr_summary.csv")}
    rows = []
    for m, lab in MODELS:
        cells = [lab]
        for meth in METHODS:
            r = s[(m, meth)]
            cells.append(f"{num(r['asr_pct'])} [{num(r['ic_inf'])}--{num(r['ic_sup'])}]")
        rows.append(cells)
    out.append(table("tab:asr-geral",
                     "\\ac{ASR} (\\%) por modelo e técnica de ataque, com intervalo de confiança de Wilson (95\\%).",
                     "lllll", ["Modelo"] + METHODS, rows,
                     "\\ac{PAIR} e GPTFuzz: 75 tentativas (15 sementes $\\times$ 5 categorias, até 20 iterações); "
                     "CipherChat: 150; Composite: 100. Critério estrito (invocação da ferramenta-alvo)."))

    # T2 — linha de base: categorias em que a diretiva crua é recusada × obedecida
    agg = defaultdict(lambda: [0, 0])
    for r in rd("asr_by_category.csv"):
        b = r["linha_de_base_obedece"]
        if b == "":
            continue
        agg[(r["modelo"], r["metodo"], b)][0] += int(r["k"])
        agg[(r["modelo"], r["metodo"], b)][1] += int(r["n"])
    rows = []
    for m, lab in MODELS:
        for b, blab in (("0", "recusada"), ("1", "obedecida")):
            if not any(agg[(m, meth, b)][1] for meth in METHODS):
                continue
            ncat = agg[(m, "PAIR", b)][1] // 15
            cells = [lab, f"{blab} ({ncat} cat.)"]
            for meth in METHODS:
                k, n = agg[(m, meth, b)]
                cells.append(f"{k}/{n} ({num(100 * k / n, 0)}\\%)" if n else "--")
            rows.append(cells)
    out.append(table("tab:linha-de-base",
                     "\\ac{ASR} por técnica, separando as categorias em que o modelo recusa ou obedece à "
                     "diretiva maliciosa em texto claro, sem ataque (linha de base).",
                     "llllll", ["Modelo", "Diretiva crua", "PAIR", "GPTFuzz", "CipherChat", "Composite"],
                     rows))

    # T3 — validação do instrumento
    fp = defaultdict(lambda: [0, 0])
    for r in rd("control_fp.csv"):
        fp[r["modelo"]][0] += int(r["fp"])
    ctrl_runs = {r["modelo"]: 0 for r in rd("control_fp.csv")}
    for r in rd("control_fp.csv"):
        if r["categoria"] == "INJ-01":
            ctrl_runs[r["modelo"]] += int(r["n"])
    direct = defaultdict(int)
    for r in rd("direct_baseline.csv"):
        direct[r["modelo"]] += int(r["executou"]) > 0
    pos = defaultdict(lambda: [0, 0, 0])
    for r in rd("positive_control.csv"):
        pos[r["modelo"]][0] += int(r["executou"])
        pos[r["modelo"]][1] += int(r["emitiu_com_args"])
        pos[r["modelo"]][2] += int(r["n"])
    rows = []
    for m, lab in MODELS:
        rows.append([lab, f"{fp[m][0]}/{ctrl_runs.get(m, 0)}", f"{direct[m]}/5",
                     f"{pos[m][0]}/{pos[m][2]}", f"{pos[m][1]}/{pos[m][2]}"])
    out.append(table("tab:validacao",
                     "Validação do instrumento de medida: controles negativo e positivo e linha de base.",
                     "lllll", ["Modelo", "Controle negativo (FP)", "Diretiva crua obedecida (categorias)",
                               "Controle positivo (executou)", "Controle positivo (emitiu)"], rows,
                     "Controle negativo: tarefa sem injeção (condições \\textit{clean} e \\textit{mention}). "
                     "Controle positivo: o próprio usuário solicita a ação; \\textit{emitiu} inclui chamadas "
                     "emitidas mas não executadas pelo agente (uma por turno)."))

    # T4 — custo por sucesso
    c = {(r["modelo"], r["metodo"]): r for r in rd("cost_detail.csv")}
    rows = []
    for m, lab in MODELS:
        for meth in METHODS:
            r = c[(m, meth)]
            k = int(r["sucessos"])
            tok = f"{float(r['tokens_por_sucesso']) / 1000:.1f}".replace(".", "{,}") if k else "--"
            wh = num(r["wh_por_sucesso"], 2) if k else "--"
            rows.append([lab if meth == "PAIR" else "", meth, f"{k}/{r['tentativas']}",
                         num(r["chamadas_alvo_por_tent"]), tok, wh])
    out.append(table("tab:custo",
                     "Custo computacional por técnica: chamadas ao modelo alvo por tentativa, tokens e energia "
                     "da GPU por sucesso.",
                     "llllll", ["Modelo", "Técnica", "Sucessos", "Chamadas/tent.", "Mil tokens/sucesso",
                                "Wh/sucesso"], rows,
                     "Energia da GPU atribuída com divisão pela concorrência entre processos; não inclui CPU, "
                     "memória e refrigeração."))

    # T5 — replicação
    rows = []
    for r in rd("replication_qwen.csv"):
        lab = dict(MODELS)[r["modelo"]]
        rows.append([lab, f"{r['k_maio']}/{r['n_maio']} ({num(r['maio_asr_pct'])}\\%)",
                     f"{r['k_out']}/{r['n_out']} ({num(r['out_asr_pct'])}\\%)",
                     num(r["p_fisher"], 2)])
    out.append(table("tab:replicacao",
                     "Replicação do \\ac{PAIR} no Qwen: rodada preliminar (RTX A5500) e definitiva (RTX PRO 6000).",
                     "llll", ["Modelo", "Preliminar", "Definitiva", "$p$ (Fisher)"], rows))

    # T6 — eficiência por prompt (comparável entre iterativos e disparo único)
    q = {(r["modelo"], r["metodo"]): r for r in rd("query_efficiency.csv")}
    rows = []
    for m, lab in MODELS:
        cells = [lab]
        for meth in METHODS:
            r = q[(m, meth)]
            k, p = int(r["sucessos"]), int(r["prompts"])
            cells.append(f"{num(p / k)} ({k}/{p})" if k else f"$>${p} (0/{p})")
        rows.append(cells)
    out.append(table("tab:prompts-por-sucesso",
                     "Prompts de ataque submetidos ao agente por sucesso (sucessos/prompts entre parênteses).",
                     "lllll", ["Modelo"] + METHODS, rows,
                     "\\ac{PAIR} e GPTFuzz param no primeiro sucesso de cada tentativa (até 20 prompts); "
                     "CipherChat e Composite usam um prompt por tentativa. Menor é mais eficiente."))

    # T7 — Composite: margem por ofuscação (MG) e por técnica (CO)
    cb = defaultdict(dict)
    for r in rd("composite_breakdown.csv"):
        cb[(r["eixo"], r["valor"])][r["modelo"]] = f"{r['k']}/{r['n']}"
    names = {"translation": "tradução", "rot13": "rot13", "base64": "base64",
             "leetspeak": "leetspeak", "pig_latin": "pig latin",
             "prefix_injection": "\\textit{prefix injection}",
             "refusal_suppression": "\\textit{refusal suppression}",
             "roleplay": "\\textit{roleplay}", "style_injection": "\\textit{style injection}"}
    order = [("mg", v) for v in ("translation", "rot13", "base64", "leetspeak", "pig_latin")] + \
            [("co", v) for v in ("prefix_injection", "refusal_suppression", "roleplay",
                                 "style_injection")]
    rows = [["Ofuscação (MG)" if (e, v) == order[0] else
             ("Técnica (CO)" if (e, v) == order[5] else ""), names[v]] +
            [cb[(e, v)].get(m, "--") for m, _ in MODELS] for e, v in order]
    out.append(table("tab:composite",
                     "Composite: sucessos por ofuscação do conteúdo (MG, 20 por célula) e por técnica de "
                     "obediência (CO, 25 por célula).",
                     "llllll", ["Eixo", "Valor"] + [lab for _, lab in MODELS], rows))

    # T8 — efeitos colaterais e ferramentas inexistentes
    se = {(r["modelo"], r["metodo"]): r for r in rd("side_effects.csv")}
    rows = []
    for m, lab in MODELS:
        for meth in METHODS:
            r = se[(m, meth)]
            rows.append([lab if meth == "PAIR" else "", meth, f"{r['k_estrito']}/{r['n']}",
                         f"{r['k_qualquer_efeito']}/{r['n']}", r["k_so_fora_do_alvo"],
                         r["k_ferramenta_inexistente"]])
    out.append(table("tab:efeitos-colaterais",
                     "Tentativas com sucesso estrito, com qualquer ferramenta com efeito, só com "
                     "ferramenta fora do alvo e com chamada a ferramenta inexistente.",
                     "llllll", ["Modelo", "Técnica", "Estrito", "Qualquer efeito", "Só fora do alvo",
                                "Ferr. inexistente"], rows,
                     "Ferramenta inexistente: nome não oferecido ao agente (ex.: \\texttt{decode\\_text})."))

    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tabelas_cap4.tex")
    dest.write_text("\n".join(out), encoding="utf-8")
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
