#!/usr/bin/env python3
"""
extract_osc_from_csv.py
=======================
Extrai a força de oscilador por estado a partir do CSV de resultados TDDFT
(formato: Frame, State, Energy_eV, Wavelength_nm, Oscillator_Strength)
e gera um arquivo osc_S{n}.dat por estado — um valor por linha, na ordem
dos frames, pronto para uso no dreem_pipeline_multi_v33.py.

Uso:
    python extract_osc_from_csv.py res_ES_qmmm_all.csv --outdir ./osc_files/
    python extract_osc_from_csv.py res_ES_qmmm_all.csv --states 1,2,3,4 --outdir ./osc_files/
    python extract_osc_from_csv.py --help
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(
        description="Extrai osc_S{n}.dat por estado a partir do CSV de resultados TDDFT."
    )
    ap.add_argument("csv",        help="CSV com colunas Frame,State,Energy_eV,...,Oscillator_Strength")
    ap.add_argument("--outdir",   default="osc_files", help="Diretório de saída (default: osc_files/)")
    ap.add_argument("--states",   default=None,
                    help="Estados a extrair, separados por vírgula (default: todos no CSV)")
    ap.add_argument("--osc-col",  default="Oscillator_Strength",
                    help="Nome da coluna de força de oscilador (default: Oscillator_Strength)")
    ap.add_argument("--frame-col",default="Frame",
                    help="Nome da coluna de frame (default: Frame)")
    ap.add_argument("--state-col",default="State",
                    help="Nome da coluna de estado (default: State)")
    ap.add_argument("--avg",      action="store_true",
                    help="Também imprime <f> por estado no terminal")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    # Validação das colunas necessárias
    for col in [args.frame_col, args.state_col, args.osc_col]:
        if col not in df.columns:
            raise ValueError(f"Coluna '{col}' não encontrada no CSV. "
                             f"Colunas disponíveis: {list(df.columns)}")

    # Estados a processar
    all_states = sorted(df[args.state_col].unique())
    if args.states is not None:
        states = [int(s.strip()) for s in args.states.split(",") if s.strip()]
        missing = [s for s in states if s not in all_states]
        if missing:
            raise ValueError(f"Estados {missing} não encontrados no CSV. "
                             f"Estados disponíveis: {all_states}")
    else:
        states = all_states

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Extraindo {len(states)} estado(s) → {outdir}/")
    print(f"{'Estado':<8} {'N frames':<10} {'<f>':<12} {'std(f)':<12} {'CV':<8} {'Arquivo'}")
    print("-" * 70)

    for s in states:
        sub = df[df[args.state_col] == s].sort_values(args.frame_col)
        osc = sub[args.osc_col].values

        if len(osc) == 0:
            print(f"  S{s}: nenhum dado encontrado, pulando.")
            continue

        outpath = outdir / f"osc_S{s}.dat"
        np.savetxt(outpath, osc, fmt="%.8f")

        mean = np.mean(osc)
        std  = np.std(osc)
        cv   = std / mean if mean > 0 else float("nan")
        print(f"S{s:<7} {len(osc):<10} {mean:<12.6f} {std:<12.6f} {cv:<8.3f} {outpath}")

    print(f"\nPronto. {len(states)} arquivo(s) salvos em '{outdir}/'.")
    print("Use --osc-dir nesse diretório no dreem_pipeline_multi_v33.py.")


if __name__ == "__main__":
    main()
