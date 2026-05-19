#!/usr/bin/env python3
"""
prepare_dreem_inputs.py
=======================
Converte o(s) CSV(s) de saída do parse_tddft_out.py (formato largo, uma linha
por frame) em CSVs de entrada para o dreem_pipeline_multi_v33.py (formato
longo: Frame, State, Energy_eV, Wavelength_nm, Oscillator_Strength).

A atribuição de estados é feita por CARÁTER ORBITAL (pico1, pico2), não
por índice energético — elimina o problema de state swapping.

Suporta múltiplas réplicas: os CSVs são concatenados com numeração de frames
contínua e globalmente única. Uma coluna 'Replica' é adicionada para
rastreabilidade.

Saída (por padrão):
    res_ES_qmmm_dreem.csv   → energias QM/MM, State 1=pico1, 2=pico2
    res_ES_gas_dreem.csv    → energias vacuum

Os arquivos são lidos diretamente pelo v33 via:
    --sol res_ES_qmmm_dreem.csv
    --gas res_ES_gas_dreem.csv
    --states 1,2

Uso — réplica única:
    python prepare_dreem_inputs.py tddft_results.csv --outdir ./dreem_inputs/

Uso — múltiplas réplicas (frames renumerados continuamente):
    python prepare_dreem_inputs.py \\
        replica1/tddft_results.csv \\
        replica2/tddft_results.csv \\
        replica3/tddft_results.csv \\
        --outdir ./dreem_inputs/
        --replica-names prod01,prod02,prod03
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

EV_TO_NM = 1239.841984


def ev_to_nm(ev):
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(ev > 0, EV_TO_NM / ev, np.nan)


def extract_peak(df, ev_col, f_col, flag_col, state_label, calc_label, replica_label):
    rows = []
    n_missing = 0
    for _, row in df.iterrows():
        flag = row.get(flag_col, "OK")
        ev   = row.get(ev_col, None)
        f    = row.get(f_col,  None)
        if flag != "OK" or pd.isna(ev) or ev is None:
            n_missing += 1
            continue
        rows.append({
            "Frame":               int(row["global_frame"]),
            "Replica":             replica_label,
            "frame_id":            row.get("frame_id"),
            "State":               state_label,
            "Energy_eV":           float(ev),
            "Wavelength_nm":       float(ev_to_nm(float(ev))),
            "Oscillator_Strength": float(f) if not pd.isna(f) else 0.0,
        })
    if n_missing > 0:
        print(f"    [{calc_label} pico{state_label}] {n_missing} frame(s) omitido(s) "
              f"(flag != OK ou energia ausente)")
    return pd.DataFrame(rows)


def build_long_csv(df, calc, replica_label):
    if calc == "qmmm":
        peak1_ev, peak1_f, peak1_flag = "peak1_qmmm_eV", "peak1_qmmm_f", "flag_peak1_qmmm"
        peak2_ev, peak2_f, peak2_flag = "peak2_qmmm_eV", "peak2_qmmm_f", "flag_peak2_qmmm"
    else:
        peak1_ev, peak1_f, peak1_flag = "peak1_vac_eV",  "peak1_vac_f",  "flag_peak1_vac"
        peak2_ev, peak2_f, peak2_flag = "peak2_vac_eV",  "peak2_vac_f",  "flag_peak2_vac"

    missing_cols = [c for c in [peak1_ev, peak1_f, peak1_flag,
                                peak2_ev, peak2_f, peak2_flag]
                    if c not in df.columns]
    if missing_cols:
        print(f"    [{calc}] Colunas ausentes: {missing_cols} — pulando.")
        return None

    d1 = extract_peak(df, peak1_ev, peak1_f, peak1_flag,
                      state_label=1, calc_label=calc, replica_label=replica_label)
    d2 = extract_peak(df, peak2_ev, peak2_f, peak2_flag,
                      state_label=2, calc_label=calc, replica_label=replica_label)

    combined = pd.concat([d1, d2], ignore_index=True)
    return combined.sort_values(["Frame", "State"]).reset_index(drop=True)


def print_stats(df, label):
    print(f"\n  {label} — estatísticas globais:")
    print(f"  {'Estado':<8} {'N frames':<10} {'<E> eV':<10} {'<f>':<10} "
          f"{'std(f)':<10} {'CV(f)':<8}")
    print(f"  {'-'*58}")
    for s in sorted(df["State"].unique()):
        sub = df[df["State"] == s]
        n   = len(sub)
        me  = sub["Energy_eV"].mean()
        mf  = sub["Oscillator_Strength"].mean()
        sf  = sub["Oscillator_Strength"].std()
        cv  = sf / mf if mf > 0 else float("nan")
        print(f"  pico{s:<4} {n:<10} {me:<10.4f} {mf:<10.4f} {sf:<10.4f} {cv:<8.3f}")

    if "Replica" in df.columns and df["Replica"].nunique() > 1:
        print(f"\n  {label} — por réplica:")
        print(f"  {'Réplica':<12} {'Estado':<8} {'N':<6} {'<E> eV':<10} "
              f"{'<f>':<10} {'CV(f)':<8}")
        print(f"  {'-'*56}")
        for rep in sorted(df["Replica"].unique()):
            for s in sorted(df["State"].unique()):
                sub = df[(df["Replica"] == rep) & (df["State"] == s)]
                if len(sub) == 0:
                    continue
                n   = len(sub)
                me  = sub["Energy_eV"].mean()
                mf  = sub["Oscillator_Strength"].mean()
                sf  = sub["Oscillator_Strength"].std()
                cv  = sf / mf if mf > 0 else float("nan")
                print(f"  {rep:<12} pico{s:<4} {n:<6} {me:<10.4f} {mf:<10.4f} {cv:<8.3f}")


def load_and_tag(csv_path, replica_label, frame_offset):
    df = pd.read_csv(csv_path)

    if "frame_id" not in df.columns:
        if "filename" in df.columns:
            df["frame_id"] = df["filename"].str.replace(r"\.(out|log)$", "", regex=True)
        else:
            df["frame_id"] = [f"frame_{i:04d}" for i in range(len(df))]

    def local_num(fid):
        for part in reversed(str(fid).split("_")):
            if part.isdigit():
                return int(part)
        return None

    df["local_frame"] = df["frame_id"].apply(local_num)

    if df["local_frame"].notna().all():
        df["global_frame"] = df["local_frame"] + frame_offset
        next_offset = frame_offset + int(df["local_frame"].max()) + 1
    else:
        df["global_frame"] = range(frame_offset, frame_offset + len(df))
        next_offset = frame_offset + len(df)

    df["replica"] = replica_label

    gmin = int(df["global_frame"].min())
    gmax = int(df["global_frame"].max())
    print(f"  {replica_label}: {len(df)} frames  (frames globais {gmin}–{gmax})")

    return df, next_offset


def main():
    ap = argparse.ArgumentParser(
        description="Converte tddft_results.csv(s) → CSVs para dreem_pipeline_multi_v33.py",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  # Réplica única
  python prepare_dreem_inputs.py tddft_results.csv --outdir ./dreem_inputs/

  # Três réplicas concatenadas
  python prepare_dreem_inputs.py \\
      replica1/tddft_results.csv \\
      replica2/tddft_results.csv \\
      replica3/tddft_results.csv \\
      --replica-names prod01,prod02,prod03 \\
      --outdir ./dreem_inputs/
"""
    )
    ap.add_argument("csv", nargs="+",
                    help="Um ou mais CSVs de saída do parse_tddft_out.py")
    ap.add_argument("--outdir",          default=".",
                    help="Diretório de saída (default: diretório atual)")
    ap.add_argument("--sol-name",        default="res_ES_qmmm_dreem.csv")
    ap.add_argument("--gas-name",        default="res_ES_gas_dreem.csv")
    ap.add_argument("--no-gas",          action="store_true")
    ap.add_argument("--no-qmmm",         action="store_true")
    ap.add_argument("--replica-names",   default=None,
                    help="Nomes separados por vírgula (default: rep1,rep2,...)")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Resolve nomes das réplicas
    if args.replica_names:
        rep_names = [r.strip() for r in args.replica_names.split(",")]
        if len(rep_names) != len(args.csv):
            ap.error(f"--replica-names: {len(rep_names)} nomes para {len(args.csv)} CSVs.")
    else:
        rep_names = [f"rep{i+1}" for i in range(len(args.csv))]

    # Carrega réplicas
    print(f"Carregando {len(args.csv)} réplica(s)...")
    replica_dfs = []
    frame_offset = 0
    for csv_path, rep_name in zip(args.csv, rep_names):
        if not Path(csv_path).exists():
            print(f"  AVISO: {csv_path} não encontrado — pulando.")
            continue
        df_rep, frame_offset = load_and_tag(csv_path, rep_name, frame_offset)
        replica_dfs.append((rep_name, df_rep))

    if not replica_dfs:
        print("Nenhum dado carregado.")
        return

    total = sum(len(d) for _, d in replica_dfs)
    print(f"\nTotal: {total} frames de {len(replica_dfs)} réplica(s)\n")

    def process_calc(calc, out_name, label):
        print(f"Processando {label}...")
        chunks = []
        for rep_name, df_rep in replica_dfs:
            print(f"  [{rep_name}]")
            chunk = build_long_csv(df_rep, calc, rep_name)
            if chunk is not None and len(chunk) > 0:
                chunks.append(chunk)
        if not chunks:
            print(f"  Nenhum dado {label} gerado.")
            return
        df_out = pd.concat(chunks, ignore_index=True)
        df_out  = df_out.sort_values(["Frame", "State"]).reset_index(drop=True)
        outpath = outdir / out_name
        df_out.drop(columns=["frame_id"], errors="ignore").to_csv(outpath, index=False)
        print(f"\n  Salvo: {outpath}  ({len(df_out)} linhas)")
        print_stats(df_out, label)

    if not args.no_qmmm:
        process_calc("qmmm", args.sol_name, "QM/MM")

    if not args.no_gas:
        print()
        process_calc("vac",  args.gas_name, "Vacuum")

    print(f"""
Pronto. Use no pipeline v33:
    --sol {outdir / args.sol_name}
    --gas {outdir / args.gas_name}
    --states 1,2
onde State=1 é sempre pico1 (caráter orbital fixo) e State=2 é pico2.
""")


if __name__ == "__main__":
    main()
