"""
parse_tddft_out.py
==================
Parser para arquivos .out de cálculos TDDFT/QM/MM (PySCF + openESPF).

Extrai por frame:
  - Energias de excitação (eV, nm) — vacuum e QM/MM
  - Forças de oscilador (f)        — vacuum e QM/MM
  - Energias SCF (E_QM, E_MM, E_QM/MM, E_int)

Filtragem por caráter eletrônico:
  - 1º pico : estado mais baixo com |coef| do par PEAK1_MO acima de PEAK1_THRESH
  - 2º pico : estado mais baixo com |coef| de PEAK2_MO_A  OU PEAK2_MO_B acima de PEAK2_THRESH
              (registra qual modo foi detectado: "A", "B" ou "ambos")
  - Frames sem estado identificável → lista de inspeção manual

Uso:
    python parse_tddft_out.py                  # processa .out no diretório atual
    python parse_tddft_out.py --dir /path/out  # diretório específico
    python parse_tddft_out.py --help
"""

import re
import glob
import os
import csv
import argparse
from dataclasses import dataclass, field, asdict
from typing import Optional

# ─────────────────────────────────────────────
#  CONFIGURAÇÃO — ajuste aqui sem tocar no resto
# ─────────────────────────────────────────────

# 1º pico: par MO (HOMO→LUMO), threshold de |coeficiente| e f mínimo
PEAK1_MO     = (67, 68)   # ex: (67, 68)
PEAK1_THRESH = 0.50        # |coef| mínimo
PEAK1_F_MIN  = 0.0         # sem restrição de f (pode ser dark)

# 2º pico: dois pares de referência (modo A = GAS, modo B = DREEM/PCM)
PEAK2_MO_A   = (65, 68)   # ex: GAS
PEAK2_MO_B   = (66, 68)   # ex: DREEM/PCM
PEAK2_THRESH = 0.50        # |coef| mínimo
PEAK2_F_MIN  = 0.05        # deve ser bright state

# Fallback para pico2: quando não encontra por caráter orbital,
# aceita o estado com maior f (>= PEAK2_F_MIN) excluindo pico1.
# O modo é registrado como "fallback" no CSV.
PEAK2_FALLBACK = True

# Padrão de arquivos
FILE_GLOB    = "*.out"

# ─────────────────────────────────────────────
#  ESTRUTURAS DE DADOS
# ─────────────────────────────────────────────

@dataclass
class ExcitedState:
    index: int
    energy_eV: float
    energy_nm: float
    osc_strength: float
    contributions: list  # lista de (mo_from, mo_to, coef)

@dataclass
class FrameResult:
    filename: str
    frame_id: str

    # SCF energies
    E_QM:   Optional[float] = None
    E_MM:   Optional[float] = None
    E_QMMM: Optional[float] = None   # estado fundamental QM/MM
    E_int:  Optional[float] = None   # E_QM/MM - E_QM - E_MM (gs)

    # Dipolo total
    dipole_vacuum_debye:  Optional[float] = None
    dipole_qmmm_debye:    Optional[float] = None

    # 1º pico — vacuum
    peak1_vac_state:  Optional[int]   = None
    peak1_vac_eV:     Optional[float] = None
    peak1_vac_nm:     Optional[float] = None
    peak1_vac_f:      Optional[float] = None
    peak1_vac_coef:   Optional[float] = None   # |coef| do par PEAK1_MO

    # 1º pico — QM/MM
    peak1_qmmm_state: Optional[int]   = None
    peak1_qmmm_eV:    Optional[float] = None
    peak1_qmmm_nm:    Optional[float] = None
    peak1_qmmm_f:     Optional[float] = None
    peak1_qmmm_coef:  Optional[float] = None

    # 2º pico — vacuum
    peak2_vac_state:  Optional[int]   = None
    peak2_vac_eV:     Optional[float] = None
    peak2_vac_nm:     Optional[float] = None
    peak2_vac_f:      Optional[float] = None
    peak2_vac_coef:   Optional[float] = None
    peak2_vac_mode:   Optional[str]   = None   # "A", "B" ou "ambos"

    # 2º pico — QM/MM
    peak2_qmmm_state: Optional[int]   = None
    peak2_qmmm_eV:    Optional[float] = None
    peak2_qmmm_nm:    Optional[float] = None
    peak2_qmmm_f:     Optional[float] = None
    peak2_qmmm_coef:  Optional[float] = None
    peak2_qmmm_mode:  Optional[str]   = None

    # Flags de qualidade
    flag_peak1_vac:   str = "OK"   # OK | NOT_FOUND
    flag_peak1_qmmm:  str = "OK"
    flag_peak2_vac:   str = "OK"
    flag_peak2_qmmm:  str = "OK"
    scf_converged:    bool = True

# ─────────────────────────────────────────────
#  PARSING
# ─────────────────────────────────────────────

# Regexes compilados
RE_SCF_CONV    = re.compile(r'converged SCF energy\s*=\s*([-\d.]+)')
RE_DIPOLE_VAC  = re.compile(r'Dipole moment \(vacuum\)\s*=\s*([\d.]+)')
RE_DIPOLE_QMMM = re.compile(r'Dipole moment \(QM/MM\)\s*=\s*([\d.]+)')
RE_E_QM        = re.compile(r'E\(QM\)\s*=\s*([-\d.]+)')
RE_E_MM        = re.compile(r'E\(MM\)\s*=\s*([-\d.]+)')
RE_E_QMMM_VEC  = re.compile(r'E\(QM/MM\)\s*=\s*\[([-\d.\s]+)\]')
RE_E_INT_VEC   = re.compile(r'E\(QM/MM\) - E\(QM\) - E\(MM\)\s*=\s*\[([-\d.\s]+)\]')

# Cabeçalho de estado excitado PySCF  →  "Excited State   1:      2.56777 eV    482.85 nm  f=0.0002"
RE_EX_HEADER   = re.compile(
    r'Excited State\s+(\d+):\s+([\d.]+)\s+eV\s+([\d.]+)\s+nm\s+f=([\d.]+)'
)
# Contribuição MO  →  "      66 -> 68       -0.68896"
RE_MO_CONTRIB  = re.compile(r'^\s+(\d+)\s*->\s*(\d+)\s+([-\d.]+)\s*$')

# Marcador de blocos de estados
RE_VAC_MARKER  = re.compile(r'Excited state analysis in vacuum')
RE_QMMM_MARKER = re.compile(r'Excited state analysis in periodic water box')
RE_SCF_HEADER  = re.compile(r"\*+ <class 'pyscf\.(?:df\.df_jk\.DFRKS|tdscf)")


def parse_excited_states_block(lines, start_idx):
    """Lê estados excitados a partir de start_idx até a próxima linha vazia dupla ou fim.
    Retorna lista de ExcitedState."""
    states = []
    i = start_idx
    current_state = None

    while i < len(lines):
        line = lines[i]

        # Novo estado
        m = RE_EX_HEADER.search(line)
        if m:
            if current_state:
                states.append(current_state)
            current_state = ExcitedState(
                index=int(m.group(1)),
                energy_eV=float(m.group(2)),
                energy_nm=float(m.group(3)),
                osc_strength=float(m.group(4)),
                contributions=[]
            )
            i += 1
            continue

        # Contribuição MO
        if current_state:
            m2 = RE_MO_CONTRIB.match(line)
            if m2:
                current_state.contributions.append(
                    (int(m2.group(1)), int(m2.group(2)), float(m2.group(3)))
                )
                i += 1
                continue
            # Linha de separação de tabelas — para de coletar contribuições
            if line.strip().startswith('**') and current_state.contributions:
                states.append(current_state)
                current_state = None
                break

        i += 1

    if current_state:
        states.append(current_state)

    return states


def find_peak(states, mo_pair, thresh, f_min=0.0, exclude_state_idx=None):
    """
    Retorna o estado mais baixo com |coef| >= thresh E f >= f_min para mo_pair.
    exclude_state_idx: índice (1-based) do estado a excluir.
    Retorna (ExcitedState, |coef|) ou (None, None).
    """
    for st in sorted(states, key=lambda s: s.index):
        if exclude_state_idx and st.index == exclude_state_idx:
            continue
        if st.osc_strength < f_min:
            continue
        for (mf, mt, coef) in st.contributions:
            if (mf, mt) == mo_pair and abs(coef) >= thresh:
                return st, abs(coef)
    return None, None


def find_peak2(states, mo_a, mo_b, thresh, f_min=0.0, exclude_state_idx=None):
    """
    Procura estado para o 2º pico com par A ou B, respeitando f >= f_min.
    Retorna (ExcitedState, |coef|, mode_str) onde mode pode ser "A","B","ambos".
    """
    best = {}  # state_index -> (st, coef, modes)

    for st in sorted(states, key=lambda s: s.index):
        if exclude_state_idx and st.index == exclude_state_idx:
            continue
        if st.osc_strength < f_min:
            continue
        found_a, found_b = None, None
        for (mf, mt, coef) in st.contributions:
            if (mf, mt) == mo_a and abs(coef) >= thresh:
                found_a = abs(coef)
            if (mf, mt) == mo_b and abs(coef) >= thresh:
                found_b = abs(coef)
        if found_a or found_b:
            modes = []
            coef_val = 0.0
            if found_a:
                modes.append("A")
                coef_val = max(coef_val, found_a)
            if found_b:
                modes.append("B")
                coef_val = max(coef_val, found_b)
            mode_str = "ambos" if len(modes) == 2 else modes[0]
            best[st.index] = (st, coef_val, mode_str)

    if not best:
        return None, None, None

    # Pega o de menor índice
    idx = min(best.keys())
    st, coef_val, mode_str = best[idx]
    return st, coef_val, mode_str


def find_peak2_fallback(states, f_min=0.0, exclude_state_idx=None):
    """
    Fallback para pico2: retorna o estado com maior f >= f_min,
    excluindo exclude_state_idx (pico1). Sem restrição de caráter orbital.
    Retorna (ExcitedState, max_coef, "fallback") ou (None, None, None).
    max_coef é o maior |coef| individual do estado (informativo).
    """
    candidates = [
        st for st in states
        if st.osc_strength >= f_min
        and (exclude_state_idx is None or st.index != exclude_state_idx)
    ]
    if not candidates:
        return None, None, None
    best = max(candidates, key=lambda s: s.osc_strength)
    max_coef = max((abs(c) for _, _, c in best.contributions), default=0.0)
    return best, max_coef, "fallback"


def parse_out_file(filepath):
    """Faz o parse completo de um arquivo .out e retorna FrameResult."""
    fname = os.path.basename(filepath)
    # Extrai frame_id do nome: prod01_001 → "prod01_001"
    frame_id = os.path.splitext(fname)[0]

    result = FrameResult(filename=fname, frame_id=frame_id)

    with open(filepath, 'r', errors='replace') as fh:
        lines = fh.readlines()

    text = ''.join(lines)

    # ── SCF convergência ───────────────────────────────────────────────
    scf_matches = RE_SCF_CONV.findall(text)
    if not scf_matches:
        result.scf_converged = False
    else:
        # Último SCF convergido (QM/MM inclui dois rounds de SCF)
        result.E_QM = float(scf_matches[-2]) if len(scf_matches) >= 2 else float(scf_matches[-1])

    # ── E_QM, E_MM, E_QM/MM ───────────────────────────────────────────
    m = RE_E_QM.search(text)
    if m:
        result.E_QM = float(m.group(1))

    m = RE_E_MM.search(text)
    if m:
        result.E_MM = float(m.group(1))

    m = RE_E_QMMM_VEC.search(text)
    if m:
        vals = [float(x) for x in m.group(1).split()]
        result.E_QMMM = vals[0]  # estado fundamental

    m = RE_E_INT_VEC.search(text)
    if m:
        vals = [float(x) for x in m.group(1).split()]
        result.E_int = vals[0]

    # ── Dipolos ────────────────────────────────────────────────────────
    m = RE_DIPOLE_VAC.search(text)
    if m:
        result.dipole_vacuum_debye = float(m.group(1))

    m = RE_DIPOLE_QMMM.search(text)
    if m:
        result.dipole_qmmm_debye = float(m.group(1))

    # ── Blocos de estados excitados ────────────────────────────────────
    vac_states  = []
    qmmm_states = []

    for i, line in enumerate(lines):
        if RE_VAC_MARKER.search(line):
            vac_states = parse_excited_states_block(lines, i + 1)
        elif RE_QMMM_MARKER.search(line):
            qmmm_states = parse_excited_states_block(lines, i + 1)

    # ── Filtro vacuum ──────────────────────────────────────────────────
    if vac_states:
        # 1º pico
        st1, c1 = find_peak(vac_states, PEAK1_MO, PEAK1_THRESH, f_min=PEAK1_F_MIN)
        if st1:
            result.peak1_vac_state = st1.index
            result.peak1_vac_eV    = st1.energy_eV
            result.peak1_vac_nm    = st1.energy_nm
            result.peak1_vac_f     = st1.osc_strength
            result.peak1_vac_coef  = c1
        else:
            result.flag_peak1_vac  = "NOT_FOUND"

        # 2º pico: exclui estado do 1º pico, exige f >= PEAK2_F_MIN
        excl = st1.index if st1 else None
        st2, c2, mode2 = find_peak2(vac_states, PEAK2_MO_A, PEAK2_MO_B,
                                     PEAK2_THRESH, f_min=PEAK2_F_MIN,
                                     exclude_state_idx=excl)
        if st2:
            result.peak2_vac_state = st2.index
            result.peak2_vac_eV    = st2.energy_eV
            result.peak2_vac_nm    = st2.energy_nm
            result.peak2_vac_f     = st2.osc_strength
            result.peak2_vac_coef  = c2
            result.peak2_vac_mode  = mode2
        elif PEAK2_FALLBACK:
            st2, c2, mode2 = find_peak2_fallback(vac_states, f_min=PEAK2_F_MIN,
                                                  exclude_state_idx=excl)
            if st2:
                result.peak2_vac_state = st2.index
                result.peak2_vac_eV    = st2.energy_eV
                result.peak2_vac_nm    = st2.energy_nm
                result.peak2_vac_f     = st2.osc_strength
                result.peak2_vac_coef  = c2
                result.peak2_vac_mode  = mode2   # 'fallback'
                result.flag_peak2_vac  = "OK"
            else:
                result.flag_peak2_vac  = "NOT_FOUND"
        else:
            result.flag_peak2_vac  = "NOT_FOUND"

    # ── Filtro QM/MM ───────────────────────────────────────────────────
    if qmmm_states:
        st1, c1 = find_peak(qmmm_states, PEAK1_MO, PEAK1_THRESH, f_min=PEAK1_F_MIN)
        if st1:
            result.peak1_qmmm_state = st1.index
            result.peak1_qmmm_eV    = st1.energy_eV
            result.peak1_qmmm_nm    = st1.energy_nm
            result.peak1_qmmm_f     = st1.osc_strength
            result.peak1_qmmm_coef  = c1
        else:
            result.flag_peak1_qmmm  = "NOT_FOUND"

        excl = st1.index if st1 else None
        st2, c2, mode2 = find_peak2(qmmm_states, PEAK2_MO_A, PEAK2_MO_B,
                                     PEAK2_THRESH, f_min=PEAK2_F_MIN,
                                     exclude_state_idx=excl)
        if st2:
            result.peak2_qmmm_state = st2.index
            result.peak2_qmmm_eV    = st2.energy_eV
            result.peak2_qmmm_nm    = st2.energy_nm
            result.peak2_qmmm_f     = st2.osc_strength
            result.peak2_qmmm_coef  = c2
            result.peak2_qmmm_mode  = mode2
        elif PEAK2_FALLBACK:
            st2, c2, mode2 = find_peak2_fallback(qmmm_states, f_min=PEAK2_F_MIN,
                                                  exclude_state_idx=excl)
            if st2:
                result.peak2_qmmm_state = st2.index
                result.peak2_qmmm_eV    = st2.energy_eV
                result.peak2_qmmm_nm    = st2.energy_nm
                result.peak2_qmmm_f     = st2.osc_strength
                result.peak2_qmmm_coef  = c2
                result.peak2_qmmm_mode  = mode2   # 'fallback'
                result.flag_peak2_qmmm  = "OK"
            else:
                result.flag_peak2_qmmm  = "NOT_FOUND"
        else:
            result.flag_peak2_qmmm  = "NOT_FOUND"

    return result


# ─────────────────────────────────────────────
#  SAÍDA
# ─────────────────────────────────────────────

HEADER_CMOBIO = """
╔══════════════════════════════════════════════════════════════╗
║  Desenvolvido por:                                           ║
║  Computational Multiscale Modelling of Organic and           ║
║  Biomolecules Lab — CMOBio Lab                               ║
║                                                              ║
║  Renato D. Cunha, PhD                                        ║
║  renato.cunha@ufabc.edu.br  |  cmobiolab@gmail.com          ║
║                                                              ║
║  Cite nossos trabalhos!                                      ║
╚══════════════════════════════════════════════════════════════╝
"""


def print_header():
    print(HEADER_CMOBIO)


def write_csv(results, path):
    if not results:
        return
    fieldnames = list(asdict(results[0]).keys())
    with open(path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def write_peaks_csv(results, path):
    """CSV simplificado: frame, peak, calc, state, energy_eV, f, orb.
    Uma linha por pico encontrado (pico1/pico2 × vac/qmmm).
    Frames com NOT_FOUND são omitidos nesse arquivo.
    """
    def peak2_orb(mode):
        if mode == "A":     return PEAK2_MO_A
        if mode == "B":     return PEAK2_MO_B
        if mode == "ambos": return PEAK2_MO_A  # usa A como representante
        return None

    rows = []
    for r in results:
        combos = [
            ("pico1", "vac",  r.peak1_vac_state,  r.peak1_vac_eV,  r.peak1_vac_f,
             PEAK1_MO,                    r.flag_peak1_vac),
            ("pico2", "vac",  r.peak2_vac_state,  r.peak2_vac_eV,  r.peak2_vac_f,
             peak2_orb(r.peak2_vac_mode), r.flag_peak2_vac),
            ("pico1", "qmmm", r.peak1_qmmm_state, r.peak1_qmmm_eV, r.peak1_qmmm_f,
             PEAK1_MO,                    r.flag_peak1_qmmm),
            ("pico2", "qmmm", r.peak2_qmmm_state, r.peak2_qmmm_eV, r.peak2_qmmm_f,
             peak2_orb(r.peak2_qmmm_mode), r.flag_peak2_qmmm),
        ]

        for (peak, calc, state_n, ev, f, mo_pair, flag) in combos:
            if flag != "OK" or ev is None:
                continue
            orb_str   = f"{mo_pair[0]}-{mo_pair[1]}" if mo_pair else "?"
            state_str = f"S{state_n}" if state_n is not None else "?"
            rows.append({
                "frame":     r.frame_id,
                "calc":      calc,
                "state":     state_str,
                "peak":      peak,
                "energy_eV": f"{ev:.6f}",
                "f":         f"{f:.6f}",
                "orb":       orb_str,
            })

    if not rows:
        return

    with open(path, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=["frame","calc","state","peak","energy_eV","f","orb"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def print_summary(results, flagged):
    ok = [r for r in results if r not in flagged]
    print(f"\n{'='*60}")
    print(f"  RESUMO DO PARSING")
    print(f"{'='*60}")
    print(f"  Total de frames processados : {len(results)}")
    print(f"  Frames OK (todos picos OK)  : {len(ok)}")
    print(f"  Frames para inspeção manual : {len(flagged)}")

    if flagged:
        print(f"\n  Frames com problema:")
        for r in flagged:
            flags = []
            if r.flag_peak1_vac  != "OK": flags.append(f"peak1_vac={r.flag_peak1_vac}")
            if r.flag_peak1_qmmm != "OK": flags.append(f"peak1_qmmm={r.flag_peak1_qmmm}")
            if r.flag_peak2_vac  != "OK": flags.append(f"peak2_vac={r.flag_peak2_vac}")
            if r.flag_peak2_qmmm != "OK": flags.append(f"peak2_qmmm={r.flag_peak2_qmmm}")
            if not r.scf_converged:        flags.append("SCF_NOT_CONVERGED")
            print(f"    {r.filename}: {', '.join(flags)}")

    print(f"\n  Configuração usada:")
    print(f"    1º pico : {PEAK1_MO[0]}→{PEAK1_MO[1]}, thresh_coef={PEAK1_THRESH}, f_min={PEAK1_F_MIN}")
    print(f"    2º pico : modo A={PEAK2_MO_A[0]}→{PEAK2_MO_A[1]}"
          f"  modo B={PEAK2_MO_B[0]}→{PEAK2_MO_B[1]}, thresh_coef={PEAK2_THRESH}, f_min={PEAK2_F_MIN}")
    print(f"{'='*60}\n")


def print_frame_detail(r):
    """Imprime detalhes de um frame no terminal."""
    conv = "✓" if r.scf_converged else "✗ SCF NAO CONVERGIU"
    print(f"\n── {r.frame_id}  [{conv}]")

    if r.E_QM:    print(f"   E_QM    = {r.E_QM:.6f} Ha")
    if r.E_MM:    print(f"   E_MM    = {r.E_MM:.6f} Ha")
    if r.E_QMMM:  print(f"   E_QMMM  = {r.E_QMMM:.6f} Ha")
    if r.E_int:   print(f"   E_int   = {r.E_int:.6f} Ha")

    def state_line(label, sn, ev, nm, f, coef, mode, flag):
        if flag != "OK":
            return f"   {label}: {flag}"
        mode_str = f"  [modo {mode}]" if mode else ""
        return (f"   {label}: S{sn}  {ev:.4f} eV  {nm:.2f} nm"
                f"  f={f:.4f}  |coef|={coef:.4f}{mode_str}")

    print(state_line("VAC  pico1", r.peak1_vac_state,  r.peak1_vac_eV,
                     r.peak1_vac_nm,  r.peak1_vac_f,  r.peak1_vac_coef,
                     None, r.flag_peak1_vac))
    print(state_line("VAC  pico2", r.peak2_vac_state,  r.peak2_vac_eV,
                     r.peak2_vac_nm,  r.peak2_vac_f,  r.peak2_vac_coef,
                     r.peak2_vac_mode, r.flag_peak2_vac))
    print(state_line("QMMM pico1", r.peak1_qmmm_state, r.peak1_qmmm_eV,
                     r.peak1_qmmm_nm, r.peak1_qmmm_f, r.peak1_qmmm_coef,
                     None, r.flag_peak1_qmmm))
    print(state_line("QMMM pico2", r.peak2_qmmm_state, r.peak2_qmmm_eV,
                     r.peak2_qmmm_nm, r.peak2_qmmm_f, r.peak2_qmmm_coef,
                     r.peak2_qmmm_mode, r.flag_peak2_qmmm))


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    print_header()

    parser = argparse.ArgumentParser(
        description="Parser de arquivos .out TDDFT/QM/MM (PySCF+openESPF)"
    )
    parser.add_argument('--dir',       default='.',                  help='Diretório com os .out')
    parser.add_argument('--glob',      default=FILE_GLOB,            help='Padrão de arquivo (default: *.out)')
    parser.add_argument('--out-csv',   default='tddft_results.csv',  help='CSV completo (todos os frames)')
    parser.add_argument('--flag-csv',  default='tddft_flagged.csv',  help='CSV de frames para inspeção')
    parser.add_argument('--peaks-csv', default='tddft_peaks.csv',    help='CSV simplificado de picos (frame,peak,calc,energy_eV,f,orb)')
    parser.add_argument('--verbose',   action='store_true',          help='Imprime detalhes por frame')
    args = parser.parse_args()

    pattern = os.path.join(args.dir, args.glob)
    files   = sorted(glob.glob(pattern))

    if not files:
        print(f"Nenhum arquivo encontrado com padrão: {pattern}")
        return

    print(f"Processando {len(files)} arquivo(s)...")

    results = []
    flagged = []

    for fp in files:
        r = parse_out_file(fp)
        results.append(r)

        needs_inspection = (
            not r.scf_converged or
            r.flag_peak1_vac  != "OK" or
            r.flag_peak1_qmmm != "OK" or
            r.flag_peak2_vac  != "OK" or
            r.flag_peak2_qmmm != "OK"
        )
        if needs_inspection:
            flagged.append(r)

        if args.verbose:
            print_frame_detail(r)

    # Salva CSVs
    write_csv(results, args.out_csv)
    write_csv(flagged, args.flag_csv)
    write_peaks_csv(results, args.peaks_csv)
    print(f"\nCSV completo  → {args.out_csv}")
    print(f"CSV flagged   → {args.flag_csv}")
    print(f"CSV picos     → {args.peaks_csv}")

    print_summary(results, flagged)


if __name__ == '__main__':
    main()
