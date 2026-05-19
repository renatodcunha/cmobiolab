
import re
import sys
from pathlib import Path

def parse_frequencies(text: str):
    freqs = []
    for line in text.splitlines():
        if "Frequencies --" in line:
            parts = line.replace("Frequencies --", "").split()
            for p in parts:
                try:
                    freqs.append(float(p))
                except ValueError:
                    pass
    return freqs

def parse_k_vector(text: str):
    """
    Attempts to parse the Duschinsky displacement vector K from a Gaussian vibronic log.
    Strategy:
      - Find the "Duschinsky Transformation" header.
      - After that header, look for lines that look like "  i   value" with Fortran D or E exponents.
      - Accept both D and E notation; return values in the order found.
    """
    m = re.search(r"Duschinsky\s+Transformation", text, re.IGNORECASE)
    if not m:
        return []
    start = m.end()
    tail = text[start:]
    k_vals = []
    for line in tail.splitlines():
        if re.match(r'^\s*\d+\s+[-+ ]?\d\.\d+(?:[DE][+-]\d+)\s*$', line):
            val_str = line.split()[-1].replace('D','E')
            try:
                k_vals.append(float(val_str))
            except:
                pass
        if re.match(r'^\s*-{5,}\s*$', line):
            if len(k_vals) > 0:
                break
    return k_vals

def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_gaussian_vibronics.py <gaussian_vibronic.log>")
        sys.exit(1)
    log_path = Path(sys.argv[1])
    text = log_path.read_text(errors='ignore')
    freqs = parse_frequencies(text)
    k_vec = parse_k_vector(text)

    freq_out = log_path.with_suffix("").name + "_freq.dat"
    k_out = log_path.with_suffix("").name + "_K_matrix.dat"

    with open(freq_out, "w") as f:
        for i, w in enumerate(freqs, 1):
            f.write(f"{i:5d}  {w:12.6f}\n")

    with open(k_out, "w") as f:
        for i, kv in enumerate(k_vec, 1):
            f.write(f"{i:5d}  {kv: .10e}\n")

    print(f"Wrote frequencies to: {freq_out}  (N={len(freqs)})")
    print(f"Wrote K vector to:    {k_out}    (N={len(k_vec)})")

if __name__ == "__main__":
    main()
