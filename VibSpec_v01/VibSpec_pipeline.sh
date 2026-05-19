#!/bin/bash


python VibSpec_v01.py \
  --gas res_ES_gas_all.csv \
  --sol res_ES_qmmm_dreem.csv \
  --states 1,2 \
  --T 298 \
  --broadening gaussian \
  --hwhm-cm 400 \
  --center-mode auto \
  --vib-dir ./ \
  --k-type massweighted \
  --k-scale 1e-2 \
  --Emin 1.5 --Emax 4.5 \
  --NMmin 280 --NMmax 600 \
  --osc-dir ./osc_files/ \
  --combine \
  --combined-name QM_MM_total \
  --outdir ./dreem_out_mutual

