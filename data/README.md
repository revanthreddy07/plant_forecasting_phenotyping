# Data

The phenotyping data (LemnaTec imaging, IPK Gatersleben, barley drought experiment
2024/25) are **not included** in this repository because they are unpublished.

To reproduce the results, place the exported table here:

```
data/KP_results_with_metadata.csv
```

Required columns: `PlantID`, `Day Id` (days after sowing), `Genotype (Linie)`,
`Treatment` (`control` / `stress`; other labels such as `extra` are dropped) and the
17 trait columns listed in `configs/default.yaml`.

Without the data you can still run everything on synthetic plants:

```bash
python -m phenoforecast demo
```
