# Persian speaker verification and spoof detection

[گزارش فنی فارسی](release/Technical-Report-FA.pdf) · [ارائه فارسی](release/Defense-FA.pdf)

This repository contains the S0–S9 research implementation, demo, training logs, evaluation tables and public PDF reports. See the [demo instructions](docs/DEMO.md), [reproduction guide](docs/REPRODUCE.md) and [evaluation report](docs/EVALUATION_REPORT.md). Running the demo requires the project assets and trained checkpoints on Drive. Models, audio, private trial scores, editable Office files and institutional templates are excluded.

## Results and limitations

FA-EVAL-120 uses five speaker-disjoint folds, 1,800 genuine and 41,400 impostor comparisons. The liveness experiment adds 3,600 simulated or generated spoofs. Thresholds were selected on validation folds. The study is text-independent and uses simulated telephone channels.

| Measure | Observed | Evidence |
|---|---:|---|
| Speaker EER across the main conditions | 4.11% | [Speaker evaluation](results/reports/s4_stage2v2_ecapa_summary.csv) |
| Speaker false rejection | 10.22%, above 10% | [Operating points](results/reports/s4_stage2v2_ecapa_operating_points.csv) |
| Liveness EER | 5.33% | [Detector results](results/reports/s6b_ens_lcnn_half_rawnet2x2_summary.csv) |
| Integrated FAR and FRR | 0.80% and 12.39%, FRR above 12% | [Fusion, row sa8](results/reports/s7_fusion_ens_lcnn_half_rawnet2x2.csv) |
| Spoof acceptance | 8.44% original, 20.36% after AMR-NB | [Fusion](results/reports/s7_fusion_ens_lcnn_half_rawnet2x2.csv) |
| Latency p95 | 1.22 seconds on two virtual CPUs | [200 requests](results/reports/s8_latency_final_cpu2core_1thread_ens_fft.csv) |

The five-speaker demonstration used public samples. It does not establish live volunteer acceptance or production readiness. An eight-core benchmark and real telephone and replay trials remain outstanding. Use the PDF for stable Persian layout.
