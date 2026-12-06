# ClearExit shield

| Part | Status | Scheduled | Live evaluations | Shared observations | Skipped dependencies | Failed | Live OOMs |
|---|---|---:|---:|---:|---:|---:|---:|
| p0 | complete | 32 | 32 | 0 | 0 | 0 | 0 |
| p1 | complete | 9000 | 9000 | 0 | 0 | 0 | 0 |
| p2 | complete | 4900 | 4307 | 593 | 0 | 0 | 0 |
| p3 | complete | 5120 | 4646 | 474 | 0 | 0 | 0 |
| p4 | complete_with_errors | 4096 | 3664 | 432 | 0 | 9 | 9 |

TTFT is one wall clock from decoded RGB input to synchronized first-token logits. Preparation includes routing, resize, transfer and input selection. ViT and decoder times are inside model TTFT. Selector time inside a ViT exit is also inside ViT time. Peak allocated memory is measured through the synchronized first token. Controller requests verify the live execution signature, first token and realized K before reusing a scored decode. Joint matrix/controller observations share one measured clock. Threshold zero has no requested token budget.

Calibration uses 22 DocVQA, 21 ChartQA and 21 TextVQA validation images. The complete OCRBench image set, legacy pages and both scored panels are excluded.

DocVQA contributed 48 high-resolution panel pages and 22/80 additional unseen high-resolution pages.

## Official selector wall time

| τ | Pages | Exact masks | CPU ms | GPU ms |
|---:|---:|---:|---:|---:|
| 0.0 | 32 | 32 | 28.22 | 7.89 |
| 0.29687500703125 | 32 | 32 | 151.84 | 399.00 |

## p0/legacy

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| geoprune_50 | 32/32 | 0.670 | 0 | — / — | 912.6 / 2420.1 | 11738 | 0.500 / 0.500 |

## p1/ocrbench

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| clearexit_L5_adapt_50 | 1000/1000 | 0.817 | 1000 | 0.817 / 0.839 | 287.9 / 894.9 | 11048 | 0.812 / 0.548 |
| full | 1000/1000 | 0.839 | 1000 | 0.839 / 0.839 | 474.6 / 1658.2 | 13144 | 1.000 / 1.000 |
| geoprune_pre_merger_adapt_50 | 1000/1000 | 0.826 | 1000 | 0.826 / 0.839 | 396.3 / 1277.4 | 11734 | 0.812 / 0.548 |
| naive_resize_50 | 1000/1000 | 0.789 | 1000 | 0.789 / 0.839 | 238.5 / 729.5 | 10813 | 0.502 / 0.501 |
| naive_resize_adapt_50 | 1000/1000 | 0.827 | 1000 | 0.827 / 0.839 | 240.5 / 745.2 | 10813 | 0.813 / 0.548 |
| pixelprune_adapt_50 | 1000/1000 | 0.830 | 1000 | 0.830 / 0.839 | 272.0 / 951.3 | 10702 | 0.823 / 0.457 |
| pixelprune_tau0 | 1000/1000 | 0.838 | 1000 | 0.838 / 0.839 | 289.9 / 1304.2 | 10992 | 0.909 / 0.660 |
| pixelprune_tau_50 | 1000/1000 | 0.785 | 1000 | 0.785 / 0.839 | 276.8 / 967.8 | 10702 | 0.668 / 0.429 |
| previt_grad_adapt_50 | 1000/1000 | 0.824 | 1000 | 0.824 / 0.839 | 247.6 / 762.1 | 10789 | 0.812 / 0.548 |

| OCRBench subset | Arm | Correct / prompts | Completed |
|---|---|---:|---:|
| Artistic Text Recognition | clearexit_L5_adapt_50 | 48/50 | 50 |
| Artistic Text Recognition | full | 49/50 | 50 |
| Artistic Text Recognition | geoprune_pre_merger_adapt_50 | 49/50 | 50 |
| Artistic Text Recognition | naive_resize_50 | 49/50 | 50 |
| Artistic Text Recognition | naive_resize_adapt_50 | 49/50 | 50 |
| Artistic Text Recognition | pixelprune_adapt_50 | 49/50 | 50 |
| Artistic Text Recognition | pixelprune_tau0 | 49/50 | 50 |
| Artistic Text Recognition | pixelprune_tau_50 | 46/50 | 50 |
| Artistic Text Recognition | previt_grad_adapt_50 | 49/50 | 50 |
| Digit String Recognition | clearexit_L5_adapt_50 | 44/50 | 50 |
| Digit String Recognition | full | 44/50 | 50 |
| Digit String Recognition | geoprune_pre_merger_adapt_50 | 44/50 | 50 |
| Digit String Recognition | naive_resize_50 | 42/50 | 50 |
| Digit String Recognition | naive_resize_adapt_50 | 44/50 | 50 |
| Digit String Recognition | pixelprune_adapt_50 | 44/50 | 50 |
| Digit String Recognition | pixelprune_tau0 | 44/50 | 50 |
| Digit String Recognition | pixelprune_tau_50 | 44/50 | 50 |
| Digit String Recognition | previt_grad_adapt_50 | 44/50 | 50 |
| Doc-oriented VQA | clearexit_L5_adapt_50 | 153/200 | 200 |
| Doc-oriented VQA | full | 169/200 | 200 |
| Doc-oriented VQA | geoprune_pre_merger_adapt_50 | 160/200 | 200 |
| Doc-oriented VQA | naive_resize_50 | 162/200 | 200 |
| Doc-oriented VQA | naive_resize_adapt_50 | 167/200 | 200 |
| Doc-oriented VQA | pixelprune_adapt_50 | 162/200 | 200 |
| Doc-oriented VQA | pixelprune_tau0 | 166/200 | 200 |
| Doc-oriented VQA | pixelprune_tau_50 | 159/200 | 200 |
| Doc-oriented VQA | previt_grad_adapt_50 | 159/200 | 200 |
| Handwriting Recognition | clearexit_L5_adapt_50 | 37/50 | 50 |
| Handwriting Recognition | full | 37/50 | 50 |
| Handwriting Recognition | geoprune_pre_merger_adapt_50 | 37/50 | 50 |
| Handwriting Recognition | naive_resize_50 | 34/50 | 50 |
| Handwriting Recognition | naive_resize_adapt_50 | 37/50 | 50 |
| Handwriting Recognition | pixelprune_adapt_50 | 37/50 | 50 |
| Handwriting Recognition | pixelprune_tau0 | 36/50 | 50 |
| Handwriting Recognition | pixelprune_tau_50 | 32/50 | 50 |
| Handwriting Recognition | previt_grad_adapt_50 | 37/50 | 50 |
| Handwritten Mathematical Expression Recognition | clearexit_L5_adapt_50 | 51/100 | 100 |
| Handwritten Mathematical Expression Recognition | full | 51/100 | 100 |
| Handwritten Mathematical Expression Recognition | geoprune_pre_merger_adapt_50 | 51/100 | 100 |
| Handwritten Mathematical Expression Recognition | naive_resize_50 | 48/100 | 100 |
| Handwritten Mathematical Expression Recognition | naive_resize_adapt_50 | 51/100 | 100 |
| Handwritten Mathematical Expression Recognition | pixelprune_adapt_50 | 51/100 | 100 |
| Handwritten Mathematical Expression Recognition | pixelprune_tau0 | 51/100 | 100 |
| Handwritten Mathematical Expression Recognition | pixelprune_tau_50 | 43/100 | 100 |
| Handwritten Mathematical Expression Recognition | previt_grad_adapt_50 | 51/100 | 100 |
| Irregular Text Recognition | clearexit_L5_adapt_50 | 49/50 | 50 |
| Irregular Text Recognition | full | 49/50 | 50 |
| Irregular Text Recognition | geoprune_pre_merger_adapt_50 | 49/50 | 50 |
| Irregular Text Recognition | naive_resize_50 | 46/50 | 50 |
| Irregular Text Recognition | naive_resize_adapt_50 | 49/50 | 50 |
| Irregular Text Recognition | pixelprune_adapt_50 | 49/50 | 50 |
| Irregular Text Recognition | pixelprune_tau0 | 49/50 | 50 |
| Irregular Text Recognition | pixelprune_tau_50 | 41/50 | 50 |
| Irregular Text Recognition | previt_grad_adapt_50 | 49/50 | 50 |
| Key Information Extraction | clearexit_L5_adapt_50 | 163/200 | 200 |
| Key Information Extraction | full | 168/200 | 200 |
| Key Information Extraction | geoprune_pre_merger_adapt_50 | 166/200 | 200 |
| Key Information Extraction | naive_resize_50 | 151/200 | 200 |
| Key Information Extraction | naive_resize_adapt_50 | 160/200 | 200 |
| Key Information Extraction | pixelprune_adapt_50 | 170/200 | 200 |
| Key Information Extraction | pixelprune_tau0 | 171/200 | 200 |
| Key Information Extraction | pixelprune_tau_50 | 172/200 | 200 |
| Key Information Extraction | previt_grad_adapt_50 | 163/200 | 200 |
| Non-Semantic Text Recognition | clearexit_L5_adapt_50 | 47/50 | 50 |
| Non-Semantic Text Recognition | full | 47/50 | 50 |
| Non-Semantic Text Recognition | geoprune_pre_merger_adapt_50 | 47/50 | 50 |
| Non-Semantic Text Recognition | naive_resize_50 | 47/50 | 50 |
| Non-Semantic Text Recognition | naive_resize_adapt_50 | 47/50 | 50 |
| Non-Semantic Text Recognition | pixelprune_adapt_50 | 47/50 | 50 |
| Non-Semantic Text Recognition | pixelprune_tau0 | 47/50 | 50 |
| Non-Semantic Text Recognition | pixelprune_tau_50 | 39/50 | 50 |
| Non-Semantic Text Recognition | previt_grad_adapt_50 | 47/50 | 50 |
| Regular Text Recognition | clearexit_L5_adapt_50 | 49/50 | 50 |
| Regular Text Recognition | full | 49/50 | 50 |
| Regular Text Recognition | geoprune_pre_merger_adapt_50 | 49/50 | 50 |
| Regular Text Recognition | naive_resize_50 | 50/50 | 50 |
| Regular Text Recognition | naive_resize_adapt_50 | 49/50 | 50 |
| Regular Text Recognition | pixelprune_adapt_50 | 49/50 | 50 |
| Regular Text Recognition | pixelprune_tau0 | 49/50 | 50 |
| Regular Text Recognition | pixelprune_tau_50 | 39/50 | 50 |
| Regular Text Recognition | previt_grad_adapt_50 | 49/50 | 50 |
| Scene Text-centric VQA | clearexit_L5_adapt_50 | 176/200 | 200 |
| Scene Text-centric VQA | full | 176/200 | 200 |
| Scene Text-centric VQA | geoprune_pre_merger_adapt_50 | 174/200 | 200 |
| Scene Text-centric VQA | naive_resize_50 | 160/200 | 200 |
| Scene Text-centric VQA | naive_resize_adapt_50 | 174/200 | 200 |
| Scene Text-centric VQA | pixelprune_adapt_50 | 172/200 | 200 |
| Scene Text-centric VQA | pixelprune_tau0 | 176/200 | 200 |
| Scene Text-centric VQA | pixelprune_tau_50 | 170/200 | 200 |
| Scene Text-centric VQA | previt_grad_adapt_50 | 176/200 | 200 |
| image_disjoint_from_legacy_400 | clearexit_L5_adapt_50 | 451/558 | 558 |
| image_disjoint_from_legacy_400 | full | 464/558 | 558 |
| image_disjoint_from_legacy_400 | geoprune_pre_merger_adapt_50 | 463/558 | 558 |
| image_disjoint_from_legacy_400 | naive_resize_50 | 433/558 | 558 |
| image_disjoint_from_legacy_400 | naive_resize_adapt_50 | 459/558 | 558 |
| image_disjoint_from_legacy_400 | pixelprune_adapt_50 | 458/558 | 558 |
| image_disjoint_from_legacy_400 | pixelprune_tau0 | 461/558 | 558 |
| image_disjoint_from_legacy_400 | pixelprune_tau_50 | 432/558 | 558 |
| image_disjoint_from_legacy_400 | previt_grad_adapt_50 | 456/558 | 558 |
| in_fresh_600 | clearexit_L5_adapt_50 | 484/600 | 600 |
| in_fresh_600 | full | 498/600 | 600 |
| in_fresh_600 | geoprune_pre_merger_adapt_50 | 493/600 | 600 |
| in_fresh_600 | naive_resize_50 | 461/600 | 600 |
| in_fresh_600 | naive_resize_adapt_50 | 490/600 | 600 |
| in_fresh_600 | pixelprune_adapt_50 | 495/600 | 600 |
| in_fresh_600 | pixelprune_tau0 | 497/600 | 600 |
| in_fresh_600 | pixelprune_tau_50 | 470/600 | 600 |
| in_fresh_600 | previt_grad_adapt_50 | 490/600 | 600 |
| in_legacy_400 | clearexit_L5_adapt_50 | 333/400 | 400 |
| in_legacy_400 | full | 341/400 | 400 |
| in_legacy_400 | geoprune_pre_merger_adapt_50 | 333/400 | 400 |
| in_legacy_400 | naive_resize_50 | 328/400 | 400 |
| in_legacy_400 | naive_resize_adapt_50 | 337/400 | 400 |
| in_legacy_400 | pixelprune_adapt_50 | 335/400 | 400 |
| in_legacy_400 | pixelprune_tau0 | 341/400 | 400 |
| in_legacy_400 | pixelprune_tau_50 | 315/400 | 400 |
| in_legacy_400 | previt_grad_adapt_50 | 334/400 | 400 |
| official | clearexit_L5_adapt_50 | 817/1000 | 1000 |
| official | full | 839/1000 | 1000 |
| official | geoprune_pre_merger_adapt_50 | 826/1000 | 1000 |
| official | naive_resize_50 | 789/1000 | 1000 |
| official | naive_resize_adapt_50 | 827/1000 | 1000 |
| official | pixelprune_adapt_50 | 830/1000 | 1000 |
| official | pixelprune_tau0 | 838/1000 | 1000 |
| official | pixelprune_tau_50 | 785/1000 | 1000 |
| official | previt_grad_adapt_50 | 824/1000 | 1000 |

## p2/controller

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| controller_25 | 160/160 | 0.835 | 0 | — / — | 692.9 / 4861.6 | 11050 | 0.435 / 0.267 |
| controller_35 | 160/160 | 0.842 | 0 | — / — | 813.2 / 5655.7 | 11050 | 0.492 / 0.362 |
| controller_50 | 160/160 | 0.865 | 0 | — / — | 983.9 / 7186.8 | 11050 | 0.595 / 0.508 |

- 50% · clearexit 49, full 24, resize 87
- 35% · clearexit 101, full 24, resize 35
- 25% · clearexit 85, full 24, resize 51

## p2/controller_repeats

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| controller_25_repeat1 | 32/32 | 0.833 | 0 | — / — | 305.1 / 782.0 | 9593 | 0.515 / 0.296 |
| controller_25_repeat2 | 32/32 | 0.833 | 0 | — / — | 304.2 / 785.0 | 9593 | 0.515 / 0.296 |
| controller_25_repeat3 | 32/32 | 0.833 | 0 | — / — | 305.6 / 779.8 | 9593 | 0.515 / 0.296 |
| controller_35_repeat1 | 32/32 | 0.833 | 0 | — / — | 351.8 / 926.0 | 9593 | 0.548 / 0.378 |
| controller_35_repeat2 | 32/32 | 0.833 | 0 | — / — | 350.9 / 930.2 | 9593 | 0.548 / 0.378 |
| controller_35_repeat3 | 32/32 | 0.833 | 0 | — / — | 351.3 / 928.8 | 9593 | 0.548 / 0.378 |
| controller_50_repeat1 | 32/32 | 0.833 | 0 | — / — | 400.2 / 1217.7 | 9593 | 0.634 / 0.517 |
| controller_50_repeat2 | 32/32 | 0.833 | 0 | — / — | 399.8 / 1216.9 | 9593 | 0.634 / 0.517 |
| controller_50_repeat3 | 32/32 | 0.833 | 0 | — / — | 401.1 / 1214.6 | 9593 | 0.634 / 0.517 |

- 50% · 32 pages with three live repeats · median within-page CV 0.5% · median max–min TTFT 1.7 ms.
- 35% · 32 pages with three live repeats · median within-page CV 0.8% · median max–min TTFT 2.5 ms.
- 25% · 32 pages with three live repeats · median within-page CV 0.7% · median max–min TTFT 2.1 ms.

## p2/factorial

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| resize_floor0_snap0 | 128/128 | 0.811 | 0 | — / — | 125.6 / 167.2 | 8625 | 0.504 / 0.504 |
| resize_floor0_snap1 | 128/128 | 0.807 | 0 | — / — | 127.4 / 182.1 | 8630 | 0.532 / 0.526 |
| resize_floor1_snap0 | 128/128 | 0.836 | 0 | — / — | 127.4 / 163.3 | 8625 | 0.584 / 0.554 |
| resize_floor1_snap1 | 128/128 | 0.831 | 0 | — / — | 128.2 / 181.9 | 8630 | 0.591 / 0.563 |

Pointwise 95% intervals use 10,000 paired page draws within task and DocVQA tail strata.

| Paired contrast | Complete pages | Δ score (pp) [95% CI] | Δ E2E ms [95% CI] |
|---|---:|---:|---:|
| Floor with snap off, N=257–512 | 64 | +4.99 [-1.26, +12.80] | +3.34 [+2.68, +3.95] |
| Snap with floor off, N=257–512 | 64 | +0.30 [-1.26, +3.42] | +1.82 [+1.21, +2.35] |
| Floor × snap, N=257–512 | 64 | -0.30 [-3.42, +1.26] | -1.77 [-2.47, -1.00] |
| Floor with snap off, N=513–1024 | 64 | +0.00 [+0.00, +0.00] | +0.33 [-0.29, +0.93] |
| Snap with floor off, N=513–1024 | 64 | -1.04 [-3.12, +0.00] | +1.87 [+0.73, +3.18] |
| Floor × snap, N=513–1024 | 64 | +0.00 [+0.00, +0.00] | -0.45 [-1.65, +0.72] |

## p2/geo_paired

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| geoprune_post_merger_matched_50 | 80/80 | 0.891 | 0 | — / — | 2941.1 / 11961.9 | 11738 | 0.508 / 0.503 |
| geoprune_pre_merger_matched_50 | 80/80 | 0.916 | 0 | — / — | 2879.8 / 11863.1 | 11738 | 0.508 / 0.503 |

Pointwise 95% intervals use 10,000 paired page draws within task and DocVQA tail strata.

| Paired contrast | Complete pages | Δ score (pp) [95% CI] | Δ E2E ms [95% CI] |
|---|---:|---:|---:|
| GeoPrune pre − post, matched K | 80 | +2.49 [-0.77, +6.74] | -61.25 [-67.40, -53.18] |

## p2/matrix

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| clearexit_L5_matched_25 | 160/160 | 0.823 | 160 | 0.823 / 0.877 | 699.8 / 4861.6 | 11050 | 0.435 / 0.267 |
| clearexit_L5_matched_35 | 160/160 | 0.840 | 160 | 0.840 / 0.877 | 817.0 / 5655.7 | 11050 | 0.492 / 0.362 |
| clearexit_L5_matched_50 | 160/160 | 0.881 | 160 | 0.881 / 0.877 | 1019.6 / 7186.8 | 11050 | 0.595 / 0.508 |
| full | 160/160 | 0.877 | 160 | 0.877 / 0.877 | 1927.8 / 14374.1 | 13149 | 1.000 / 1.000 |
| naive_resize_25 | 160/160 | 0.817 | 160 | 0.817 / 0.877 | 392.5 / 2236.1 | 9652 | 0.253 / 0.252 |
| naive_resize_35 | 160/160 | 0.828 | 160 | 0.828 / 0.877 | 539.6 / 3281.1 | 10121 | 0.351 / 0.350 |
| naive_resize_50 | 160/160 | 0.850 | 160 | 0.850 / 0.877 | 793.3 / 5219.9 | 10813 | 0.502 / 0.500 |
| naive_resize_adapt_25 | 160/160 | 0.890 | 160 | 0.890 / 0.877 | 396.5 / 2257.8 | 9652 | 0.435 / 0.267 |
| naive_resize_adapt_35 | 160/160 | 0.876 | 160 | 0.876 / 0.877 | 545.7 / 3282.6 | 10121 | 0.492 / 0.362 |
| naive_resize_adapt_50 | 160/160 | 0.865 | 160 | 0.865 / 0.877 | 798.8 / 5209.5 | 10829 | 0.595 / 0.508 |
| pixelprune_adapt_25 | 160/160 | 0.610 | 160 | 0.610 / 0.877 | 705.8 / 2809.9 | 10704 | 0.433 / 0.228 |
| pixelprune_adapt_35 | 160/160 | 0.778 | 160 | 0.778 / 0.877 | 756.8 / 2890.9 | 10704 | 0.469 / 0.275 |
| pixelprune_adapt_50 | 160/160 | 0.869 | 160 | 0.869 / 0.877 | 831.2 / 3000.7 | 10704 | 0.539 / 0.336 |
| pixelprune_tau0 | 160/160 | 0.888 | 160 | 0.888 / 0.877 | 967.3 / 2976.3 | 10704 | 0.777 / 0.572 |
| pixelprune_tau_25 | 160/160 | 0.498 | 160 | 0.498 / 0.877 | 704.0 / 2796.7 | 10704 | 0.245 / 0.202 |
| pixelprune_tau_35 | 160/160 | 0.688 | 160 | 0.688 / 0.877 | 758.3 / 2919.1 | 10704 | 0.330 / 0.261 |
| pixelprune_tau_50 | 160/160 | 0.850 | 160 | 0.850 / 0.877 | 832.0 / 2974.0 | 10704 | 0.469 / 0.330 |
| previt_grad_matched_25 | 160/160 | 0.810 | 160 | 0.810 / 0.877 | 457.7 / 2860.7 | 10704 | 0.435 / 0.267 |
| previt_grad_matched_35 | 160/160 | 0.860 | 160 | 0.860 / 0.877 | 594.1 / 3815.1 | 10704 | 0.492 / 0.362 |
| previt_grad_matched_50 | 160/160 | 0.874 | 160 | 0.874 / 0.877 | 831.5 / 5655.6 | 10796 | 0.595 / 0.508 |

Pointwise 95% intervals use 10,000 paired page draws within task and DocVQA tail strata.

| Paired contrast | Complete pages | Δ score (pp) [95% CI] | Δ E2E ms [95% CI] |
|---|---:|---:|---:|
| ClearExit − adaptive resize, 50% | 160 | +1.63 [-2.20, +5.55] | +220.79 [+166.04, +280.62] |
| ClearExit − adaptive resize, 35% | 160 | -3.53 [-7.84, +0.48] | +271.26 [+205.76, +343.01] |
| Change in ClearExit − resize, 35% minus 50% | 160 | -5.16 [-9.37, -1.12] | +50.47 [+39.17, +63.02] |
| ClearExit − adaptive resize, 25% | 160 | -6.75 [-12.38, -1.33] | +303.25 [+231.40, +382.40] |
| Change in ClearExit − resize, 25% minus 50% | 160 | -8.38 [-14.12, -3.07] | +82.46 [+64.73, +102.14] |

## p2/pixel_k_replay

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| clearexit_L5_at_pixelprune_tau0 | 32/32 | 0.823 | 0 | — / — | 636.1 / 2124.2 | 10313 | 0.839 / 0.801 |
| clearexit_L5_at_pixelprune_tau_50 | 32/32 | 0.760 | 0 | — / — | 370.0 / 1183.8 | 9593 | 0.504 / 0.381 |
| naive_resize_at_pixelprune_tau0 | 32/32 | 0.854 | 0 | — / — | 607.8 / 2116.2 | 10506 | 0.839 / 0.802 |
| naive_resize_at_pixelprune_tau_50 | 32/32 | 0.792 | 0 | — / — | 283.3 / 871.7 | 9444 | 0.504 / 0.381 |

## p2/tail

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| clearexit_L5_matched_50 | 22/22 | 0.917 | 22 | 0.917 / 0.922 | 1945.6 / 6982.4 | 11044 | 0.503 / 0.503 |
| full | 22/22 | 0.922 | 22 | 0.922 / 0.922 | 3768.0 / 13958.0 | 13136 | 1.000 / 1.000 |
| naive_resize_adapt_50 | 22/22 | 0.914 | 22 | 0.914 / 0.922 | 1519.2 / 5112.3 | 10813 | 0.503 / 0.503 |
| pixelprune_adapt_50 | 22/22 | 0.895 | 22 | 0.895 / 0.922 | 1488.2 / 2962.6 | 10698 | 0.341 / 0.292 |
| pixelprune_tau_50 | 22/22 | 0.895 | 22 | 0.895 / 0.922 | 1488.3 / 2945.0 | 10698 | 0.341 / 0.292 |
| previt_grad_matched_50 | 22/22 | 0.917 | 22 | 0.917 / 0.922 | 1578.9 / 5482.6 | 10781 | 0.503 / 0.503 |

Pointwise 95% intervals use 10,000 paired page draws within task and DocVQA tail strata.

| Paired contrast | Complete pages | Δ score (pp) [95% CI] | Δ E2E ms [95% CI] |
|---|---:|---:|---:|
| ClearExit − adaptive resize, 50% | 22 | +0.37 [+0.00, +1.12] | +426.40 [+256.22, +657.86] |

## p3/attribution

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| residual_absent_sobel0_anchors0 | 96/96 | 0.648 | 0 | — / — | 710.1 / 1109.8 | 15554 | 0.516 / 0.519 |
| residual_absent_sobel0_anchors1 | 96/96 | 0.680 | 0 | — / — | 710.9 / 1107.6 | 15554 | 0.516 / 0.519 |
| residual_absent_sobel1_anchors0 | 96/96 | 0.868 | 0 | — / — | 710.5 / 1109.1 | 15554 | 0.516 / 0.519 |
| residual_absent_sobel1_anchors1 | 96/96 | 0.857 | 0 | — / — | 710.7 / 1109.3 | 15554 | 0.516 / 0.519 |
| residual_cached_L5_sobel0_anchors0 | 96/96 | 0.868 | 0 | — / — | 722.0 / 1119.5 | 15554 | 0.516 / 0.519 |
| residual_cached_L5_sobel0_anchors1 | 96/96 | 0.837 | 0 | — / — | 722.4 / 1118.8 | 15554 | 0.516 / 0.519 |
| residual_cached_L5_sobel1_anchors0 | 96/96 | 0.857 | 0 | — / — | 723.0 / 1120.8 | 15554 | 0.516 / 0.519 |
| residual_cached_L5_sobel1_anchors1 | 96/96 | 0.854 | 0 | — / — | 722.9 / 1121.9 | 15554 | 0.516 / 0.519 |
| residual_recomputed_sobel0_anchors0 | 96/96 | 0.828 | 0 | — / — | 736.6 / 1136.0 | 15554 | 0.516 / 0.519 |
| residual_recomputed_sobel0_anchors1 | 96/96 | 0.815 | 0 | — / — | 736.8 / 1135.5 | 15554 | 0.516 / 0.519 |
| residual_recomputed_sobel1_anchors0 | 96/96 | 0.866 | 0 | — / — | 736.6 / 1131.8 | 15554 | 0.516 / 0.519 |
| residual_recomputed_sobel1_anchors1 | 96/96 | 0.851 | 0 | — / — | 738.3 / 1136.4 | 15554 | 0.516 / 0.519 |

Pointwise 95% intervals use 10,000 paired page draws within task and DocVQA tail strata.

| Paired contrast | Complete pages | Δ score (pp) [95% CI] | Δ E2E ms [95% CI] |
|---|---:|---:|---:|
| Cached L5 − absent, Sobel and anchors enabled | 96 | -0.33 [-5.34, +4.69] | +12.18 [+11.30, +13.06] |

| Residual vs absent | Sobel | Anchors | Paired pages | Δ score | Δ E2E ms | Δ selector ms |
|---|---:|---:|---:|---:|---:|---:|
| cached_L5 | 0 | 0 | 96 | 0.220 | 11.868 | 21.950 |
| cached_L5 | 0 | 1 | 96 | 0.157 | 11.518 | 22.504 |
| cached_L5 | 1 | 0 | 96 | -0.011 | 12.508 | 22.010 |
| cached_L5 | 1 | 1 | 96 | -0.003 | 12.180 | 21.983 |
| recomputed | 0 | 0 | 96 | 0.180 | 26.467 | 45.000 |
| recomputed | 0 | 1 | 96 | 0.135 | 25.905 | 45.161 |
| recomputed | 1 | 0 | 96 | -0.003 | 26.100 | 44.632 |
| recomputed | 1 | 1 | 96 | -0.007 | 27.613 | 44.586 |

## p3/controller

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| controller_25 | 160/160 | 0.639 | 0 | — / — | 429.1 / 801.0 | 15504 | 0.260 / 0.265 |
| controller_35 | 160/160 | 0.709 | 0 | — / — | 485.2 / 804.2 | 15554 | 0.338 / 0.337 |
| controller_50 | 160/160 | 0.835 | 0 | — / — | 640.6 / 1112.1 | 15555 | 0.541 / 0.531 |

- 50% · clearexit 157, full 3
- 35% · clearexit 157, full 3
- 25% · clearexit 157, full 3

## p3/controller_repeats

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| controller_25_repeat1 | 32/32 | 0.521 | 0 | — / — | 350.5 / 638.5 | 15504 | 0.201 / 0.219 |
| controller_25_repeat2 | 32/32 | 0.521 | 0 | — / — | 351.8 / 639.3 | 15504 | 0.201 / 0.219 |
| controller_25_repeat3 | 32/32 | 0.521 | 0 | — / — | 352.6 / 643.0 | 15504 | 0.201 / 0.219 |
| controller_35_repeat1 | 32/32 | 0.583 | 0 | — / — | 433.3 / 704.1 | 15552 | 0.318 / 0.332 |
| controller_35_repeat2 | 32/32 | 0.583 | 0 | — / — | 433.0 / 699.6 | 15552 | 0.318 / 0.332 |
| controller_35_repeat3 | 32/32 | 0.583 | 0 | — / — | 433.1 / 702.2 | 15552 | 0.318 / 0.332 |
| controller_50_repeat1 | 32/32 | 0.729 | 0 | — / — | 593.6 / 821.0 | 15553 | 0.558 / 0.548 |
| controller_50_repeat2 | 32/32 | 0.729 | 0 | — / — | 592.8 / 815.4 | 15553 | 0.558 / 0.548 |
| controller_50_repeat3 | 32/32 | 0.729 | 0 | — / — | 592.5 / 818.8 | 15553 | 0.558 / 0.548 |

- 50% · 32 pages with three live repeats · median within-page CV 0.7% · median max–min TTFT 7.5 ms.
- 35% · 32 pages with three live repeats · median within-page CV 1.1% · median max–min TTFT 7.4 ms.
- 25% · 32 pages with three live repeats · median within-page CV 0.9% · median max–min TTFT 5.5 ms.

## p3/matrix

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| clearexit_matched_25 | 160/160 | 0.639 | 160 | 0.639 / 0.882 | 429.4 / 801.0 | 15504 | 0.260 / 0.265 |
| clearexit_matched_35 | 160/160 | 0.709 | 160 | 0.709 / 0.882 | 485.3 / 804.2 | 15554 | 0.338 / 0.337 |
| clearexit_matched_50 | 160/160 | 0.835 | 160 | 0.835 / 0.882 | 640.6 / 1112.1 | 15555 | 0.541 / 0.531 |
| full | 160/160 | 0.882 | 160 | 0.882 / 0.882 | 1060.1 / 1658.4 | 15884 | 1.000 / 1.000 |
| internvl_resize_25 | 160/160 | 0.760 | 160 | 0.760 / 0.882 | 330.7 / 671.8 | 15445 | 0.260 / 0.265 |
| internvl_resize_35 | 160/160 | 0.807 | 160 | 0.807 / 0.882 | 395.9 / 704.3 | 15555 | 0.338 / 0.337 |
| internvl_resize_50 | 160/160 | 0.860 | 160 | 0.860 / 0.882 | 576.0 / 1021.2 | 15555 | 0.541 / 0.531 |
| internvl_resize_adapt_25 | 160/160 | 0.760 | 160 | 0.760 / 0.882 | 330.7 / 671.9 | 15445 | 0.260 / 0.265 |
| internvl_resize_adapt_35 | 160/160 | 0.807 | 160 | 0.807 / 0.882 | 396.0 / 706.2 | 15555 | 0.338 / 0.337 |
| internvl_resize_adapt_50 | 160/160 | 0.860 | 160 | 0.860 / 0.882 | 575.4 / 1018.4 | 15555 | 0.541 / 0.531 |
| pixelprune_tile_adapt_25 | 160/160 | 0.613 | 160 | 0.613 / 0.882 | 633.7 / 1065.1 | 15705 | 0.268 / 0.260 |
| pixelprune_tile_adapt_35 | 160/160 | 0.773 | 160 | 0.773 / 0.882 | 699.6 / 1119.4 | 15763 | 0.350 / 0.343 |
| pixelprune_tile_adapt_50 | 160/160 | 0.845 | 160 | 0.845 / 0.882 | 794.1 / 1295.9 | 15819 | 0.476 / 0.469 |
| pixelprune_tile_tau0 | 160/160 | 0.870 | 160 | 0.870 / 0.882 | 836.4 / 1386.8 | 15858 | 0.760 / 0.741 |
| pixelprune_tile_tau_25 | 160/160 | 0.603 | 160 | 0.603 / 0.882 | 623.6 / 1068.6 | 15705 | 0.237 / 0.242 |
| pixelprune_tile_tau_35 | 160/160 | 0.760 | 160 | 0.760 / 0.882 | 696.5 / 1121.1 | 15763 | 0.338 / 0.339 |
| pixelprune_tile_tau_50 | 160/160 | 0.839 | 160 | 0.839 / 0.882 | 794.1 / 1303.4 | 15819 | 0.471 / 0.469 |
| previt_grad_matched_25 | 160/160 | 0.537 | 160 | 0.537 / 0.882 | 358.5 / 706.6 | 15454 | 0.260 / 0.265 |
| previt_grad_matched_35 | 160/160 | 0.627 | 160 | 0.627 / 0.882 | 419.0 / 717.0 | 15554 | 0.338 / 0.337 |
| previt_grad_matched_50 | 160/160 | 0.771 | 160 | 0.771 / 0.882 | 593.0 / 1048.8 | 15555 | 0.541 / 0.531 |

Pointwise 95% intervals use 10,000 paired page draws within task and DocVQA tail strata.

| Paired contrast | Complete pages | Δ score (pp) [95% CI] | Δ E2E ms [95% CI] |
|---|---:|---:|---:|
| ClearExit − adaptive resize, 50% | 160 | -2.48 [-6.94, +1.72] | +65.19 [+61.58, +68.76] |
| ClearExit − adaptive resize, 35% | 160 | -9.84 [-16.09, -3.68] | +89.22 [+85.19, +93.24] |
| Change in ClearExit − resize, 35% minus 50% | 160 | -7.36 [-13.51, -1.41] | +24.03 [+20.19, +28.09] |
| ClearExit − adaptive resize, 25% | 160 | -12.16 [-19.14, -5.11] | +98.70 [+94.68, +102.67] |
| Change in ClearExit − resize, 25% minus 50% | 160 | -9.69 [-16.93, -2.40] | +33.50 [+30.09, +36.96] |

## p4/controller

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| controller_25 | 160/160 | 0.854 | 0 | — / — | 1113.3 / 7796.9 | 19582 | 0.435 / 0.267 |
| controller_35 | 160/160 | 0.879 | 0 | — / — | 1296.6 / 8949.5 | 19582 | 0.492 / 0.362 |
| controller_50 | 160/160 | 0.884 | 0 | — / — | 1542.8 / 11008.6 | 19582 | 0.595 / 0.508 |

- 50% · clearexit 49, full 24, resize 87
- 35% · clearexit 101, full 24, resize 35
- 25% · clearexit 85, full 24, resize 51

## p4/controller_repeats

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| controller_25_repeat1 | 32/32 | 0.854 | 0 | — / — | 487.6 / 1264.8 | 17970 | 0.515 / 0.296 |
| controller_25_repeat2 | 32/32 | 0.854 | 0 | — / — | 486.1 / 1262.0 | 17970 | 0.515 / 0.296 |
| controller_25_repeat3 | 32/32 | 0.854 | 0 | — / — | 486.8 / 1258.7 | 17970 | 0.515 / 0.296 |
| controller_35_repeat1 | 32/32 | 0.854 | 0 | — / — | 559.8 / 1502.8 | 17970 | 0.548 / 0.378 |
| controller_35_repeat2 | 32/32 | 0.854 | 0 | — / — | 559.0 / 1512.4 | 17970 | 0.548 / 0.378 |
| controller_35_repeat3 | 32/32 | 0.854 | 0 | — / — | 560.4 / 1503.2 | 17970 | 0.548 / 0.378 |
| controller_50_repeat1 | 32/32 | 0.802 | 0 | — / — | 638.8 / 1918.5 | 17970 | 0.634 / 0.517 |
| controller_50_repeat2 | 32/32 | 0.802 | 0 | — / — | 636.4 / 1920.1 | 17970 | 0.634 / 0.517 |
| controller_50_repeat3 | 32/32 | 0.802 | 0 | — / — | 639.8 / 1916.5 | 17970 | 0.634 / 0.517 |

- 50% · 32 pages with three live repeats · median within-page CV 0.7% · median max–min TTFT 5.8 ms.
- 35% · 32 pages with three live repeats · median within-page CV 1.0% · median max–min TTFT 7.2 ms.
- 25% · 32 pages with three live repeats · median within-page CV 0.8% · median max–min TTFT 5.0 ms.

## p4/matrix

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| clearexit_L8_matched_25 | 160/160 | 0.864 | 151 | 0.856 / 0.906 | 1125.6 / 7796.9 | 19582 | 0.435 / 0.267 |
| clearexit_L8_matched_35 | 160/160 | 0.891 | 151 | 0.885 / 0.906 | 1302.9 / 8949.5 | 19582 | 0.492 / 0.362 |
| clearexit_L8_matched_50 | 160/160 | 0.916 | 151 | 0.911 / 0.906 | 1607.2 / 11008.6 | 19582 | 0.595 / 0.508 |
| full | 151/160 | 0.906 | 151 | 0.906 / 0.906 | 1807.2 / 5679.7 | 20076 | 1.000 / 1.000 |
| naive_resize_25 | 160/160 | 0.823 | 151 | 0.813 / 0.906 | 565.4 / 3166.1 | 18118 | 0.253 / 0.252 |
| naive_resize_35 | 160/160 | 0.867 | 151 | 0.866 / 0.906 | 795.5 / 4687.7 | 18670 | 0.351 / 0.350 |
| naive_resize_50 | 160/160 | 0.888 | 151 | 0.881 / 0.906 | 1199.1 / 7542.7 | 19484 | 0.502 / 0.500 |
| naive_resize_adapt_25 | 160/160 | 0.896 | 151 | 0.890 / 0.906 | 590.4 / 3239.4 | 18118 | 0.435 / 0.267 |
| naive_resize_adapt_35 | 160/160 | 0.888 | 151 | 0.882 / 0.906 | 813.1 / 4691.3 | 18670 | 0.492 / 0.362 |
| naive_resize_adapt_50 | 160/160 | 0.893 | 151 | 0.886 / 0.906 | 1212.4 / 7578.1 | 19504 | 0.595 / 0.508 |
| pixelprune_adapt_25 | 160/160 | 0.665 | 151 | 0.646 / 0.906 | 859.3 / 3133.4 | 19168 | 0.433 / 0.228 |
| pixelprune_adapt_35 | 160/160 | 0.800 | 151 | 0.789 / 0.906 | 941.2 / 3226.9 | 19168 | 0.469 / 0.275 |
| pixelprune_adapt_50 | 160/160 | 0.898 | 151 | 0.892 / 0.906 | 1057.8 / 3342.2 | 19168 | 0.539 / 0.336 |
| pixelprune_tau0 | 160/160 | 0.898 | 151 | 0.906 / 0.906 | 1376.0 / 4125.1 | 19168 | 0.777 / 0.572 |
| pixelprune_tau_25 | 160/160 | 0.502 | 151 | 0.473 / 0.906 | 837.4 / 3217.2 | 19168 | 0.245 / 0.202 |
| pixelprune_tau_35 | 160/160 | 0.736 | 151 | 0.720 / 0.906 | 926.1 / 3226.5 | 19168 | 0.330 / 0.261 |
| pixelprune_tau_50 | 160/160 | 0.885 | 151 | 0.879 / 0.906 | 1048.7 / 3312.6 | 19168 | 0.469 / 0.330 |
| previt_grad_matched_25 | 160/160 | 0.843 | 151 | 0.833 / 0.906 | 639.4 / 3693.6 | 19168 | 0.435 / 0.267 |
| previt_grad_matched_35 | 160/160 | 0.880 | 151 | 0.880 / 0.906 | 849.9 / 5098.8 | 19168 | 0.492 / 0.362 |
| previt_grad_matched_50 | 160/160 | 0.904 | 151 | 0.905 / 0.906 | 1235.5 / 7840.2 | 19366 | 0.595 / 0.508 |

Pointwise 95% intervals use 10,000 paired page draws within task and DocVQA tail strata.

| Paired contrast | Complete pages | Δ score (pp) [95% CI] | Δ E2E ms [95% CI] |
|---|---:|---:|---:|
| ClearExit − adaptive resize, 50% | 160 | +2.33 [-0.60, +5.53] | +394.81 [+297.49, +502.08] |
| ClearExit − adaptive resize, 35% | 160 | +0.29 [-3.11, +3.65] | +489.83 [+373.32, +617.82] |
| Change in ClearExit − resize, 35% minus 50% | 160 | -2.04 [-5.63, +1.36] | +95.02 [+75.40, +116.65] |
| ClearExit − adaptive resize, 25% | 160 | -3.19 [-8.06, +1.46] | +535.22 [+408.92, +673.59] |
| Change in ClearExit − resize, 25% minus 50% | 160 | -5.52 [-10.85, -0.39] | +140.40 [+111.61, +172.09] |

## p4/pixel_k_replay

| Arm | Scored / scheduled | Score | Paired n vs full | Paired score / full | Mean / p95 E2E ms | Peak MiB | Mean / pooled retention |
|---|---:|---:|---:|---:|---:|---:|---:|
| clearexit_L8_at_pixelprune_tau0 | 32/32 | 0.875 | 0 | — / — | 976.2 / 3245.3 | 18841 | 0.839 / 0.801 |
| clearexit_L8_at_pixelprune_tau_50 | 32/32 | 0.823 | 0 | — / — | 576.3 / 1890.1 | 17970 | 0.504 / 0.381 |
| naive_resize_at_pixelprune_tau0 | 32/32 | 0.875 | 0 | — / — | 932.0 / 3246.5 | 19123 | 0.839 / 0.802 |
| naive_resize_at_pixelprune_tau_50 | 32/32 | 0.885 | 0 | — / — | 421.7 / 1355.2 | 17873 | 0.504 / 0.381 |
