# AgriFusion Phase 6 Step 7 — Residual, Tail Bias, Sequence-Length & Moran's I Analysis

## 1. Target Tail Regimes & Complete vs Partial Subgroups
| target | model_id | subgroup | n_samples | mae | rmse | mean_bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | M01 | Acidic (<6.0) | 149 | 0.95822 | 1.20883 | 0.82576 |
| ph_clean | M01 | Mild Acidic (6.0-6.5) | 103 | 0.60750 | 0.74001 | 0.43553 |
| ph_clean | M01 | Neutral (6.5-7.5) | 593 | 0.39088 | 0.49248 | 0.07569 |
| ph_clean | M01 | Alkaline (>7.5) | 655 | 0.58279 | 0.75268 | -0.56439 |
| ph_clean | M01 | Complete (All 3 Sat) | 1446 | 0.53714 | 0.71467 | -0.10617 |
| ph_clean | M01 | Partial (Missing >=1 Sat) | 54 | 0.78083 | 0.96681 | -0.06233 |
| ph_clean | M02 | Acidic (<6.0) | 149 | 0.88325 | 1.17976 | 0.69518 |
| ph_clean | M02 | Mild Acidic (6.0-6.5) | 103 | 0.72596 | 0.87373 | 0.36032 |
| ph_clean | M02 | Neutral (6.5-7.5) | 593 | 0.52990 | 0.65443 | 0.11223 |
| ph_clean | M02 | Alkaline (>7.5) | 655 | 0.49146 | 0.68683 | -0.39698 |
| ph_clean | M02 | Complete (All 3 Sat) | 1446 | 0.55391 | 0.74273 | -0.03661 |
| ph_clean | M02 | Partial (Missing >=1 Sat) | 54 | 0.76959 | 0.97448 | 0.00298 |
| ph_clean | M03 | Acidic (<6.0) | 149 | 0.98901 | 1.23766 | 0.84722 |
| ph_clean | M03 | Mild Acidic (6.0-6.5) | 103 | 0.67937 | 0.80044 | 0.50129 |
| ph_clean | M03 | Neutral (6.5-7.5) | 593 | 0.41985 | 0.51553 | 0.15741 |
| ph_clean | M03 | Alkaline (>7.5) | 655 | 0.51252 | 0.66078 | -0.48905 |
| ph_clean | M03 | Complete (All 3 Sat) | 1446 | 0.52897 | 0.69211 | -0.03497 |
| ph_clean | M03 | Partial (Missing >=1 Sat) | 54 | 0.68745 | 0.91453 | 0.02677 |
| ph_clean | M03_cap | Acidic (<6.0) | 149 | 0.96856 | 1.22144 | 0.86886 |
| ph_clean | M03_cap | Mild Acidic (6.0-6.5) | 103 | 0.65953 | 0.80494 | 0.51556 |
| ph_clean | M03_cap | Neutral (6.5-7.5) | 593 | 0.42886 | 0.52084 | 0.20306 |
| ph_clean | M03_cap | Alkaline (>7.5) | 655 | 0.50217 | 0.65934 | -0.45962 |
| ph_clean | M03_cap | Complete (All 3 Sat) | 1446 | 0.52360 | 0.68979 | -0.00453 |
| ph_clean | M03_cap | Partial (Missing >=1 Sat) | 54 | 0.71032 | 0.92919 | 0.15693 |
| ph_clean | M04 | Acidic (<6.0) | 149 | 0.84175 | 1.08774 | 0.67787 |
| ph_clean | M04 | Mild Acidic (6.0-6.5) | 103 | 0.55030 | 0.67116 | 0.26667 |
| ph_clean | M04 | Neutral (6.5-7.5) | 593 | 0.38901 | 0.51777 | -0.03616 |
| ph_clean | M04 | Alkaline (>7.5) | 655 | 0.66507 | 0.81337 | -0.64798 |
| ph_clean | M04 | Complete (All 3 Sat) | 1446 | 0.55869 | 0.72878 | -0.21691 |
| ph_clean | M04 | Partial (Missing >=1 Sat) | 54 | 0.75078 | 0.93279 | -0.06947 |
| ph_clean | M05 | Acidic (<6.0) | 149 | 0.89804 | 1.16930 | 0.75841 |
| ph_clean | M05 | Mild Acidic (6.0-6.5) | 103 | 0.66133 | 0.78267 | 0.36592 |
| ph_clean | M05 | Neutral (6.5-7.5) | 593 | 0.44822 | 0.56078 | 0.11605 |
| ph_clean | M05 | Alkaline (>7.5) | 655 | 0.54097 | 0.71249 | -0.49096 |
| ph_clean | M05 | Complete (All 3 Sat) | 1446 | 0.54181 | 0.71587 | -0.07019 |
| ph_clean | M05 | Partial (Missing >=1 Sat) | 54 | 0.71475 | 0.91049 | -0.01057 |
| ph_clean | D01 | Acidic (<6.0) | 149 | 0.98297 | 1.22473 | 0.90817 |
| ph_clean | D01 | Mild Acidic (6.0-6.5) | 103 | 0.63761 | 0.78434 | 0.49746 |
| ph_clean | D01 | Neutral (6.5-7.5) | 593 | 0.43706 | 0.54145 | 0.13235 |
| ph_clean | D01 | Alkaline (>7.5) | 655 | 0.52972 | 0.70162 | -0.48088 |
| ph_clean | D01 | Complete (All 3 Sat) | 1446 | 0.53795 | 0.71096 | -0.03833 |
| ph_clean | D01 | Partial (Missing >=1 Sat) | 54 | 0.74828 | 0.98374 | 0.10161 |
| ph_clean | D05 | Acidic (<6.0) | 149 | 0.98556 | 1.27231 | 0.86884 |
| ph_clean | D05 | Mild Acidic (6.0-6.5) | 103 | 0.69274 | 0.83199 | 0.50205 |
| ph_clean | D05 | Neutral (6.5-7.5) | 593 | 0.48136 | 0.58962 | 0.21338 |
| ph_clean | D05 | Alkaline (>7.5) | 655 | 0.46980 | 0.62665 | -0.39545 |
| ph_clean | D05 | Complete (All 3 Sat) | 1446 | 0.53432 | 0.70899 | 0.03014 |
| ph_clean | D05 | Partial (Missing >=1 Sat) | 54 | 0.71747 | 0.95263 | 0.09452 |
| ph_clean | XGB_A11 | Acidic (<6.0) | 149 | 0.90562 | 1.11044 | 0.82056 |
| ph_clean | XGB_A11 | Mild Acidic (6.0-6.5) | 103 | 0.51298 | 0.64920 | 0.43798 |
| ph_clean | XGB_A11 | Neutral (6.5-7.5) | 593 | 0.36446 | 0.46632 | 0.05945 |
| ph_clean | XGB_A11 | Alkaline (>7.5) | 655 | 0.57111 | 0.71436 | -0.53371 |
| ph_clean | XGB_A11 | Complete (All 3 Sat) | 1446 | 0.51118 | 0.66849 | -0.10324 |
| ph_clean | XGB_A11 | Partial (Missing >=1 Sat) | 54 | 0.71855 | 0.90430 | 0.04331 |
| ph_clean | RF_A10 | Acidic (<6.0) | 149 | 0.98512 | 1.17138 | 0.92691 |
| ph_clean | RF_A10 | Mild Acidic (6.0-6.5) | 103 | 0.50518 | 0.61420 | 0.45230 |
| ph_clean | RF_A10 | Neutral (6.5-7.5) | 593 | 0.32728 | 0.41811 | 0.01467 |
| ph_clean | RF_A10 | Alkaline (>7.5) | 655 | 0.59175 | 0.73090 | -0.56477 |
| ph_clean | RF_A10 | Complete (All 3 Sat) | 1446 | 0.51261 | 0.67319 | -0.11966 |
| ph_clean | RF_A10 | Partial (Missing >=1 Sat) | 54 | 0.72687 | 0.87731 | -0.06472 |
| oc_pct_clean | M01 | Low (<0.40%) | 585 | 0.21202 | 0.25403 | 0.21173 |
| oc_pct_clean | M01 | Medium (0.40-0.75%) | 623 | 0.11363 | 0.16590 | 0.00609 |
| oc_pct_clean | M01 | High (>0.75%) | 292 | 0.59305 | 0.76756 | -0.56734 |
| oc_pct_clean | M01 | Complete (All 3 Sat) | 1446 | 0.24657 | 0.39117 | -0.02375 |
| oc_pct_clean | M01 | Partial (Missing >=1 Sat) | 54 | 0.21213 | 0.32393 | -0.06786 |
| oc_pct_clean | M02 | Low (<0.40%) | 585 | 0.16874 | 0.22431 | 0.16094 |
| oc_pct_clean | M02 | Medium (0.40-0.75%) | 623 | 0.13062 | 0.18358 | -0.02989 |
| oc_pct_clean | M02 | High (>0.75%) | 292 | 0.61738 | 0.78992 | -0.59257 |
| oc_pct_clean | M02 | Complete (All 3 Sat) | 1446 | 0.24094 | 0.39588 | -0.06384 |
| oc_pct_clean | M02 | Partial (Missing >=1 Sat) | 54 | 0.22156 | 0.33351 | -0.09603 |
| oc_pct_clean | M03 | Low (<0.40%) | 585 | 0.19290 | 0.23980 | 0.19130 |
| oc_pct_clean | M03 | Medium (0.40-0.75%) | 623 | 0.12109 | 0.17513 | -0.02070 |
| oc_pct_clean | M03 | High (>0.75%) | 292 | 0.61114 | 0.78066 | -0.58885 |
| oc_pct_clean | M03 | Complete (All 3 Sat) | 1446 | 0.24569 | 0.39442 | -0.04605 |
| oc_pct_clean | M03 | Partial (Missing >=1 Sat) | 54 | 0.21254 | 0.32639 | -0.11744 |
| oc_pct_clean | M03_cap | Low (<0.40%) | 585 | 0.19635 | 0.25319 | 0.19278 |
| oc_pct_clean | M03_cap | Medium (0.40-0.75%) | 623 | 0.13286 | 0.20447 | -0.00108 |
| oc_pct_clean | M03_cap | High (>0.75%) | 292 | 0.59302 | 0.78077 | -0.55638 |
| oc_pct_clean | M03_cap | Complete (All 3 Sat) | 1446 | 0.24883 | 0.40428 | -0.03043 |
| oc_pct_clean | M03_cap | Partial (Missing >=1 Sat) | 54 | 0.20344 | 0.31092 | -0.11764 |
| oc_pct_clean | M04 | Low (<0.40%) | 585 | 0.21774 | 0.26043 | 0.21357 |
| oc_pct_clean | M04 | Medium (0.40-0.75%) | 623 | 0.11405 | 0.16298 | 0.00544 |
| oc_pct_clean | M04 | High (>0.75%) | 292 | 0.59746 | 0.78405 | -0.58191 |
| oc_pct_clean | M04 | Complete (All 3 Sat) | 1446 | 0.24989 | 0.39948 | -0.02586 |
| oc_pct_clean | M04 | Partial (Missing >=1 Sat) | 54 | 0.21375 | 0.30347 | -0.07757 |
| oc_pct_clean | M05 | Low (<0.40%) | 585 | 0.21437 | 0.25053 | 0.21102 |
| oc_pct_clean | M05 | Medium (0.40-0.75%) | 623 | 0.10863 | 0.14957 | -0.00399 |
| oc_pct_clean | M05 | High (>0.75%) | 292 | 0.61461 | 0.79435 | -0.60032 |
| oc_pct_clean | M05 | Complete (All 3 Sat) | 1446 | 0.24994 | 0.39829 | -0.03426 |
| oc_pct_clean | M05 | Partial (Missing >=1 Sat) | 54 | 0.20626 | 0.31981 | -0.08882 |
| oc_pct_clean | D01 | Low (<0.40%) | 585 | 0.20015 | 0.23826 | 0.19770 |
| oc_pct_clean | D01 | Medium (0.40-0.75%) | 623 | 0.11202 | 0.15944 | -0.00625 |
| oc_pct_clean | D01 | High (>0.75%) | 292 | 0.61112 | 0.78668 | -0.59566 |
| oc_pct_clean | D01 | Complete (All 3 Sat) | 1446 | 0.24497 | 0.39380 | -0.04003 |
| oc_pct_clean | D01 | Partial (Missing >=1 Sat) | 54 | 0.20560 | 0.31931 | -0.07935 |
| oc_pct_clean | D05 | Low (<0.40%) | 585 | 0.19731 | 0.24090 | 0.19568 |
| oc_pct_clean | D05 | Medium (0.40-0.75%) | 623 | 0.11411 | 0.15624 | -0.02311 |
| oc_pct_clean | D05 | High (>0.75%) | 292 | 0.61818 | 0.79033 | -0.60857 |
| oc_pct_clean | D05 | Complete (All 3 Sat) | 1446 | 0.24595 | 0.39532 | -0.04874 |
| oc_pct_clean | D05 | Partial (Missing >=1 Sat) | 54 | 0.21082 | 0.32123 | -0.13242 |
| oc_pct_clean | XGB_A11 | Low (<0.40%) | 585 | 0.23443 | 0.27824 | 0.23246 |
| oc_pct_clean | XGB_A11 | Medium (0.40-0.75%) | 623 | 0.12961 | 0.18701 | 0.03125 |
| oc_pct_clean | XGB_A11 | High (>0.75%) | 292 | 0.57726 | 0.76661 | -0.54762 |
| oc_pct_clean | XGB_A11 | Complete (All 3 Sat) | 1446 | 0.25828 | 0.40140 | -0.00441 |
| oc_pct_clean | XGB_A11 | Partial (Missing >=1 Sat) | 54 | 0.24044 | 0.32477 | 0.03575 |
| oc_pct_clean | RF_A10 | Low (<0.40%) | 585 | 0.24232 | 0.28212 | 0.24152 |
| oc_pct_clean | RF_A10 | Medium (0.40-0.75%) | 623 | 0.12110 | 0.16664 | 0.03803 |
| oc_pct_clean | RF_A10 | High (>0.75%) | 292 | 0.57152 | 0.76443 | -0.54956 |
| oc_pct_clean | RF_A10 | Complete (All 3 Sat) | 1446 | 0.25782 | 0.39799 | 0.00452 |
| oc_pct_clean | RF_A10 | Partial (Missing >=1 Sat) | 54 | 0.20885 | 0.31768 | -0.03739 |

## 2. Error Stratification by Sentinel-2 Sequence Length
| target | model_id | s2_length_bin | n_samples | mae | rmse | mean_bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | M01 | S2 Missing (0) | 23 | 0.90042 | 1.07321 | 0.00559 |
| ph_clean | M01 | S2 Short (1-5) | 487 | 0.54974 | 0.70472 | -0.08961 |
| ph_clean | M01 | S2 Medium (6-10) | 700 | 0.54103 | 0.72987 | -0.07554 |
| ph_clean | M01 | S2 Dense (11+) | 290 | 0.52314 | 0.71385 | -0.20865 |
| ph_clean | M02 | S2 Missing (0) | 23 | 0.90280 | 1.06550 | 0.08210 |
| ph_clean | M02 | S2 Short (1-5) | 487 | 0.54937 | 0.72218 | -0.00420 |
| ph_clean | M02 | S2 Medium (6-10) | 700 | 0.57459 | 0.77383 | -0.02280 |
| ph_clean | M02 | S2 Dense (11+) | 290 | 0.52410 | 0.71845 | -0.12638 |
| ph_clean | M03 | S2 Missing (0) | 23 | 0.88422 | 1.09019 | 0.09003 |
| ph_clean | M03 | S2 Short (1-5) | 487 | 0.52981 | 0.68772 | -0.00188 |
| ph_clean | M03 | S2 Medium (6-10) | 700 | 0.54985 | 0.71589 | -0.02192 |
| ph_clean | M03 | S2 Dense (11+) | 290 | 0.47849 | 0.64702 | -0.12044 |
| ph_clean | M03_cap | S2 Missing (0) | 23 | 0.87990 | 1.06947 | 0.21575 |
| ph_clean | M03_cap | S2 Short (1-5) | 487 | 0.52109 | 0.67990 | 0.04603 |
| ph_clean | M03_cap | S2 Medium (6-10) | 700 | 0.54612 | 0.71906 | 0.00611 |
| ph_clean | M03_cap | S2 Dense (11+) | 290 | 0.47996 | 0.64669 | -0.10251 |
| ph_clean | M04 | S2 Missing (0) | 23 | 0.87501 | 1.06461 | 0.03056 |
| ph_clean | M04 | S2 Short (1-5) | 487 | 0.55227 | 0.71114 | -0.19412 |
| ph_clean | M04 | S2 Medium (6-10) | 700 | 0.57605 | 0.75288 | -0.19801 |
| ph_clean | M04 | S2 Dense (11+) | 290 | 0.53825 | 0.70920 | -0.29295 |
| ph_clean | M05 | S2 Missing (0) | 23 | 0.83889 | 1.03335 | 0.08567 |
| ph_clean | M05 | S2 Short (1-5) | 487 | 0.54032 | 0.70341 | -0.07375 |
| ph_clean | M05 | S2 Medium (6-10) | 700 | 0.56444 | 0.74429 | -0.03704 |
| ph_clean | M05 | S2 Dense (11+) | 290 | 0.49832 | 0.67595 | -0.14551 |
| ph_clean | D01 | S2 Missing (0) | 23 | 0.89119 | 1.12653 | 0.27382 |
| ph_clean | D01 | S2 Short (1-5) | 487 | 0.53334 | 0.69814 | 0.02845 |
| ph_clean | D01 | S2 Medium (6-10) | 700 | 0.56033 | 0.74169 | -0.03595 |
| ph_clean | D01 | S2 Dense (11+) | 290 | 0.50282 | 0.67344 | -0.15493 |
| ph_clean | D05 | S2 Missing (0) | 23 | 0.88984 | 1.11267 | 0.23845 |
| ph_clean | D05 | S2 Short (1-5) | 487 | 0.55714 | 0.73355 | 0.03862 |
| ph_clean | D05 | S2 Medium (6-10) | 700 | 0.55071 | 0.73030 | 0.05854 |
| ph_clean | D05 | S2 Dense (11+) | 290 | 0.46235 | 0.62147 | -0.05720 |
| ph_clean | XGB_A11 | S2 Missing (0) | 23 | 0.91598 | 1.10434 | 0.17270 |
| ph_clean | XGB_A11 | S2 Short (1-5) | 487 | 0.51180 | 0.66402 | -0.08235 |
| ph_clean | XGB_A11 | S2 Medium (6-10) | 700 | 0.51941 | 0.68033 | -0.07264 |
| ph_clean | XGB_A11 | S2 Dense (11+) | 290 | 0.49680 | 0.65277 | -0.20681 |
| ph_clean | RF_A10 | S2 Missing (0) | 23 | 0.90044 | 1.06217 | 0.08076 |
| ph_clean | RF_A10 | S2 Short (1-5) | 487 | 0.52761 | 0.67194 | -0.10776 |
| ph_clean | RF_A10 | S2 Medium (6-10) | 700 | 0.51757 | 0.68748 | -0.09290 |
| ph_clean | RF_A10 | S2 Dense (11+) | 290 | 0.48460 | 0.64382 | -0.20990 |
| oc_pct_clean | M01 | S2 Missing (0) | 23 | 0.23094 | 0.35006 | -0.01170 |
| oc_pct_clean | M01 | S2 Short (1-5) | 487 | 0.27129 | 0.39812 | -0.05449 |
| oc_pct_clean | M01 | S2 Medium (6-10) | 700 | 0.22639 | 0.38947 | -0.01211 |
| oc_pct_clean | M01 | S2 Dense (11+) | 290 | 0.24861 | 0.37482 | -0.00937 |
| oc_pct_clean | M02 | S2 Missing (0) | 23 | 0.22030 | 0.34654 | -0.04951 |
| oc_pct_clean | M02 | S2 Short (1-5) | 487 | 0.26684 | 0.40151 | -0.09477 |
| oc_pct_clean | M02 | S2 Medium (6-10) | 700 | 0.22132 | 0.39487 | -0.05020 |
| oc_pct_clean | M02 | S2 Dense (11+) | 290 | 0.24282 | 0.38152 | -0.05197 |
| oc_pct_clean | M03 | S2 Missing (0) | 23 | 0.20800 | 0.33136 | -0.07160 |
| oc_pct_clean | M03 | S2 Short (1-5) | 487 | 0.27195 | 0.40934 | -0.09836 |
| oc_pct_clean | M03 | S2 Medium (6-10) | 700 | 0.22592 | 0.38933 | -0.02567 |
| oc_pct_clean | M03 | S2 Dense (11+) | 290 | 0.24613 | 0.37357 | -0.01868 |
| oc_pct_clean | M03_cap | S2 Missing (0) | 23 | 0.20475 | 0.30989 | -0.06320 |
| oc_pct_clean | M03_cap | S2 Short (1-5) | 487 | 0.27557 | 0.41031 | -0.07001 |
| oc_pct_clean | M03_cap | S2 Medium (6-10) | 700 | 0.22846 | 0.40647 | -0.01460 |
| oc_pct_clean | M03_cap | S2 Dense (11+) | 290 | 0.24817 | 0.37921 | -0.01585 |
| oc_pct_clean | M04 | S2 Missing (0) | 23 | 0.21000 | 0.28843 | -0.01746 |
| oc_pct_clean | M04 | S2 Short (1-5) | 487 | 0.27634 | 0.40966 | -0.06813 |
| oc_pct_clean | M04 | S2 Medium (6-10) | 700 | 0.23058 | 0.40143 | -0.01190 |
| oc_pct_clean | M04 | S2 Dense (11+) | 290 | 0.24853 | 0.36805 | 0.00111 |
| oc_pct_clean | M05 | S2 Missing (0) | 23 | 0.21699 | 0.33705 | -0.05766 |
| oc_pct_clean | M05 | S2 Short (1-5) | 487 | 0.27717 | 0.40596 | -0.07095 |
| oc_pct_clean | M05 | S2 Medium (6-10) | 700 | 0.22654 | 0.39444 | -0.02036 |
| oc_pct_clean | M05 | S2 Dense (11+) | 290 | 0.25516 | 0.38562 | -0.01451 |
| oc_pct_clean | D01 | S2 Missing (0) | 23 | 0.20758 | 0.33440 | -0.04316 |
| oc_pct_clean | D01 | S2 Short (1-5) | 487 | 0.27119 | 0.40010 | -0.06931 |
| oc_pct_clean | D01 | S2 Medium (6-10) | 700 | 0.22488 | 0.39315 | -0.02729 |
| oc_pct_clean | D01 | S2 Dense (11+) | 290 | 0.24504 | 0.37612 | -0.02869 |
| oc_pct_clean | D05 | S2 Missing (0) | 23 | 0.22223 | 0.34044 | -0.10266 |
| oc_pct_clean | D05 | S2 Short (1-5) | 487 | 0.26956 | 0.40219 | -0.09477 |
| oc_pct_clean | D05 | S2 Medium (6-10) | 700 | 0.22464 | 0.39417 | -0.03179 |
| oc_pct_clean | D05 | S2 Dense (11+) | 290 | 0.25307 | 0.37757 | -0.02366 |
| oc_pct_clean | XGB_A11 | S2 Missing (0) | 23 | 0.25011 | 0.35531 | 0.08083 |
| oc_pct_clean | XGB_A11 | S2 Short (1-5) | 487 | 0.28045 | 0.40233 | -0.03753 |
| oc_pct_clean | XGB_A11 | S2 Medium (6-10) | 700 | 0.23755 | 0.40116 | 0.00945 |
| oc_pct_clean | XGB_A11 | S2 Dense (11+) | 290 | 0.26839 | 0.39082 | 0.01848 |
| oc_pct_clean | RF_A10 | S2 Missing (0) | 23 | 0.22742 | 0.36461 | -0.00628 |
| oc_pct_clean | RF_A10 | S2 Short (1-5) | 487 | 0.28220 | 0.40020 | -0.02668 |
| oc_pct_clean | RF_A10 | S2 Medium (6-10) | 700 | 0.23488 | 0.39731 | 0.01901 |
| oc_pct_clean | RF_A10 | S2 Dense (11+) | 290 | 0.26556 | 0.38479 | 0.01498 |

## 3. Block-Level Spatial Autocorrelation (Moran's I, k=6)
| target | model_id | n_blocks | moran_i | z_score |
| :--- | :--- | :--- | :--- | :--- |
| ph_clean | M01 | 233 | 0.2470 | 6.9986 |
| ph_clean | M02 | 233 | 0.1894 | 5.3941 |
| ph_clean | M03 | 233 | 0.2620 | 7.4152 |
| ph_clean | M03_cap | 233 | 0.2781 | 7.8652 |
| ph_clean | M04 | 233 | 0.2404 | 6.8135 |
| ph_clean | M05 | 233 | 0.2194 | 6.2292 |
| ph_clean | D01 | 233 | 0.2523 | 7.1447 |
| ph_clean | D05 | 233 | 0.2141 | 6.0831 |
| ph_clean | XGB_A11 | 233 | 0.1833 | 5.2253 |
| ph_clean | RF_A10 | 233 | 0.2259 | 6.4106 |
| oc_pct_clean | M01 | 233 | 0.0968 | 2.8169 |
| oc_pct_clean | M02 | 233 | 0.0773 | 2.2714 |
| oc_pct_clean | M03 | 233 | 0.0819 | 2.3993 |
| oc_pct_clean | M03_cap | 233 | 0.0793 | 2.3292 |
| oc_pct_clean | M04 | 233 | 0.0803 | 2.3573 |
| oc_pct_clean | M05 | 233 | 0.1029 | 2.9861 |
| oc_pct_clean | D01 | 233 | 0.0834 | 2.4431 |
| oc_pct_clean | D05 | 233 | 0.1046 | 3.0327 |
| oc_pct_clean | XGB_A11 | 233 | 0.0897 | 2.6183 |
| oc_pct_clean | RF_A10 | 233 | 0.1041 | 3.0195 |

## 4. Agroclimatic Regional Residuals
| target | model_id | agroclimatic_region | n_samples | mae | rmse | mean_bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | M03 | Central Plateau & Hills | 232 | 0.4658 | 0.6199 | 0.2371 |
| ph_clean | M03 | East Coast & Eastern Plateau | 13 | 1.1702 | 1.3278 | 1.0375 |
| ph_clean | M03 | East Coast & Southern Plains | 93 | 0.7668 | 1.0122 | 0.2243 |
| ph_clean | M03 | Eastern Himalayas | 40 | 0.5418 | 0.6156 | 0.0236 |
| ph_clean | M03 | Eastern Himalayas & Brahmaputra | 4 | 0.4004 | 0.6453 | 0.4004 |
| ph_clean | M03 | Eastern Plateau & Hills | 118 | 0.6516 | 0.8189 | -0.1944 |
| ph_clean | M03 | Gujarat Plains & Arid West | 41 | 0.4394 | 0.5643 | 0.1119 |
| ph_clean | M03 | Middle Gangetic Plains | 8 | 0.6712 | 0.7837 | -0.0231 |
| ph_clean | M03 | Southern & Western Plateau | 179 | 0.6323 | 0.7739 | -0.0444 |
| ph_clean | M03 | Southern Plateau & East Coast | 160 | 0.7301 | 0.8944 | -0.1446 |
| ph_clean | M03 | Trans-Gangetic Plains | 6 | 0.6555 | 0.7128 | -0.5875 |
| ph_clean | M03 | Trans-Himalayan Arid | 1 | 0.5974 | 0.5974 | -0.5974 |
| ph_clean | M03 | Upper & Middle Gangetic Plains | 171 | 0.2988 | 0.3588 | 0.0557 |
| ph_clean | M03 | West Coast Plains | 6 | 1.1740 | 1.2174 | 1.1740 |
| ph_clean | M03 | Western Arid & Semi-Arid | 175 | 0.3949 | 0.5047 | -0.2964 |
| ph_clean | M03 | Western Himalayas | 16 | 0.4301 | 0.5059 | -0.1701 |
| ph_clean | M03 | Western Plateau & Hills | 237 | 0.4861 | 0.6441 | -0.2079 |
| ph_clean | M04 | Central Plateau & Hills | 232 | 0.4307 | 0.5827 | 0.0359 |
| ph_clean | M04 | East Coast & Eastern Plateau | 13 | 0.7485 | 0.9778 | 0.5100 |
| ph_clean | M04 | East Coast & Southern Plains | 93 | 0.7706 | 0.9699 | 0.0094 |
| ph_clean | M04 | Eastern Himalayas | 40 | 0.4747 | 0.5737 | 0.0033 |
| ph_clean | M04 | Eastern Himalayas & Brahmaputra | 4 | 0.6800 | 0.9040 | 0.6800 |
| ph_clean | M04 | Eastern Plateau & Hills | 118 | 0.7136 | 0.8675 | -0.3530 |
| ph_clean | M04 | Gujarat Plains & Arid West | 41 | 0.3693 | 0.4942 | 0.0070 |
| ph_clean | M04 | Middle Gangetic Plains | 8 | 0.6683 | 0.7892 | -0.0284 |
| ph_clean | M04 | Southern & Western Plateau | 179 | 0.6470 | 0.8044 | -0.2357 |
| ph_clean | M04 | Southern Plateau & East Coast | 160 | 0.8430 | 1.0445 | -0.4446 |
| ph_clean | M04 | Trans-Gangetic Plains | 6 | 0.7549 | 0.8169 | -0.6893 |
| ph_clean | M04 | Trans-Himalayan Arid | 1 | 0.7578 | 0.7578 | -0.7578 |
| ph_clean | M04 | Upper & Middle Gangetic Plains | 171 | 0.3055 | 0.3789 | -0.1283 |
| ph_clean | M04 | West Coast Plains | 6 | 1.1497 | 1.2479 | 1.1497 |
| ph_clean | M04 | Western Arid & Semi-Arid | 175 | 0.4498 | 0.5762 | -0.3617 |
| ph_clean | M04 | Western Himalayas | 16 | 0.6012 | 0.6480 | -0.3697 |
| ph_clean | M04 | Western Plateau & Hills | 237 | 0.5790 | 0.7186 | -0.3883 |
| ph_clean | M05 | Central Plateau & Hills | 232 | 0.4616 | 0.6335 | 0.1969 |
| ph_clean | M05 | East Coast & Eastern Plateau | 13 | 0.8505 | 1.1066 | 0.3859 |
| ph_clean | M05 | East Coast & Southern Plains | 93 | 0.7459 | 0.9763 | 0.1453 |
| ph_clean | M05 | Eastern Himalayas | 40 | 0.4817 | 0.5476 | 0.0542 |
| ph_clean | M05 | Eastern Himalayas & Brahmaputra | 4 | 0.5725 | 0.6934 | 0.5725 |
| ph_clean | M05 | Eastern Plateau & Hills | 118 | 0.7308 | 0.9024 | -0.3351 |
| ph_clean | M05 | Gujarat Plains & Arid West | 41 | 0.4323 | 0.5371 | 0.1921 |
| ph_clean | M05 | Middle Gangetic Plains | 8 | 0.7202 | 0.9626 | -0.1767 |
| ph_clean | M05 | Southern & Western Plateau | 179 | 0.6250 | 0.7799 | -0.0892 |
| ph_clean | M05 | Southern Plateau & East Coast | 160 | 0.7951 | 0.9929 | -0.3079 |
| ph_clean | M05 | Trans-Gangetic Plains | 6 | 0.6490 | 0.7050 | -0.5765 |
| ph_clean | M05 | Trans-Himalayan Arid | 1 | 0.7518 | 0.7518 | -0.7518 |
| ph_clean | M05 | Upper & Middle Gangetic Plains | 171 | 0.3618 | 0.4237 | 0.0377 |
| ph_clean | M05 | West Coast Plains | 6 | 1.1695 | 1.2512 | 1.1695 |
| ph_clean | M05 | Western Arid & Semi-Arid | 175 | 0.3645 | 0.4751 | -0.1750 |
| ph_clean | M05 | Western Himalayas | 16 | 0.4771 | 0.5576 | -0.1831 |
| ph_clean | M05 | Western Plateau & Hills | 237 | 0.5030 | 0.6629 | -0.2030 |
| ph_clean | D05 | Central Plateau & Hills | 232 | 0.5090 | 0.6599 | 0.2808 |
| ph_clean | D05 | East Coast & Eastern Plateau | 13 | 1.1086 | 1.3456 | 1.0456 |
| ph_clean | D05 | East Coast & Southern Plains | 93 | 0.7923 | 1.0405 | 0.3081 |
| ph_clean | D05 | Eastern Himalayas | 40 | 0.4241 | 0.5136 | 0.0397 |
| ph_clean | D05 | Eastern Himalayas & Brahmaputra | 4 | 0.7250 | 1.1053 | 0.7250 |
| ph_clean | D05 | Eastern Plateau & Hills | 118 | 0.6328 | 0.8124 | -0.1384 |
| ph_clean | D05 | Gujarat Plains & Arid West | 41 | 0.5165 | 0.6676 | 0.3408 |
| ph_clean | D05 | Middle Gangetic Plains | 8 | 0.6627 | 0.7508 | 0.3212 |
| ph_clean | D05 | Southern & Western Plateau | 179 | 0.6746 | 0.8618 | -0.0178 |
| ph_clean | D05 | Southern Plateau & East Coast | 160 | 0.7347 | 0.8997 | -0.1184 |
| ph_clean | D05 | Trans-Gangetic Plains | 6 | 0.5557 | 0.5927 | -0.4484 |
| ph_clean | D05 | Trans-Himalayan Arid | 1 | 0.3112 | 0.3112 | -0.3112 |
| ph_clean | D05 | Upper & Middle Gangetic Plains | 171 | 0.3175 | 0.3770 | 0.0635 |
| ph_clean | D05 | West Coast Plains | 6 | 1.2891 | 1.3898 | 1.2891 |
| ph_clean | D05 | Western Arid & Semi-Arid | 175 | 0.3199 | 0.4228 | -0.1113 |
| ph_clean | D05 | Western Himalayas | 16 | 0.5080 | 0.5831 | -0.2275 |
| ph_clean | D05 | Western Plateau & Hills | 237 | 0.4898 | 0.6404 | -0.1424 |
| oc_pct_clean | M03 | Central Plateau & Hills | 232 | 0.2548 | 0.3499 | -0.1610 |
| oc_pct_clean | M03 | East Coast & Eastern Plateau | 13 | 0.2939 | 0.3603 | -0.0798 |
| oc_pct_clean | M03 | East Coast & Southern Plains | 93 | 0.1934 | 0.2309 | 0.1364 |
| oc_pct_clean | M03 | Eastern Himalayas | 40 | 0.4424 | 0.5649 | -0.0973 |
| oc_pct_clean | M03 | Eastern Himalayas & Brahmaputra | 4 | 0.2044 | 0.2462 | -0.1278 |
| oc_pct_clean | M03 | Eastern Plateau & Hills | 118 | 0.1668 | 0.2329 | 0.0401 |
| oc_pct_clean | M03 | Gujarat Plains & Arid West | 41 | 0.1990 | 0.2461 | -0.0448 |
| oc_pct_clean | M03 | Middle Gangetic Plains | 8 | 0.3133 | 0.3740 | -0.3133 |
| oc_pct_clean | M03 | Southern & Western Plateau | 179 | 0.3548 | 0.5260 | -0.1762 |
| oc_pct_clean | M03 | Southern Plateau & East Coast | 160 | 0.3216 | 0.4605 | -0.1295 |
| oc_pct_clean | M03 | Trans-Gangetic Plains | 6 | 0.1652 | 0.1951 | -0.0653 |
| oc_pct_clean | M03 | Trans-Himalayan Arid | 1 | 0.0003 | 0.0003 | 0.0003 |
| oc_pct_clean | M03 | Upper & Middle Gangetic Plains | 171 | 0.1009 | 0.1257 | 0.0585 |
| oc_pct_clean | M03 | West Coast Plains | 6 | 0.7365 | 0.8355 | 0.6037 |
| oc_pct_clean | M03 | Western Arid & Semi-Arid | 175 | 0.1499 | 0.1887 | 0.0461 |
| oc_pct_clean | M03 | Western Himalayas | 16 | 0.7277 | 0.9777 | -0.2888 |
| oc_pct_clean | M03 | Western Plateau & Hills | 237 | 0.2593 | 0.5055 | -0.0323 |
| oc_pct_clean | M04 | Central Plateau & Hills | 232 | 0.2443 | 0.3359 | -0.1185 |
| oc_pct_clean | M04 | East Coast & Eastern Plateau | 13 | 0.2777 | 0.3276 | -0.0234 |
| oc_pct_clean | M04 | East Coast & Southern Plains | 93 | 0.2177 | 0.2531 | 0.1766 |
| oc_pct_clean | M04 | Eastern Himalayas | 40 | 0.4288 | 0.5693 | -0.1189 |
| oc_pct_clean | M04 | Eastern Himalayas & Brahmaputra | 4 | 0.2436 | 0.2779 | -0.0807 |
| oc_pct_clean | M04 | Eastern Plateau & Hills | 118 | 0.1656 | 0.2262 | 0.0548 |
| oc_pct_clean | M04 | Gujarat Plains & Arid West | 41 | 0.1867 | 0.2309 | -0.0334 |
| oc_pct_clean | M04 | Middle Gangetic Plains | 8 | 0.2941 | 0.3719 | -0.2941 |
| oc_pct_clean | M04 | Southern & Western Plateau | 179 | 0.3489 | 0.5152 | -0.1764 |
| oc_pct_clean | M04 | Southern Plateau & East Coast | 160 | 0.3192 | 0.4469 | -0.0874 |
| oc_pct_clean | M04 | Trans-Gangetic Plains | 6 | 0.1692 | 0.2054 | -0.0890 |
| oc_pct_clean | M04 | Trans-Himalayan Arid | 1 | 0.2017 | 0.2017 | 0.2017 |
| oc_pct_clean | M04 | Upper & Middle Gangetic Plains | 171 | 0.1301 | 0.1576 | 0.1077 |
| oc_pct_clean | M04 | West Coast Plains | 6 | 0.6407 | 0.7455 | 0.4203 |
| oc_pct_clean | M04 | Western Arid & Semi-Arid | 175 | 0.1474 | 0.1898 | 0.0377 |
| oc_pct_clean | M04 | Western Himalayas | 16 | 0.7056 | 0.9632 | -0.2976 |
| oc_pct_clean | M04 | Western Plateau & Hills | 237 | 0.2817 | 0.5478 | -0.0201 |
| oc_pct_clean | M05 | Central Plateau & Hills | 232 | 0.2478 | 0.3405 | -0.1290 |
| oc_pct_clean | M05 | East Coast & Eastern Plateau | 13 | 0.2872 | 0.3400 | -0.0416 |
| oc_pct_clean | M05 | East Coast & Southern Plains | 93 | 0.2197 | 0.2523 | 0.1760 |
| oc_pct_clean | M05 | Eastern Himalayas | 40 | 0.4117 | 0.5448 | -0.0825 |
| oc_pct_clean | M05 | Eastern Himalayas & Brahmaputra | 4 | 0.1948 | 0.2375 | -0.1415 |
| oc_pct_clean | M05 | Eastern Plateau & Hills | 118 | 0.1714 | 0.2319 | 0.0579 |
| oc_pct_clean | M05 | Gujarat Plains & Arid West | 41 | 0.1928 | 0.2401 | -0.0472 |
| oc_pct_clean | M05 | Middle Gangetic Plains | 8 | 0.2544 | 0.3273 | -0.2532 |
| oc_pct_clean | M05 | Southern & Western Plateau | 179 | 0.3584 | 0.5246 | -0.1824 |
| oc_pct_clean | M05 | Southern Plateau & East Coast | 160 | 0.3200 | 0.4548 | -0.0987 |
| oc_pct_clean | M05 | Trans-Gangetic Plains | 6 | 0.1669 | 0.2019 | -0.0840 |
| oc_pct_clean | M05 | Trans-Himalayan Arid | 1 | 0.2504 | 0.2504 | 0.2504 |
| oc_pct_clean | M05 | Upper & Middle Gangetic Plains | 171 | 0.1325 | 0.1618 | 0.1102 |
| oc_pct_clean | M05 | West Coast Plains | 6 | 0.3948 | 0.4449 | 0.0554 |
| oc_pct_clean | M05 | Western Arid & Semi-Arid | 175 | 0.1399 | 0.1811 | 0.0314 |
| oc_pct_clean | M05 | Western Himalayas | 16 | 0.7190 | 0.9640 | -0.3772 |
| oc_pct_clean | M05 | Western Plateau & Hills | 237 | 0.2778 | 0.5434 | -0.0387 |
| oc_pct_clean | D05 | Central Plateau & Hills | 232 | 0.2642 | 0.3596 | -0.1575 |
| oc_pct_clean | D05 | East Coast & Eastern Plateau | 13 | 0.2738 | 0.3421 | -0.0637 |
| oc_pct_clean | D05 | East Coast & Southern Plains | 93 | 0.2034 | 0.2416 | 0.1513 |
| oc_pct_clean | D05 | Eastern Himalayas | 40 | 0.4213 | 0.5776 | -0.1588 |
| oc_pct_clean | D05 | Eastern Himalayas & Brahmaputra | 4 | 0.1957 | 0.2570 | -0.1957 |
| oc_pct_clean | D05 | Eastern Plateau & Hills | 118 | 0.1663 | 0.2243 | 0.0224 |
| oc_pct_clean | D05 | Gujarat Plains & Arid West | 41 | 0.1760 | 0.2200 | -0.0509 |
| oc_pct_clean | D05 | Middle Gangetic Plains | 8 | 0.2885 | 0.3651 | -0.2885 |
| oc_pct_clean | D05 | Southern & Western Plateau | 179 | 0.3414 | 0.5055 | -0.1776 |
| oc_pct_clean | D05 | Southern Plateau & East Coast | 160 | 0.3303 | 0.4639 | -0.0956 |
| oc_pct_clean | D05 | Trans-Gangetic Plains | 6 | 0.1639 | 0.1970 | -0.0768 |
| oc_pct_clean | D05 | Trans-Himalayan Arid | 1 | 0.1055 | 0.1055 | 0.1055 |
| oc_pct_clean | D05 | Upper & Middle Gangetic Plains | 171 | 0.1124 | 0.1383 | 0.0846 |
| oc_pct_clean | D05 | West Coast Plains | 6 | 0.3911 | 0.4736 | 0.1706 |
| oc_pct_clean | D05 | Western Arid & Semi-Arid | 175 | 0.1482 | 0.1883 | 0.0444 |
| oc_pct_clean | D05 | Western Himalayas | 16 | 0.6366 | 0.8994 | -0.4136 |
| oc_pct_clean | D05 | Western Plateau & Hills | 237 | 0.2689 | 0.5350 | -0.0617 |
