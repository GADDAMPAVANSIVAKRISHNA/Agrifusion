# AgriFusion Phase 6 Step 6 — Residual, Tail Bias, Spatial Autocorrelation & Sequence-Length Analysis

## 1. Target Tail Bias & Complete vs Partial Subgroups
| target | model_id | subgroup | n_samples | mae | rmse | mean_bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | D01 | Acidic (<6.0) | 149 | 0.98297 | 1.22473 | 0.90817 |
| ph_clean | D01 | Mild Acidic (6.0-6.5) | 103 | 0.63761 | 0.78434 | 0.49746 |
| ph_clean | D01 | Neutral (6.5-7.5) | 593 | 0.43706 | 0.54145 | 0.13235 |
| ph_clean | D01 | Alkaline (>7.5) | 655 | 0.52972 | 0.70162 | -0.48088 |
| ph_clean | D01 | Complete (All 3 Sat) | 1446 | 0.53795 | 0.71096 | -0.03833 |
| ph_clean | D01 | Partial (Missing >=1 Sat) | 54 | 0.74828 | 0.98374 | 0.10161 |
| ph_clean | D02 | Acidic (<6.0) | 149 | 0.91089 | 1.17402 | 0.72216 |
| ph_clean | D02 | Mild Acidic (6.0-6.5) | 103 | 0.65202 | 0.77660 | 0.37993 |
| ph_clean | D02 | Neutral (6.5-7.5) | 593 | 0.44571 | 0.55975 | 0.09359 |
| ph_clean | D02 | Alkaline (>7.5) | 655 | 0.56413 | 0.73447 | -0.51922 |
| ph_clean | D02 | Complete (All 3 Sat) | 1446 | 0.55331 | 0.72794 | -0.09642 |
| ph_clean | D02 | Partial (Missing >=1 Sat) | 54 | 0.67785 | 0.86487 | 0.02886 |
| ph_clean | D03 | Acidic (<6.0) | 149 | 0.98900 | 1.22293 | 0.94405 |
| ph_clean | D03 | Mild Acidic (6.0-6.5) | 103 | 0.55836 | 0.70010 | 0.40429 |
| ph_clean | D03 | Neutral (6.5-7.5) | 593 | 0.48150 | 0.59889 | -0.00783 |
| ph_clean | D03 | Alkaline (>7.5) | 655 | 0.68034 | 0.88081 | -0.64564 |
| ph_clean | D03 | Complete (All 3 Sat) | 1446 | 0.61079 | 0.79340 | -0.14918 |
| ph_clean | D03 | Partial (Missing >=1 Sat) | 54 | 0.97806 | 1.24677 | -0.54657 |
| ph_clean | D04 | Acidic (<6.0) | 149 | 1.11309 | 1.35050 | 1.04886 |
| ph_clean | D04 | Mild Acidic (6.0-6.5) | 103 | 0.65314 | 0.78502 | 0.51427 |
| ph_clean | D04 | Neutral (6.5-7.5) | 593 | 0.45874 | 0.58160 | 0.08321 |
| ph_clean | D04 | Alkaline (>7.5) | 655 | 0.61495 | 0.80250 | -0.58059 |
| ph_clean | D04 | Complete (All 3 Sat) | 1446 | 0.59707 | 0.78531 | -0.07500 |
| ph_clean | D04 | Partial (Missing >=1 Sat) | 54 | 0.82570 | 1.10440 | -0.24516 |
| ph_clean | D05 | Acidic (<6.0) | 149 | 0.98556 | 1.27231 | 0.86884 |
| ph_clean | D05 | Mild Acidic (6.0-6.5) | 103 | 0.69274 | 0.83199 | 0.50205 |
| ph_clean | D05 | Neutral (6.5-7.5) | 593 | 0.48136 | 0.58962 | 0.21338 |
| ph_clean | D05 | Alkaline (>7.5) | 655 | 0.46980 | 0.62665 | -0.39545 |
| ph_clean | D05 | Complete (All 3 Sat) | 1446 | 0.53432 | 0.70899 | 0.03014 |
| ph_clean | D05 | Partial (Missing >=1 Sat) | 54 | 0.71747 | 0.95263 | 0.09452 |
| ph_clean | D06 | Acidic (<6.0) | 149 | 0.95276 | 1.20887 | 0.81200 |
| ph_clean | D06 | Mild Acidic (6.0-6.5) | 103 | 0.64419 | 0.76871 | 0.43275 |
| ph_clean | D06 | Neutral (6.5-7.5) | 593 | 0.42597 | 0.53211 | 0.12661 |
| ph_clean | D06 | Alkaline (>7.5) | 655 | 0.55948 | 0.72735 | -0.53377 |
| ph_clean | D06 | Complete (All 3 Sat) | 1446 | 0.54587 | 0.71926 | -0.07680 |
| ph_clean | D06 | Partial (Missing >=1 Sat) | 54 | 0.70447 | 0.91253 | 0.03839 |
| ph_clean | D07 | Acidic (<6.0) | 149 | 0.87048 | 1.11725 | 0.74698 |
| ph_clean | D07 | Mild Acidic (6.0-6.5) | 103 | 0.61108 | 0.72680 | 0.35826 |
| ph_clean | D07 | Neutral (6.5-7.5) | 593 | 0.41547 | 0.54105 | 0.05523 |
| ph_clean | D07 | Alkaline (>7.5) | 655 | 0.60842 | 0.78182 | -0.57205 |
| ph_clean | D07 | Complete (All 3 Sat) | 1446 | 0.55195 | 0.72894 | -0.13139 |
| ph_clean | D07 | Partial (Missing >=1 Sat) | 54 | 0.72984 | 0.92302 | -0.06935 |
| ph_clean | D08 | Acidic (<6.0) | 149 | 1.02563 | 1.29275 | 0.88965 |
| ph_clean | D08 | Mild Acidic (6.0-6.5) | 103 | 0.70177 | 0.84486 | 0.47821 |
| ph_clean | D08 | Neutral (6.5-7.5) | 593 | 0.46212 | 0.57522 | 0.16452 |
| ph_clean | D08 | Alkaline (>7.5) | 655 | 0.51834 | 0.69057 | -0.47987 |
| ph_clean | D08 | Complete (All 3 Sat) | 1446 | 0.55433 | 0.73572 | -0.03426 |
| ph_clean | D08 | Partial (Missing >=1 Sat) | 54 | 0.68677 | 0.94679 | 0.27037 |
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
| oc_pct_clean | D01 | Low (<0.40%) | 585 | 0.20015 | 0.23826 | 0.19770 |
| oc_pct_clean | D01 | Medium (0.40-0.75%) | 623 | 0.11202 | 0.15944 | -0.00625 |
| oc_pct_clean | D01 | High (>0.75%) | 292 | 0.61112 | 0.78668 | -0.59566 |
| oc_pct_clean | D01 | Complete (All 3 Sat) | 1446 | 0.24497 | 0.39380 | -0.04003 |
| oc_pct_clean | D01 | Partial (Missing >=1 Sat) | 54 | 0.20560 | 0.31931 | -0.07935 |
| oc_pct_clean | D02 | Low (<0.40%) | 585 | 0.22658 | 0.26395 | 0.22427 |
| oc_pct_clean | D02 | Medium (0.40-0.75%) | 623 | 0.12476 | 0.17000 | 0.01535 |
| oc_pct_clean | D02 | High (>0.75%) | 292 | 0.60107 | 0.78116 | -0.58439 |
| oc_pct_clean | D02 | Complete (All 3 Sat) | 1446 | 0.25796 | 0.39979 | -0.02246 |
| oc_pct_clean | D02 | Partial (Missing >=1 Sat) | 54 | 0.23649 | 0.32862 | 0.04796 |
| oc_pct_clean | D03 | Low (<0.40%) | 585 | 0.25348 | 0.28356 | 0.25331 |
| oc_pct_clean | D03 | Medium (0.40-0.75%) | 623 | 0.10605 | 0.14408 | 0.01047 |
| oc_pct_clean | D03 | High (>0.75%) | 292 | 0.64271 | 0.83512 | -0.63435 |
| oc_pct_clean | D03 | Complete (All 3 Sat) | 1446 | 0.26859 | 0.42153 | -0.02238 |
| oc_pct_clean | D03 | Partial (Missing >=1 Sat) | 54 | 0.25268 | 0.35160 | 0.03414 |
| oc_pct_clean | D04 | Low (<0.40%) | 585 | 0.25572 | 0.29077 | 0.25572 |
| oc_pct_clean | D04 | Medium (0.40-0.75%) | 623 | 0.11078 | 0.15355 | 0.01322 |
| oc_pct_clean | D04 | High (>0.75%) | 292 | 0.64689 | 0.84771 | -0.63589 |
| oc_pct_clean | D04 | Complete (All 3 Sat) | 1446 | 0.27313 | 0.43102 | -0.02066 |
| oc_pct_clean | D04 | Partial (Missing >=1 Sat) | 54 | 0.23253 | 0.31479 | 0.03749 |
| oc_pct_clean | D05 | Low (<0.40%) | 585 | 0.19731 | 0.24090 | 0.19568 |
| oc_pct_clean | D05 | Medium (0.40-0.75%) | 623 | 0.11411 | 0.15624 | -0.02311 |
| oc_pct_clean | D05 | High (>0.75%) | 292 | 0.61818 | 0.79033 | -0.60857 |
| oc_pct_clean | D05 | Complete (All 3 Sat) | 1446 | 0.24595 | 0.39532 | -0.04874 |
| oc_pct_clean | D05 | Partial (Missing >=1 Sat) | 54 | 0.21082 | 0.32123 | -0.13242 |
| oc_pct_clean | D06 | Low (<0.40%) | 585 | 0.21980 | 0.25966 | 0.21885 |
| oc_pct_clean | D06 | Medium (0.40-0.75%) | 623 | 0.11287 | 0.16296 | 0.00682 |
| oc_pct_clean | D06 | High (>0.75%) | 292 | 0.58769 | 0.76986 | -0.56541 |
| oc_pct_clean | D06 | Complete (All 3 Sat) | 1446 | 0.24877 | 0.39380 | -0.02223 |
| oc_pct_clean | D06 | Partial (Missing >=1 Sat) | 54 | 0.19976 | 0.29843 | -0.01261 |
| oc_pct_clean | D07 | Low (<0.40%) | 585 | 0.25084 | 0.27562 | 0.25080 |
| oc_pct_clean | D07 | Medium (0.40-0.75%) | 623 | 0.10114 | 0.13942 | 0.02039 |
| oc_pct_clean | D07 | High (>0.75%) | 292 | 0.59987 | 0.78831 | -0.59199 |
| oc_pct_clean | D07 | Complete (All 3 Sat) | 1446 | 0.25915 | 0.40212 | -0.00704 |
| oc_pct_clean | D07 | Partial (Missing >=1 Sat) | 54 | 0.18844 | 0.27872 | -0.06029 |
| oc_pct_clean | D08 | Low (<0.40%) | 585 | 0.19126 | 0.22552 | 0.18902 |
| oc_pct_clean | D08 | Medium (0.40-0.75%) | 623 | 0.10720 | 0.14162 | -0.02916 |
| oc_pct_clean | D08 | High (>0.75%) | 292 | 0.65003 | 0.83052 | -0.64454 |
| oc_pct_clean | D08 | Complete (All 3 Sat) | 1446 | 0.24711 | 0.40646 | -0.06570 |
| oc_pct_clean | D08 | Partial (Missing >=1 Sat) | 54 | 0.20668 | 0.29710 | -0.01458 |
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

## 2. Error Stratification by Sentinel-2 Observation Sequence Length
| target | model_id | s2_length_bin | n_samples | mae | rmse | mean_bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | D01 | S2 Missing (0) | 23 | 0.89119 | 1.12653 | 0.27382 |
| ph_clean | D01 | S2 Short (1-5) | 487 | 0.53334 | 0.69814 | 0.02845 |
| ph_clean | D01 | S2 Medium (6-10) | 700 | 0.56033 | 0.74169 | -0.03595 |
| ph_clean | D01 | S2 Dense (11+) | 290 | 0.50282 | 0.67344 | -0.15493 |
| ph_clean | D02 | S2 Missing (0) | 23 | 0.77944 | 0.97384 | 0.19083 |
| ph_clean | D02 | S2 Short (1-5) | 487 | 0.56034 | 0.72727 | -0.09925 |
| ph_clean | D02 | S2 Medium (6-10) | 700 | 0.56935 | 0.74887 | -0.05557 |
| ph_clean | D02 | S2 Dense (11+) | 290 | 0.50804 | 0.68143 | -0.18970 |
| ph_clean | D03 | S2 Missing (0) | 23 | 1.01211 | 1.35905 | -0.23552 |
| ph_clean | D03 | S2 Short (1-5) | 487 | 0.65656 | 0.83930 | -0.21308 |
| ph_clean | D03 | S2 Medium (6-10) | 700 | 0.61038 | 0.79994 | -0.10542 |
| ph_clean | D03 | S2 Dense (11+) | 290 | 0.57149 | 0.74444 | -0.21465 |
| ph_clean | D04 | S2 Missing (0) | 23 | 0.99017 | 1.37289 | -0.03976 |
| ph_clean | D04 | S2 Short (1-5) | 487 | 0.61668 | 0.80049 | -0.10255 |
| ph_clean | D04 | S2 Medium (6-10) | 700 | 0.61311 | 0.80498 | -0.04085 |
| ph_clean | D04 | S2 Dense (11+) | 290 | 0.53683 | 0.71590 | -0.14565 |
| ph_clean | D05 | S2 Missing (0) | 23 | 0.88984 | 1.11267 | 0.23845 |
| ph_clean | D05 | S2 Short (1-5) | 487 | 0.55714 | 0.73355 | 0.03862 |
| ph_clean | D05 | S2 Medium (6-10) | 700 | 0.55071 | 0.73030 | 0.05854 |
| ph_clean | D05 | S2 Dense (11+) | 290 | 0.46235 | 0.62147 | -0.05720 |
| ph_clean | D06 | S2 Missing (0) | 23 | 0.82215 | 1.04898 | 0.29256 |
| ph_clean | D06 | S2 Short (1-5) | 487 | 0.52968 | 0.68712 | -0.01701 |
| ph_clean | D06 | S2 Medium (6-10) | 700 | 0.57056 | 0.75828 | -0.07082 |
| ph_clean | D06 | S2 Dense (11+) | 290 | 0.52108 | 0.68303 | -0.19948 |
| ph_clean | D07 | S2 Missing (0) | 23 | 0.87990 | 1.08890 | 0.05830 |
| ph_clean | D07 | S2 Short (1-5) | 487 | 0.57194 | 0.74566 | -0.11373 |
| ph_clean | D07 | S2 Medium (6-10) | 700 | 0.55788 | 0.74027 | -0.10530 |
| ph_clean | D07 | S2 Dense (11+) | 290 | 0.51118 | 0.67647 | -0.22752 |
| ph_clean | D08 | S2 Missing (0) | 23 | 0.91215 | 1.18444 | 0.51838 |
| ph_clean | D08 | S2 Short (1-5) | 487 | 0.55511 | 0.72606 | 0.02585 |
| ph_clean | D08 | S2 Medium (6-10) | 700 | 0.58016 | 0.76852 | -0.01797 |
| ph_clean | D08 | S2 Dense (11+) | 290 | 0.48697 | 0.66611 | -0.16164 |
| ph_clean | XGB_A11 | S2 Missing (0) | 23 | 0.91598 | 1.10434 | 0.17270 |
| ph_clean | XGB_A11 | S2 Short (1-5) | 487 | 0.51180 | 0.66402 | -0.08235 |
| ph_clean | XGB_A11 | S2 Medium (6-10) | 700 | 0.51941 | 0.68033 | -0.07264 |
| ph_clean | XGB_A11 | S2 Dense (11+) | 290 | 0.49680 | 0.65277 | -0.20681 |
| ph_clean | RF_A10 | S2 Missing (0) | 23 | 0.90044 | 1.06217 | 0.08076 |
| ph_clean | RF_A10 | S2 Short (1-5) | 487 | 0.52761 | 0.67194 | -0.10776 |
| ph_clean | RF_A10 | S2 Medium (6-10) | 700 | 0.51757 | 0.68748 | -0.09290 |
| ph_clean | RF_A10 | S2 Dense (11+) | 290 | 0.48460 | 0.64382 | -0.20990 |
| oc_pct_clean | D01 | S2 Missing (0) | 23 | 0.20758 | 0.33440 | -0.04316 |
| oc_pct_clean | D01 | S2 Short (1-5) | 487 | 0.27119 | 0.40010 | -0.06931 |
| oc_pct_clean | D01 | S2 Medium (6-10) | 700 | 0.22488 | 0.39315 | -0.02729 |
| oc_pct_clean | D01 | S2 Dense (11+) | 290 | 0.24504 | 0.37612 | -0.02869 |
| oc_pct_clean | D02 | S2 Missing (0) | 23 | 0.29083 | 0.39263 | 0.14729 |
| oc_pct_clean | D02 | S2 Short (1-5) | 487 | 0.27966 | 0.40901 | -0.07678 |
| oc_pct_clean | D02 | S2 Medium (6-10) | 700 | 0.23550 | 0.39535 | -0.00611 |
| oc_pct_clean | D02 | S2 Dense (11+) | 290 | 0.26916 | 0.38292 | 0.02898 |
| oc_pct_clean | D03 | S2 Missing (0) | 23 | 0.24752 | 0.36540 | 0.05794 |
| oc_pct_clean | D03 | S2 Short (1-5) | 487 | 0.29985 | 0.43977 | -0.05148 |
| oc_pct_clean | D03 | S2 Medium (6-10) | 700 | 0.24417 | 0.41025 | -0.00730 |
| oc_pct_clean | D03 | S2 Dense (11+) | 290 | 0.27375 | 0.40914 | -0.00577 |
| oc_pct_clean | D04 | S2 Missing (0) | 23 | 0.27068 | 0.38837 | 0.08484 |
| oc_pct_clean | D04 | S2 Short (1-5) | 487 | 0.30672 | 0.44713 | -0.04704 |
| oc_pct_clean | D04 | S2 Medium (6-10) | 700 | 0.24392 | 0.41912 | -0.00891 |
| oc_pct_clean | D04 | S2 Dense (11+) | 290 | 0.27986 | 0.41601 | -0.00225 |
| oc_pct_clean | D05 | S2 Missing (0) | 23 | 0.22223 | 0.34044 | -0.10266 |
| oc_pct_clean | D05 | S2 Short (1-5) | 487 | 0.26956 | 0.40219 | -0.09477 |
| oc_pct_clean | D05 | S2 Medium (6-10) | 700 | 0.22464 | 0.39417 | -0.03179 |
| oc_pct_clean | D05 | S2 Dense (11+) | 290 | 0.25307 | 0.37757 | -0.02366 |
| oc_pct_clean | D06 | S2 Missing (0) | 23 | 0.22999 | 0.35070 | 0.03380 |
| oc_pct_clean | D06 | S2 Short (1-5) | 487 | 0.27771 | 0.39622 | -0.03978 |
| oc_pct_clean | D06 | S2 Medium (6-10) | 700 | 0.22406 | 0.39429 | -0.01620 |
| oc_pct_clean | D06 | S2 Dense (11+) | 290 | 0.25216 | 0.37573 | -0.00997 |
| oc_pct_clean | D07 | S2 Missing (0) | 23 | 0.20177 | 0.28941 | -0.02928 |
| oc_pct_clean | D07 | S2 Short (1-5) | 487 | 0.28367 | 0.40809 | -0.04093 |
| oc_pct_clean | D07 | S2 Medium (6-10) | 700 | 0.23369 | 0.39739 | 0.00582 |
| oc_pct_clean | D07 | S2 Dense (11+) | 290 | 0.27084 | 0.39145 | 0.01067 |
| oc_pct_clean | D08 | S2 Missing (0) | 23 | 0.21779 | 0.32875 | -0.01184 |
| oc_pct_clean | D08 | S2 Short (1-5) | 487 | 0.27935 | 0.42521 | -0.10475 |
| oc_pct_clean | D08 | S2 Medium (6-10) | 700 | 0.22112 | 0.39720 | -0.04959 |
| oc_pct_clean | D08 | S2 Dense (11+) | 290 | 0.25050 | 0.38364 | -0.03378 |
| oc_pct_clean | XGB_A11 | S2 Missing (0) | 23 | 0.25011 | 0.35531 | 0.08083 |
| oc_pct_clean | XGB_A11 | S2 Short (1-5) | 487 | 0.28045 | 0.40233 | -0.03753 |
| oc_pct_clean | XGB_A11 | S2 Medium (6-10) | 700 | 0.23755 | 0.40116 | 0.00945 |
| oc_pct_clean | XGB_A11 | S2 Dense (11+) | 290 | 0.26839 | 0.39082 | 0.01848 |
| oc_pct_clean | RF_A10 | S2 Missing (0) | 23 | 0.22742 | 0.36461 | -0.00628 |
| oc_pct_clean | RF_A10 | S2 Short (1-5) | 487 | 0.28220 | 0.40020 | -0.02668 |
| oc_pct_clean | RF_A10 | S2 Medium (6-10) | 700 | 0.23488 | 0.39731 | 0.01901 |
| oc_pct_clean | RF_A10 | S2 Dense (11+) | 290 | 0.26556 | 0.38479 | 0.01498 |

## 3. Spatial Block Residual Autocorrelation (Moran's I, 50 km Block Centroids, k=6 Neighbors)
| target | model_id | n_blocks | moran_i | z_score |
| :--- | :--- | :--- | :--- | :--- |
| ph_clean | D01 | 233 | 0.2523 | 7.1447 |
| ph_clean | D02 | 233 | 0.2052 | 5.8343 |
| ph_clean | D03 | 233 | 0.2997 | 8.4662 |
| ph_clean | D04 | 233 | 0.3119 | 8.8051 |
| ph_clean | D05 | 233 | 0.2141 | 6.0831 |
| ph_clean | D06 | 233 | 0.2543 | 7.2001 |
| ph_clean | D07 | 233 | 0.2420 | 6.8598 |
| ph_clean | D08 | 233 | 0.2406 | 6.8193 |
| ph_clean | XGB_A11 | 233 | 0.1833 | 5.2253 |
| ph_clean | RF_A10 | 233 | 0.2259 | 6.4106 |
| oc_pct_clean | D01 | 233 | 0.0834 | 2.4431 |
| oc_pct_clean | D02 | 233 | 0.1130 | 3.2671 |
| oc_pct_clean | D03 | 233 | 0.1960 | 5.5786 |
| oc_pct_clean | D04 | 233 | 0.2225 | 6.3149 |
| oc_pct_clean | D05 | 233 | 0.1046 | 3.0327 |
| oc_pct_clean | D06 | 233 | 0.1336 | 3.8401 |
| oc_pct_clean | D07 | 233 | 0.1574 | 4.5039 |
| oc_pct_clean | D08 | 233 | 0.1366 | 3.9241 |
| oc_pct_clean | XGB_A11 | 233 | 0.0897 | 2.6183 |
| oc_pct_clean | RF_A10 | 233 | 0.1041 | 3.0195 |

## 4. Agroclimatic Regional Residual Breakdown
| target | model_id | agroclimatic_region | n_samples | mae | rmse | mean_bias |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ph_clean | D01 | Central Plateau & Hills | 232 | 0.4468 | 0.6294 | 0.1183 |
| ph_clean | D01 | East Coast & Eastern Plateau | 13 | 0.8516 | 1.0895 | 0.6123 |
| ph_clean | D01 | East Coast & Southern Plains | 93 | 0.8157 | 1.0389 | 0.3531 |
| ph_clean | D01 | Eastern Himalayas | 40 | 0.4804 | 0.5634 | 0.1985 |
| ph_clean | D01 | Eastern Himalayas & Brahmaputra | 4 | 1.2307 | 1.2720 | 1.2307 |
| ph_clean | D01 | Eastern Plateau & Hills | 118 | 0.6612 | 0.8265 | -0.1906 |
| ph_clean | D01 | Gujarat Plains & Arid West | 41 | 0.4688 | 0.6047 | 0.2501 |
| ph_clean | D01 | Middle Gangetic Plains | 8 | 0.7120 | 0.8135 | 0.0769 |
| ph_clean | D01 | Southern & Western Plateau | 179 | 0.6152 | 0.7761 | 0.0347 |
| ph_clean | D01 | Southern Plateau & East Coast | 160 | 0.8020 | 1.0067 | -0.2407 |
| ph_clean | D01 | Trans-Gangetic Plains | 6 | 0.5184 | 0.5866 | -0.4981 |
| ph_clean | D01 | Trans-Himalayan Arid | 1 | 0.7888 | 0.7888 | -0.7888 |
| ph_clean | D01 | Upper & Middle Gangetic Plains | 171 | 0.3410 | 0.4036 | 0.0883 |
| ph_clean | D01 | West Coast Plains | 6 | 1.0397 | 1.1102 | 1.0397 |
| ph_clean | D01 | Western Arid & Semi-Arid | 175 | 0.3637 | 0.4684 | -0.2073 |
| ph_clean | D01 | Western Himalayas | 16 | 0.4648 | 0.5724 | -0.1010 |
| ph_clean | D01 | Western Plateau & Hills | 237 | 0.5175 | 0.6619 | -0.2818 |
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
| ph_clean | D07 | Central Plateau & Hills | 232 | 0.4282 | 0.5788 | 0.0982 |
| ph_clean | D07 | East Coast & Eastern Plateau | 13 | 0.7504 | 0.8915 | 0.5997 |
| ph_clean | D07 | East Coast & Southern Plains | 93 | 0.7883 | 0.9971 | 0.1886 |
| ph_clean | D07 | Eastern Himalayas | 40 | 0.5030 | 0.5807 | 0.1356 |
| ph_clean | D07 | Eastern Himalayas & Brahmaputra | 4 | 0.8526 | 1.2131 | 0.8526 |
| ph_clean | D07 | Eastern Plateau & Hills | 118 | 0.6480 | 0.8355 | -0.3083 |
| ph_clean | D07 | Gujarat Plains & Arid West | 41 | 0.4433 | 0.5784 | 0.1906 |
| ph_clean | D07 | Middle Gangetic Plains | 8 | 0.7209 | 0.9424 | -0.2096 |
| ph_clean | D07 | Southern & Western Plateau | 179 | 0.6740 | 0.8159 | -0.1895 |
| ph_clean | D07 | Southern Plateau & East Coast | 160 | 0.8254 | 1.0505 | -0.3860 |
| ph_clean | D07 | Trans-Gangetic Plains | 6 | 0.6596 | 0.7015 | -0.5477 |
| ph_clean | D07 | Trans-Himalayan Arid | 1 | 0.3673 | 0.3673 | -0.3673 |
| ph_clean | D07 | Upper & Middle Gangetic Plains | 171 | 0.3643 | 0.4520 | -0.0407 |
| ph_clean | D07 | West Coast Plains | 6 | 1.3222 | 1.3813 | 1.3222 |
| ph_clean | D07 | Western Arid & Semi-Arid | 175 | 0.3929 | 0.5164 | -0.2606 |
| ph_clean | D07 | Western Himalayas | 16 | 0.4043 | 0.5062 | -0.0949 |
| ph_clean | D07 | Western Plateau & Hills | 237 | 0.5430 | 0.6975 | -0.3164 |
| ph_clean | D08 | Central Plateau & Hills | 232 | 0.4759 | 0.6165 | 0.2305 |
| ph_clean | D08 | East Coast & Eastern Plateau | 13 | 1.0507 | 1.2435 | 0.9362 |
| ph_clean | D08 | East Coast & Southern Plains | 93 | 0.7863 | 1.0284 | 0.2135 |
| ph_clean | D08 | Eastern Himalayas | 40 | 0.5378 | 0.6913 | 0.1095 |
| ph_clean | D08 | Eastern Himalayas & Brahmaputra | 4 | 1.1005 | 1.3868 | 1.1005 |
| ph_clean | D08 | Eastern Plateau & Hills | 118 | 0.7180 | 0.9484 | -0.2497 |
| ph_clean | D08 | Gujarat Plains & Arid West | 41 | 0.4520 | 0.6105 | 0.1972 |
| ph_clean | D08 | Middle Gangetic Plains | 8 | 0.5356 | 0.6220 | 0.0147 |
| ph_clean | D08 | Southern & Western Plateau | 179 | 0.7092 | 0.8665 | -0.0586 |
| ph_clean | D08 | Southern Plateau & East Coast | 160 | 0.7986 | 0.9878 | -0.2399 |
| ph_clean | D08 | Trans-Gangetic Plains | 6 | 0.6860 | 0.7065 | -0.5172 |
| ph_clean | D08 | Trans-Himalayan Arid | 1 | 0.2878 | 0.2878 | -0.2878 |
| ph_clean | D08 | Upper & Middle Gangetic Plains | 171 | 0.3262 | 0.3881 | 0.0826 |
| ph_clean | D08 | West Coast Plains | 6 | 1.3351 | 1.3659 | 1.3351 |
| ph_clean | D08 | Western Arid & Semi-Arid | 175 | 0.3390 | 0.4466 | -0.2106 |
| ph_clean | D08 | Western Himalayas | 16 | 0.4359 | 0.5547 | -0.0097 |
| ph_clean | D08 | Western Plateau & Hills | 237 | 0.5012 | 0.6585 | -0.1723 |
| ph_clean | XGB_A11 | Central Plateau & Hills | 232 | 0.4441 | 0.5970 | 0.1021 |
| ph_clean | XGB_A11 | East Coast & Eastern Plateau | 13 | 0.6952 | 0.8581 | 0.5437 |
| ph_clean | XGB_A11 | East Coast & Southern Plains | 93 | 0.7773 | 0.9631 | -0.0422 |
| ph_clean | XGB_A11 | Eastern Himalayas | 40 | 0.3766 | 0.4482 | 0.0143 |
| ph_clean | XGB_A11 | Eastern Himalayas & Brahmaputra | 4 | 0.5204 | 0.5882 | 0.5204 |
| ph_clean | XGB_A11 | Eastern Plateau & Hills | 118 | 0.5634 | 0.7272 | -0.0733 |
| ph_clean | XGB_A11 | Gujarat Plains & Arid West | 41 | 0.4417 | 0.5767 | 0.1099 |
| ph_clean | XGB_A11 | Middle Gangetic Plains | 8 | 0.7461 | 0.8946 | -0.1214 |
| ph_clean | XGB_A11 | Southern & Western Plateau | 179 | 0.6202 | 0.7640 | -0.0346 |
| ph_clean | XGB_A11 | Southern Plateau & East Coast | 160 | 0.7226 | 0.8647 | -0.2787 |
| ph_clean | XGB_A11 | Trans-Gangetic Plains | 6 | 0.5823 | 0.6406 | -0.5823 |
| ph_clean | XGB_A11 | Trans-Himalayan Arid | 1 | 1.1873 | 1.1873 | -1.1873 |
| ph_clean | XGB_A11 | Upper & Middle Gangetic Plains | 171 | 0.3201 | 0.4095 | -0.1372 |
| ph_clean | XGB_A11 | West Coast Plains | 6 | 1.5460 | 1.6169 | 1.5460 |
| ph_clean | XGB_A11 | Western Arid & Semi-Arid | 175 | 0.3573 | 0.4771 | -0.2151 |
| ph_clean | XGB_A11 | Western Himalayas | 16 | 0.5526 | 0.6640 | -0.4099 |
| ph_clean | XGB_A11 | Western Plateau & Hills | 237 | 0.5029 | 0.6520 | -0.2424 |
| ph_clean | RF_A10 | Central Plateau & Hills | 232 | 0.4267 | 0.5893 | 0.0117 |
| ph_clean | RF_A10 | East Coast & Eastern Plateau | 13 | 0.7331 | 0.9166 | 0.6375 |
| ph_clean | RF_A10 | East Coast & Southern Plains | 93 | 0.7868 | 0.9996 | -0.0478 |
| ph_clean | RF_A10 | Eastern Himalayas | 40 | 0.3796 | 0.4600 | 0.1311 |
| ph_clean | RF_A10 | Eastern Himalayas & Brahmaputra | 4 | 0.7906 | 0.8679 | 0.7906 |
| ph_clean | RF_A10 | Eastern Plateau & Hills | 118 | 0.5764 | 0.7306 | 0.0014 |
| ph_clean | RF_A10 | Gujarat Plains & Arid West | 41 | 0.4202 | 0.5420 | 0.0459 |
| ph_clean | RF_A10 | Middle Gangetic Plains | 8 | 0.7303 | 0.8672 | -0.2054 |
| ph_clean | RF_A10 | Southern & Western Plateau | 179 | 0.6192 | 0.7449 | -0.0174 |
| ph_clean | RF_A10 | Southern Plateau & East Coast | 160 | 0.7165 | 0.8547 | -0.3186 |
| ph_clean | RF_A10 | Trans-Gangetic Plains | 6 | 0.6307 | 0.7121 | -0.6307 |
| ph_clean | RF_A10 | Trans-Himalayan Arid | 1 | 1.3485 | 1.3485 | -1.3485 |
| ph_clean | RF_A10 | Upper & Middle Gangetic Plains | 171 | 0.3056 | 0.3917 | -0.1403 |
| ph_clean | RF_A10 | West Coast Plains | 6 | 1.5669 | 1.6129 | 1.5669 |
| ph_clean | RF_A10 | Western Arid & Semi-Arid | 175 | 0.3575 | 0.4898 | -0.2433 |
| ph_clean | RF_A10 | Western Himalayas | 16 | 0.5947 | 0.7443 | -0.4455 |
| ph_clean | RF_A10 | Western Plateau & Hills | 237 | 0.5275 | 0.6694 | -0.2885 |
| oc_pct_clean | D01 | Central Plateau & Hills | 232 | 0.2475 | 0.3405 | -0.1424 |
| oc_pct_clean | D01 | East Coast & Eastern Plateau | 13 | 0.2743 | 0.3268 | -0.0083 |
| oc_pct_clean | D01 | East Coast & Southern Plains | 93 | 0.1929 | 0.2274 | 0.1324 |
| oc_pct_clean | D01 | Eastern Himalayas | 40 | 0.4337 | 0.5577 | -0.0733 |
| oc_pct_clean | D01 | Eastern Himalayas & Brahmaputra | 4 | 0.1794 | 0.1942 | -0.0690 |
| oc_pct_clean | D01 | Eastern Plateau & Hills | 118 | 0.1722 | 0.2301 | 0.0419 |
| oc_pct_clean | D01 | Gujarat Plains & Arid West | 41 | 0.1791 | 0.2293 | -0.0457 |
| oc_pct_clean | D01 | Middle Gangetic Plains | 8 | 0.2810 | 0.3477 | -0.2810 |
| oc_pct_clean | D01 | Southern & Western Plateau | 179 | 0.3518 | 0.5230 | -0.1844 |
| oc_pct_clean | D01 | Southern Plateau & East Coast | 160 | 0.3184 | 0.4549 | -0.0991 |
| oc_pct_clean | D01 | Trans-Gangetic Plains | 6 | 0.1644 | 0.1939 | -0.0602 |
| oc_pct_clean | D01 | Trans-Himalayan Arid | 1 | 0.2944 | 0.2944 | 0.2944 |
| oc_pct_clean | D01 | Upper & Middle Gangetic Plains | 171 | 0.1212 | 0.1509 | 0.1052 |
| oc_pct_clean | D01 | West Coast Plains | 6 | 0.3752 | 0.4223 | 0.0566 |
| oc_pct_clean | D01 | Western Arid & Semi-Arid | 175 | 0.1434 | 0.1832 | 0.0462 |
| oc_pct_clean | D01 | Western Himalayas | 16 | 0.6785 | 0.9299 | -0.3300 |
| oc_pct_clean | D01 | Western Plateau & Hills | 237 | 0.2713 | 0.5342 | -0.0470 |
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
| oc_pct_clean | D07 | Central Plateau & Hills | 232 | 0.2422 | 0.3341 | -0.1069 |
| oc_pct_clean | D07 | East Coast & Eastern Plateau | 13 | 0.2604 | 0.3007 | -0.0261 |
| oc_pct_clean | D07 | East Coast & Southern Plains | 93 | 0.2553 | 0.2871 | 0.2267 |
| oc_pct_clean | D07 | Eastern Himalayas | 40 | 0.4178 | 0.5480 | -0.1140 |
| oc_pct_clean | D07 | Eastern Himalayas & Brahmaputra | 4 | 0.2275 | 0.2756 | -0.1852 |
| oc_pct_clean | D07 | Eastern Plateau & Hills | 118 | 0.1647 | 0.2252 | 0.0594 |
| oc_pct_clean | D07 | Gujarat Plains & Arid West | 41 | 0.1861 | 0.2292 | -0.0102 |
| oc_pct_clean | D07 | Middle Gangetic Plains | 8 | 0.2096 | 0.2791 | -0.2057 |
| oc_pct_clean | D07 | Southern & Western Plateau | 179 | 0.3524 | 0.5180 | -0.1567 |
| oc_pct_clean | D07 | Southern Plateau & East Coast | 160 | 0.3242 | 0.4552 | -0.0762 |
| oc_pct_clean | D07 | Trans-Gangetic Plains | 6 | 0.1506 | 0.1737 | -0.0062 |
| oc_pct_clean | D07 | Trans-Himalayan Arid | 1 | 0.0399 | 0.0399 | -0.0399 |
| oc_pct_clean | D07 | Upper & Middle Gangetic Plains | 171 | 0.1574 | 0.1840 | 0.1480 |
| oc_pct_clean | D07 | West Coast Plains | 6 | 0.3456 | 0.4277 | -0.1455 |
| oc_pct_clean | D07 | Western Arid & Semi-Arid | 175 | 0.1880 | 0.2194 | 0.1257 |
| oc_pct_clean | D07 | Western Himalayas | 16 | 0.7166 | 0.9674 | -0.4688 |
| oc_pct_clean | D07 | Western Plateau & Hills | 237 | 0.2784 | 0.5456 | -0.0323 |
| oc_pct_clean | D08 | Central Plateau & Hills | 232 | 0.2532 | 0.3475 | -0.1442 |
| oc_pct_clean | D08 | East Coast & Eastern Plateau | 13 | 0.2631 | 0.3064 | -0.0229 |
| oc_pct_clean | D08 | East Coast & Southern Plains | 93 | 0.2020 | 0.2315 | 0.1615 |
| oc_pct_clean | D08 | Eastern Himalayas | 40 | 0.4273 | 0.5711 | -0.1442 |
| oc_pct_clean | D08 | Eastern Himalayas & Brahmaputra | 4 | 0.2161 | 0.2533 | -0.1062 |
| oc_pct_clean | D08 | Eastern Plateau & Hills | 118 | 0.1716 | 0.2312 | 0.0225 |
| oc_pct_clean | D08 | Gujarat Plains & Arid West | 41 | 0.1862 | 0.2458 | -0.0941 |
| oc_pct_clean | D08 | Middle Gangetic Plains | 8 | 0.2595 | 0.3258 | -0.2595 |
| oc_pct_clean | D08 | Southern & Western Plateau | 179 | 0.3644 | 0.5433 | -0.2316 |
| oc_pct_clean | D08 | Southern Plateau & East Coast | 160 | 0.3272 | 0.4723 | -0.1270 |
| oc_pct_clean | D08 | Trans-Gangetic Plains | 6 | 0.1575 | 0.1814 | -0.0703 |
| oc_pct_clean | D08 | Trans-Himalayan Arid | 1 | 0.0249 | 0.0249 | 0.0249 |
| oc_pct_clean | D08 | Upper & Middle Gangetic Plains | 171 | 0.1167 | 0.1506 | 0.0806 |
| oc_pct_clean | D08 | West Coast Plains | 6 | 0.3878 | 0.4300 | 0.1294 |
| oc_pct_clean | D08 | Western Arid & Semi-Arid | 175 | 0.1376 | 0.1775 | 0.0332 |
| oc_pct_clean | D08 | Western Himalayas | 16 | 0.7167 | 0.9929 | -0.5122 |
| oc_pct_clean | D08 | Western Plateau & Hills | 237 | 0.2668 | 0.5493 | -0.0741 |
| oc_pct_clean | XGB_A11 | Central Plateau & Hills | 232 | 0.2431 | 0.3272 | -0.1090 |
| oc_pct_clean | XGB_A11 | East Coast & Eastern Plateau | 13 | 0.2818 | 0.3317 | 0.0274 |
| oc_pct_clean | XGB_A11 | East Coast & Southern Plains | 93 | 0.2502 | 0.2875 | 0.2124 |
| oc_pct_clean | XGB_A11 | Eastern Himalayas | 40 | 0.4551 | 0.5403 | 0.0184 |
| oc_pct_clean | XGB_A11 | Eastern Himalayas & Brahmaputra | 4 | 0.1747 | 0.1860 | 0.0356 |
| oc_pct_clean | XGB_A11 | Eastern Plateau & Hills | 118 | 0.1942 | 0.2587 | 0.0700 |
| oc_pct_clean | XGB_A11 | Gujarat Plains & Arid West | 41 | 0.1709 | 0.2080 | 0.0285 |
| oc_pct_clean | XGB_A11 | Middle Gangetic Plains | 8 | 0.1855 | 0.2446 | -0.1712 |
| oc_pct_clean | XGB_A11 | Southern & Western Plateau | 179 | 0.3393 | 0.5025 | -0.1566 |
| oc_pct_clean | XGB_A11 | Southern Plateau & East Coast | 160 | 0.3440 | 0.4737 | -0.0358 |
| oc_pct_clean | XGB_A11 | Trans-Gangetic Plains | 6 | 0.1865 | 0.2002 | -0.0784 |
| oc_pct_clean | XGB_A11 | Trans-Himalayan Arid | 1 | 0.1960 | 0.1960 | 0.1960 |
| oc_pct_clean | XGB_A11 | Upper & Middle Gangetic Plains | 171 | 0.1404 | 0.1736 | 0.1175 |
| oc_pct_clean | XGB_A11 | West Coast Plains | 6 | 0.8432 | 0.9240 | 0.8432 |
| oc_pct_clean | XGB_A11 | Western Arid & Semi-Arid | 175 | 0.1492 | 0.1943 | 0.0494 |
| oc_pct_clean | XGB_A11 | Western Himalayas | 16 | 0.7845 | 1.0178 | -0.3166 |
| oc_pct_clean | XGB_A11 | Western Plateau & Hills | 237 | 0.2868 | 0.5354 | -0.0122 |
| oc_pct_clean | RF_A10 | Central Plateau & Hills | 232 | 0.2413 | 0.3275 | -0.0938 |
| oc_pct_clean | RF_A10 | East Coast & Eastern Plateau | 13 | 0.2842 | 0.3226 | 0.0559 |
| oc_pct_clean | RF_A10 | East Coast & Southern Plains | 93 | 0.2650 | 0.2987 | 0.2286 |
| oc_pct_clean | RF_A10 | Eastern Himalayas | 40 | 0.4515 | 0.5339 | 0.0109 |
| oc_pct_clean | RF_A10 | Eastern Himalayas & Brahmaputra | 4 | 0.1980 | 0.2112 | -0.0005 |
| oc_pct_clean | RF_A10 | Eastern Plateau & Hills | 118 | 0.1882 | 0.2552 | 0.0620 |
| oc_pct_clean | RF_A10 | Gujarat Plains & Arid West | 41 | 0.1851 | 0.2237 | 0.0785 |
| oc_pct_clean | RF_A10 | Middle Gangetic Plains | 8 | 0.1610 | 0.2115 | -0.1587 |
| oc_pct_clean | RF_A10 | Southern & Western Plateau | 179 | 0.3414 | 0.5055 | -0.1572 |
| oc_pct_clean | RF_A10 | Southern Plateau & East Coast | 160 | 0.3439 | 0.4625 | -0.0107 |
| oc_pct_clean | RF_A10 | Trans-Gangetic Plains | 6 | 0.1565 | 0.1830 | -0.0570 |
| oc_pct_clean | RF_A10 | Trans-Himalayan Arid | 1 | 0.3131 | 0.3131 | 0.3131 |
| oc_pct_clean | RF_A10 | Upper & Middle Gangetic Plains | 171 | 0.1302 | 0.1676 | 0.1055 |
| oc_pct_clean | RF_A10 | West Coast Plains | 6 | 0.3947 | 0.4808 | 0.3001 |
| oc_pct_clean | RF_A10 | Western Arid & Semi-Arid | 175 | 0.1643 | 0.2092 | 0.0851 |
| oc_pct_clean | RF_A10 | Western Himalayas | 16 | 0.7278 | 0.9454 | -0.2937 |
| oc_pct_clean | RF_A10 | Western Plateau & Hills | 237 | 0.2844 | 0.5430 | -0.0235 |
