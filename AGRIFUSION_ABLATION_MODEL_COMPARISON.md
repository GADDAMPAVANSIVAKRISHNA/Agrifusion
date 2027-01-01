# AgriFusion Phase 6 Step 5 — Complete 16-Configuration Ablation Comparison Table

**Population:** Identical `7,000` train (`5` spatial CV folds) and `1,500` external validation rows (`233` `50 km` blocks; independent test set locked).

## Target: `ph_clean` (`pH units`)
| Exp | Configuration | Preds | Mode | RF Val MAE | RF Val RMSE | RF Val R² | RF CV MAE | XGB Val MAE | XGB Val RMSE | XGB Val R² | XGB CV MAE |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A01` | Sentinel-1 only | 24 | `trained_new` | `0.767554` | `0.932705` | `-0.064629` | `0.855431` | `0.777774` | `0.955410` | `-0.117093` | `0.882349` |
| `A02` | Sentinel-2 only | 33 | `trained_new` | `0.669120` | `0.848469` | `0.118988` | `0.748485` | `0.666997` | `0.868856` | `0.076142` | `0.750326` |
| `A03` | Landsat only | 25 | `trained_new` | `0.625665` | `0.799280` | `0.218179` | `0.696122` | `0.641358` | `0.824482` | `0.168099` | `0.689949` |
| `A04` | Historical weather only | 34 | `trained_new` | `0.532414` | `0.693409` | `0.411579` | `0.534567` | `0.532999` | `0.697335` | `0.404897` | `0.535889` |
| `A05` | Terrain only | 10 | `trained_new` | `0.696029` | `0.872654` | `0.068049` | `0.772164` | `0.719941` | `0.910819` | `-0.015251` | `0.797715` |
| `A06` | Sentinel-2 plus Landsat | 58 | `trained_new` | `0.618897` | `0.790694` | `0.234886` | `0.693939` | `0.623176` | `0.802955` | `0.210973` | `0.682447` |
| `A07` | Sentinel-1 plus Sentinel-2 plus Landsat | 82 | `trained_new` | `0.618981` | `0.788440` | `0.239241` | `0.702273` | `0.614999` | `0.792752` | `0.230897` | `0.685161` |
| `A08` | All satellite modalities plus historical weather | 116 | `trained_new` | `0.536387` | `0.696213` | `0.406811` | `0.550986` | `0.541783` | `0.703422` | `0.394462` | `0.547600` |
| `A09` | All satellite modalities plus terrain | 92 | `trained_new` | `0.593564` | `0.759836` | `0.293440` | `0.674442` | `0.586565` | `0.755490` | `0.301499` | `0.660439` |
| `A10` | Historical weather plus terrain | 44 | `trained_new` | `0.520324` | `0.681604` | `0.431443` | `0.550579` | `0.524367` | `0.686249` | `0.423667` | `0.538475` |
| `A11` | Full multimodal fusion | 126 | `reused_step4_reference` | `0.521346` | `0.683360` | `0.428509` | `0.561772` | `0.518648` | `0.678400` | `0.436776` | `0.543265` |
| `A12` | Full multimodal fusion excluding Sentinel-1 | 102 | `trained_new` | `0.520148` | `0.681775` | `0.431158` | `0.558337` | `0.519318` | `0.679165` | `0.435504` | `0.542900` |
| `A13` | Full multimodal fusion excluding Sentinel-2 | 93 | `trained_new` | `0.518851` | `0.679174` | `0.435490` | `0.559569` | `0.521083` | `0.678880` | `0.435978` | `0.543727` |
| `A14` | Full multimodal fusion excluding Landsat | 101 | `trained_new` | `0.524217` | `0.686380` | `0.423448` | `0.560734` | `0.525595` | `0.690222` | `0.416975` | `0.548085` |
| `A15` | Full multimodal fusion excluding historical weather | 92 | `dedup_alias_A09` | `0.593564` | `0.759836` | `0.293440` | `0.674442` | `0.586565` | `0.755490` | `0.301499` | `0.660439` |
| `A16` | Full multimodal fusion excluding terrain | 116 | `dedup_alias_A08` | `0.536387` | `0.696213` | `0.406811` | `0.550986` | `0.541783` | `0.703422` | `0.394462` | `0.547600` |

## Target: `oc_pct_clean` (`percentage points`)
| Exp | Configuration | Preds | Mode | RF Val MAE | RF Val RMSE | RF Val R² | RF CV MAE | XGB Val MAE | XGB Val RMSE | XGB Val R² | XGB CV MAE |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A01` | Sentinel-1 only | 24 | `trained_new` | `0.301699` | `0.434945` | `-0.001331` | `0.314559` | `0.303134` | `0.439544` | `-0.022616` | `0.317478` |
| `A02` | Sentinel-2 only | 33 | `trained_new` | `0.293341` | `0.428550` | `0.027899` | `0.305143` | `0.294680` | `0.432220` | `0.011180` | `0.305876` |
| `A03` | Landsat only | 25 | `trained_new` | `0.284794` | `0.422253` | `0.056255` | `0.296311` | `0.284145` | `0.423568` | `0.050368` | `0.297231` |
| `A04` | Historical weather only | 34 | `trained_new` | `0.257379` | `0.400035` | `0.152960` | `0.278007` | `0.259397` | `0.404860` | `0.132404` | `0.276378` |
| `A05` | Terrain only | 10 | `trained_new` | `0.276416` | `0.410175` | `0.109472` | `0.288890` | `0.276367` | `0.414252` | `0.091684` | `0.291463` |
| `A06` | Sentinel-2 plus Landsat | 58 | `trained_new` | `0.284369` | `0.421185` | `0.061024` | `0.296388` | `0.283651` | `0.423463` | `0.050842` | `0.296466` |
| `A07` | Sentinel-1 plus Sentinel-2 plus Landsat | 82 | `trained_new` | `0.283502` | `0.420095` | `0.065881` | `0.296561` | `0.283345` | `0.420967` | `0.061995` | `0.297106` |
| `A08` | All satellite modalities plus historical weather | 116 | `trained_new` | `0.262025` | `0.401138` | `0.148284` | `0.280250` | `0.259923` | `0.402553` | `0.142260` | `0.280716` |
| `A09` | All satellite modalities plus terrain | 92 | `trained_new` | `0.267896` | `0.403752` | `0.137147` | `0.281789` | `0.268806` | `0.405915` | `0.127874` | `0.282066` |
| `A10` | Historical weather plus terrain | 44 | `trained_new` | `0.256061` | `0.395384` | `0.172543` | `0.277044` | `0.258512` | `0.400906` | `0.149266` | `0.277547` |
| `A11` | Full multimodal fusion | 126 | `reused_step4_reference` | `0.259780` | `0.397158` | `0.165101` | `0.277903` | `0.257636` | `0.398901` | `0.157753` | `0.277313` |
| `A12` | Full multimodal fusion excluding Sentinel-1 | 102 | `trained_new` | `0.259017` | `0.396056` | `0.169726` | `0.277046` | `0.256846` | `0.398469` | `0.159576` | `0.277015` |
| `A13` | Full multimodal fusion excluding Sentinel-2 | 93 | `trained_new` | `0.258709` | `0.397045` | `0.165573` | `0.277529` | `0.257521` | `0.398366` | `0.160011` | `0.278533` |
| `A14` | Full multimodal fusion excluding Landsat | 101 | `trained_new` | `0.258948` | `0.396384` | `0.168348` | `0.277441` | `0.257698` | `0.397978` | `0.161647` | `0.277017` |
| `A15` | Full multimodal fusion excluding historical weather | 92 | `dedup_alias_A09` | `0.267896` | `0.403752` | `0.137147` | `0.281789` | `0.268806` | `0.405915` | `0.127874` | `0.282066` |
| `A16` | Full multimodal fusion excluding terrain | 116 | `dedup_alias_A08` | `0.262025` | `0.401138` | `0.148284` | `0.280250` | `0.259923` | `0.402553` | `0.142260` | `0.280716` |

