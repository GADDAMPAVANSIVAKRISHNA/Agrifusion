# Crop disease dataset assessment

## Finding

No georeferenced, dated, crop-specific, severity-labeled, ground-verified crop disease dataset was found in the OpenFarm repository, database schema, or current AgriFusion pilot. The live dataset inventory contains no disease observation table or satellite-aligned disease labels. Therefore satellite-based crop disease-risk model development is **currently unsuitable**; acquiring verified field observations is a prerequisite.

## Publicly documented candidates

| Dataset/source | Public access and licensing | Available label/metadata | Satellite alignment and limits |
|---|---|---|---|
| [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset) and [Hugging Face dataset card](https://huggingface.co/datasets/mohanty/PlantVillage) | Publicly accessible images. The inspected repository README describes it as open access but does not state a clear reuse license for all underlying images. Do not redistribute or use commercially until the applicable image-level rights are confirmed. | 54,306 leaf images, 14 crop species, 26 disease classes in the project README; image labels and, in the newer HF card, leaf IDs/crop/disease. | Leaf photographs, not field polygons or satellite pixels; no documented GPS, acquisition dates, field severity, or satellite alignment. Useful only as a separate image-based benchmark, with leaf grouping respected. |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset), [paper](https://arxiv.org/abs/1911.10317), and [repository license file](https://github.com/pratikkayal/PlantDoc-Dataset/blob/master/LICENSE.txt) | Repository advertises CC-BY-4.0. The paper says images were scraped from the internet; dataset-level licensing does not necessarily establish rights for every third-party image. Verify rights before redistribution/commercial use. | 2,598 annotated images across 13 plant species and up to 17 disease classes; labels are for visual detection/classification. | No verified GPS, observation date, field polygon, severity, or satellite-match metadata. Image-based visual detection only; not satellite ground truth. |
| EPPO Global Database | [Public database](https://gd.eppo.int/). The inspected description documents pest facts, host plants, geographic distribution maps, and reports. The site does not provide an open, dataset-wide license for extracting/redistributing records. Respect terms and permissions. | Pest/species and regional distribution information; disease/event dates, field coordinates, crop-specific severity, and consistent ground-verified labels are not established by the public description. | Useful for taxonomy and broad surveillance context, not a ready point-level disease-risk training table. |
| GBIF occurrence records | [GBIF occurrence portal](https://www.gbif.org/occurrence/search) and downloads. Access was blocked (HTTP 403) during this audit; per-dataset record licensing and metadata must be checked at download time. | Some pathogen/pest specimens may carry coordinates and event dates, but record fields, coordinate precision, identification verification, and licenses vary by publishing dataset. | Candidate for exploratory pathogen occurrence sourcing only. A specimen occurrence is not equivalent to an infected crop plot, disease severity, or a negative control; no disease-event completeness is assumed. |

## Scientific decision

- **PlantVillage/PlantDoc:** potential image-based leaf-disease detection datasets only; do not merge them into the satellite table or claim remote-sensing risk validation.
- **EPPO/GBIF:** potential species/distribution context after license and provenance review; not verified field-level severity labels.
- **NDVI/NDMI/SAR/thermal anomalies:** may be predictors or screening signals after validation, but must never be converted into artificial disease labels.

## Recommended defensible data acquisition

Run a prospective, consented field-survey protocol with crop species/cultivar, disease/pathogen diagnosis (lab or trained agronomist), observation date/time and date precision, severity scale with rubric, georeferenced plot/polygon and horizontal accuracy, phenological stage, management/treatment, observer and verification method, and disease-negative control status. Capture geotagged leaf/plant photos under an explicit license. Link satellite observations only when the field footprint and acquisition date precede or coincide with the observation under a prespecified window. Store data source, permission, and label confidence at record level; reserve entire farms/regions and later seasons for testing.

Until that dataset exists, only a separate leaf-image classifier benchmark may be considered. Do not claim that such a classifier predicts satellite-observed field disease risk.
