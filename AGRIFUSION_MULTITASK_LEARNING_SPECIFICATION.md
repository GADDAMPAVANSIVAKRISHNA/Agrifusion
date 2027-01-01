# AgriFusion multitask learning specification

## Joint population

- Soil pH.
- Soil organic carbon.
- Available nitrogen.
- Electrical conductivity.

Verified joint target availability:

- Joint records: 8,411.
- Training: 5,842.
- Validation: 1,309.
- Test: 1,260.

These counts include all four targets only. Each task also has a separate target-availability view and split assignment.

## Output specification

Use four regression heads:

- pH, pH scale.
- OC, percent.
- Available N, kg/ha.
- EC, dS/m.

Keep target transforms and task scales explicit. A masked multihead loss must exclude missing task targets rather than imputing synthetic labels.

## Loss design

Start with a task-masked mean squared error or Huber loss. Normalize task losses before summing. Loss weights must be determined from the training/CV partition only, not validation/test performance. Candidate weighting methods include fixed inverse-variance, uncertainty weighting and gradient balancing, but none is approved until controlled experiments.

## Leakage and masking

- All samples retain the master 50 km split assignment.
- Target values outside an available mask are excluded.
- Co-measured soil targets remain excluded from predictors.
- No target-derived category or SoilGrids estimate enters the input.
- pH and OC method/depth limitations remain source-level restrictions.
