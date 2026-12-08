# goldeval report · v2

> Synthetic fixture. People, employers, and postings are invented. Figures describe this run only.

- Scorer: `heuristic` · model `heuristic-rubric@1`
- Prompt: `prompts/v2.txt` (v2)
- Pairs: 90 · grade source: model
- Created: 2026-12-08T10:22:22+00:00

## Pooled

| accuracy | macro F1 | kappa (quadratic) | concordance | spearman | calibration MAE |
| --- | --- | --- | --- | --- | --- |
| 0.956 | 0.958 | 0.935 | 0.960 | 0.931 | n/a |

### Per class

| grade | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| N | 1.000 | 1.000 | 1.000 | 24 |
| L | 1.000 | 0.833 | 0.909 | 24 |
| M | 1.000 | 1.000 | 1.000 | 18 |
| H | 0.857 | 1.000 | 0.923 | 24 |

### Confusion (rows are gold, columns are the evaluated grade)

| gold \\ pred | N | L | M | H |
| --- | --- | --- | --- | --- |
| N | 24 | 0 | 0 | 0 |
| L | 0 | 20 | 0 | 4 |
| M | 0 | 0 | 18 | 0 |
| H | 0 | 0 | 0 | 24 |

## Per candidate

The regression gate reads this table, not the pooled row. Top-20 counts gold grade N inside the candidate's own ranking.

| candidate | n | accuracy | kappa | concordance | spearman | good@10 | cap@10 | N@20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| c-grad | 30 | 1.000 | 1.000 | 1.000 | 0.986 | 1.000 | 0.714 | 0 |
| c-ml | 30 | 1.000 | 1.000 | 1.000 | 0.989 | 1.000 | 0.714 | 0 |
| c-sales | 30 | 0.867 | 0.817 | 0.881 | 0.824 | 0.800 | 0.571 | 0 |

Good means H or M. good@K is the share of the top K that is good. cap@K is the share of that candidate's good jobs captured in the top K. N@K counts gold grade N in the top K.

| candidate | good@5 | cap@5 | N@5 | good@10 | cap@10 | N@10 | good@20 | cap@20 | N@20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| c-grad | 1.000 | 0.357 | 0 | 1.000 | 0.714 | 0 | 0.700 | 1.000 | 0 |
| c-ml | 1.000 | 0.357 | 0 | 1.000 | 0.714 | 0 | 0.700 | 1.000 | 0 |
| c-sales | 1.000 | 0.357 | 0 | 0.800 | 0.571 | 0 | 0.700 | 1.000 | 0 |

## Dev and holdout

Holdout employers do not appear in dev. Score cutpoints, when used, are fit on dev only. Top-20 is not reported on a split: a holdout slate is too short for that list.

| split | n | accuracy | kappa | concordance | spearman |
| --- | --- | --- | --- | --- | --- |
| dev | 66 | 0.970 | 0.956 | 0.974 | 0.955 |
| holdout | 24 | 0.917 | 0.875 | 0.917 | 0.862 |

## Graders

Quadratic weighted kappa, grader vs grader: 0.933.

## Noise floor

Two passes on the same inputs. Grade agreement 1.000. Score MAE 0.00. Exact score agreement 1.000.

## Score cutpoints

The scorer emitted a grade for every pair. No cutpoints were fit.

## Where the evaluated grade misses the gold grade

- `p-sales-15` Maren Holt · Director, Safety-Critical Accounts: gold L, evaluated H, score 96. Function is on target. Level step 0 is comparable. Years are not a gap. A core required item is absent, which is a big gap. Every counted required item is met. Preferred items do not change the grade.
- `p-sales-16` Maren Holt · Head of Specified Equipment Sales: gold L, evaluated H, score 96. Function is on target. Level step 0 is comparable. Years are not a gap. A core required item is absent, which is a big gap. Every counted required item is met. Preferred items do not change the grade.
- `p-sales-17` Maren Holt · Regional Director, Inspected Plant Sales: gold L, evaluated H, score 96. Function is on target. Level step 0 is comparable. Years are not a gap. A core required item is absent, which is a big gap. Every counted required item is met. Preferred items do not change the grade.
- `p-sales-18` Maren Holt · Senior Manager, Regulated OEM Sales: gold L, evaluated H, score 96. Function is on target. Level step 0 is comparable. Years are not a gap. A core required item is absent, which is a big gap. Every counted required item is met. Preferred items do not change the grade.

_goldeval 0.1.0_
