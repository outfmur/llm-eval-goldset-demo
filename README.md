# llm-eval-goldset-demo

A small harness for a customer-facing scoring problem: **will this candidate be invited to interview for this job?**

The model (or a heuristic standing in for one) emits a score from 0 to 100. The decision a recruiter can audit is an ordinal grade:

| Grade | Meaning |
| --- | --- |
| H | No hard barrier, function on target, level comparable, required items met. |
| M | Exactly one gap. |
| L | Two or more gaps, or one big gap. |
| N | Hard barrier, or the wrong function. |

**Good** means H or M. The rules, including what is *not* a gap, are in [`docs/rubric.md`](docs/rubric.md). `goldeval.rubric.derive_grade` is the same rules in code. A gold file whose grade disagrees with its dimension fields is rejected at load.

This repository is the evaluation, not a production matcher. The people, employers, and postings are synthetic. Nothing here is a measured result from a live model or a real hiring process.

Author: Jeffrey Yang.

## Why a gold set

In a deployment, "the scores look reasonable" does not survive a prompt edit, a parser change, or a model upgrade. A hand-labeled gold set is the regression test you can put in CI.

A bare 0–100 score is an ordering signal. Two profiles at 70 can be a hard no and a maybe. The ordinal grade is the decision the score is attached to: it tells you whether a hard barrier fired, whether the function is wrong, and whether the remaining misses are one gap or several. List metrics then ask a different question from accuracy: of the jobs you would actually put in front of this person, how many are good, and did a gold N enter the top 20?

## Protocol

The fixture is built so those choices are visible in the files, not only in this page.

- **Rules frozen first.** [`docs/rubric.md`](docs/rubric.md) is rubric `v1`. Labels were coded as dimension fields, and the grade was derived. The mock scorers ran after that.
- **Blind grading.** `label_meta.blind` is true. Graders do not see model scores. The scorer never receives the gold grade.
- **Full, untruncated text.** Each pair stores `source_text_sha256` over the whole profile and the whole posting (`candidate text, a blank line, then the posting`). The loader checks the hash against the files on disk.
- **Second grader and adjudication.** Every pair has `grader-a` and `grader-b`. They disagree on 15 of 90 pairs, always by one step. `adjudication.final` matches the dimension record. It is not an average of the two grades. On this set, quadratic weighted kappa between the graders is **0.933**.
- **Employer-isolated holdout.** Seven fictional employers. `emp-lowtide` and `emp-sable` appear only in holdout; the other five appear only in dev. 66 dev pairs, 24 holdout pairs. When a scorer omits a grade, score cutpoints are fit on dev only.

Three fictional candidates, 30 jobs each:

| Id | Person | Profile |
| --- | --- | --- |
| `c-sales` | Maren Holt | Senior industrial sales leader, 16 years |
| `c-ml` | Adrian Cho | Mid-level ML engineer, 5 years |
| `c-grad` | Leona Varga | New graduate, software |

Location and visa show up in some postings. They are not gaps and they are not barriers. A facility clearance, a statutory licence, a required working language, and a new-grad-only role are the only hard barriers.

## Quickstart

From the repository root, with Python 3.10+:

```bash
pip install -e .
goldeval run --prompt prompts/v2.txt --out runs/heuristic-v2.json
goldeval report runs/heuristic-v2.json
```

No API key. The default scorer is a deterministic heuristic. `prompts/v2.txt` ends with `MOCK_EMPHASIS: rubric`, which tells that heuristic to apply the rubric to the structured fields on the posting. A hosted model never sees that line; it is stripped before the request.

## What this run measured

These numbers are `heuristic-rubric@1` on `prompts/v2.txt` against this fixture. They are not a model benchmark.

```
pairs 90  scorer heuristic  prompt v2  grades model
pooled  accuracy 0.956  kappa 0.935  concordance 0.960  spearman 0.931
noise   grade agreement 1.000  score MAE 0.00
candidate           conc  N@20     acc
c-grad             1.000     0   1.000
c-ml               1.000     0   1.000
c-sales            0.881     0   0.867
```

Dev accuracy on that run is 0.970. Holdout accuracy is 0.917. Quadratic kappa is 0.956 on dev and 0.875 on holdout. Spearman is against the gold grade's ordinal rank (N < L < M < H). Calibration MAE is empty because the gold file has no 0–100 score; the metric runs when `gold.score` is present.

The four grade misses are all on Maren Holt's slate. Each posting states `Core requirement: plant safety reviews` in the text, and the structured `required` list dropped it. Graders read the text, so the gold grade is L. The rubric heuristic reads structured fields only, so it scores those four as H, tied with her true H scores. A tie counts as 0.5 in concordance, which is why hers is 0.881, and pair-id order puts two of those ties inside her top 10 (good-share 0.800). N@20 is still 0. That is why the hash covers the full text, and why a prompt sent to a model tells it to count a requirement that a parser dropped. The full table is in [`reports/sample-report.md`](reports/sample-report.md).

Pairwise concordance is the share of pairs whose gold grades differ and whose scores put the better grade first. A score tie counts as 0.5, which is chance. Pairs are compared inside one candidate. You rank one person's jobs, not two people's jobs against each other.

## Catch a regression

```bash
goldeval compare runs/baseline-heuristic-v2.json runs/example-heuristic-v1.json
```

`prompts/v1.txt` is a lexical overlap scorer. It emits a score and a null grade, counts preferred items, lowers the score for an on-site posting when the profile says "open to remote", and does read a core line in the text. It does not apply clearance, licence, language, new-grad, level, or years rules. Grade metrics for that run use cutpoints fit on the dev split only. The gate below does not use those grades. It uses the score for ordering and the gold grade for N-in-top-20.

```
candidate          n      base       new     delta   N@20  result
c-grad            30     1.000     0.860    -0.140      1  REGRESSION concordance drop, N in top-20
c-ml              30     1.000     0.795    -0.205      1  REGRESSION concordance drop, N in top-20
c-sales           30     0.881     1.000    +0.119      0  ok
all pairs                0.960     0.885    -0.075         not a gate

result: regression
```

Maren's ordering gets better by 0.119, and no gold N enters her top 20. That row passes. Adrian's concordance drops by 0.205 and a gold N enters his top 20. Leona's drops by 0.140, with a gold N in her top 20. The process exits 1. The last row pools within-candidate pairs and is not a gate: a single pooled delta hides that one slate improved and two got worse, including a hard no inside the interview list.

The default gates are a concordance drop greater than 0.03 for any candidate, or any gold N in that candidate's top 20. Both are flags:

```bash
goldeval compare runs/a.json runs/b.json --max-concordance-drop 0.03 --max-n-in-top20 0
```

CI runs the v2 heuristic and compares it to `runs/baseline-heuristic-v2.json` with a drop tolerance of 0. Update that file in the same change as a deliberate scorer or label edit.

The mock agrees with itself: two passes, grade agreement 1.000, score MAE 0.00. Score a live model twice before treating a concordance move inside that noise as a real change.

## Plug in a model

`prompts/v2.txt` is the system prompt. The user message is the full posting and the full profile.

```bash
export GOLDEVAL_BASE_URL=http://127.0.0.1:8000/v1   # chat-completions root
export GOLDEVAL_API_KEY=...                         # OPENAI_API_KEY is also read
export GOLDEVAL_MODEL=...                           # the name that server expects
goldeval run --scorer openai --prompt prompts/v2.txt --out runs/model-v2.json
```

The client posts `{base}/chat/completions` with temperature 0. It asks for JSON `{"score": 0, "grade": "H"}`. A null grade is legal: ordering metrics still run, and H/M/L/N cutpoints are chosen by quadratic weighted kappa on the dev split only, on a grid of 5 points. Holdout labels are not used to pick the cutpoints.

## Adapter

A private matcher keeps its own features. It exports scores in this shape:

```json
{"pair_id": "p-sales-01", "run": {"scorer": "export", "model_version": "matcher-0.1", "prompt_version": "prompt-a", "resume_version": "resume-1"}, "scores": {"score": 82, "required_hit": 1.0}, "predicted_grade": "H"}
```

`predicted_grade` may be null. Extra numeric fields sit next to `score`.

```bash
python examples/adapt_scores.py examples/scores.csv -o /tmp/preds.jsonl
goldeval report /tmp/preds.jsonl --gold data/goldset.jsonl
goldeval compare /tmp/before.jsonl /tmp/after.jsonl --gold data/goldset.jsonl
```

`examples/scores.csv` is a format sample with three made-up rows. It is not a measured run. The column contract is in `goldeval.adapter`.

## Gold record

```json
{
  "pair_id": "p-sales-01",
  "candidate_id": "c-sales",
  "job_id": "j-sales-01",
  "gold": {
    "grade": "H",
    "function": "R",
    "level_step": 0,
    "required": "3/3",
    "core_absent": false,
    "preferred": null,
    "hard_barrier": null,
    "years_short": 0.0,
    "reason": "..."
  },
  "label_meta": {
    "rubric_version": "v1",
    "grader": "grader-a",
    "blind": true,
    "source_text_sha256": "...",
    "split": "dev",
    "employer_id": "emp-cedar"
  },
  "adjudication": {
    "labels": [
      {"grader": "grader-a", "grade": "H"},
      {"grader": "grader-b", "grade": "H"}
    ],
    "final": "H"
  }
}
```

`years_short` is the fraction of a stated years requirement the person is short of, or null when the posting states none. It is a dimension because the decision order uses it, and it is ignored when level already counted a gap. `preferred` is stored and then ignored. Function codes are R (on target), A (adjacent), W (wrong). `level_step` is job level minus candidate level.

Profiles live in `data/candidates.jsonl`, postings in `data/jobs.jsonl`. Both are marked `synthetic: true`.

## Adapt it to a customer's domain

Keep the runner, the metrics, the per-candidate gate, and the dev-only cutpoint fit. Replace the three profiles, the postings, and the adjacency map in `goldeval.dimensions` if you still want a heuristic. A matcher that already stores function as R/A/W can skip that map and call `derive_grade` on its own dimension records.

If the customer's question is still "interview, or not", keep rubric v1 and change the examples. If the question is different, change `docs/rubric.md` and `goldeval.rubric` together and bump `rubric_version`. Keep location and visa out of the grade. Put employers entirely in dev or entirely in holdout. Gate each person. A pooled concordance can rise while one person's top 20 picks up a gold N.

## Design notes

- `goldeval run` writes a self-contained run JSON under `runs/` and a strict prediction JSONL beside it. `compare` and `report` recompute metrics from the records.
- Concordance, Spearman, and top-K use the score. Exact-grade accuracy, per-class precision/recall/F1, confusion, and quadratic kappa use the grade, or the dev-fitted grade when the model left it null.
- List metrics at 5, 10, and 20 are in the run JSON and in the sample report: share of good in the top K, capture of that candidate's good jobs, and the count of gold N.
- The noise floor is a second pass on the same inputs. For this heuristic it is exact agreement. The field is there so a live model has a place to record its own floor.
- Top-20 is computed on each candidate's full slate of 30 jobs. Holdout here is 8 jobs per person, which is too short for a top-20 list, so the gate does not pretend otherwise. Holdout is where you read generalization and where you refuse to fit cutpoints.

## Development

```bash
pip install -e ".[dev]"
ruff check src tests examples
ruff format --check src tests examples
pytest
```

CI on Python 3.10 and 3.12 runs those checks and the v2 regression gate. The license is MIT.
