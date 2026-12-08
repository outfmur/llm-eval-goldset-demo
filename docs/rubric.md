# Interview-likelihood rubric (v1)

A 0–100 score is an ordering signal. It does not say whether a recruiter should
spend an interview on someone. This rubric is the ordinal decision the score
sits behind. `goldeval.rubric.derive_grade` is the same rules in code: a gold
grade that disagrees with its dimension fields is rejected at load time.

The question being graded is: **how likely is this candidate to be invited to
interview for this job?**

| Grade | Meaning |
| --- | --- |
| H | No hard barrier, function on target, level comparable, every checkable required item met, years not a separate gap. |
| M | Exactly one gap, and no big gap. |
| L | Two or more gaps, or one big gap. |
| N | A hard barrier, or the wrong function. |

**Good** means H or M. Preferred qualifications never change the grade.
Location and visa are pre-filters. They are not gaps and they are not barriers
in this rubric.

## Decision order

Apply these in order. Stop when the result is N.

1. **Hard barrier → N.** The only barriers are:
   - a facility clearance that must already be held at hire
   - a statutory licence that must already be held
   - a required working language the candidate does not have
   - a role open only to students and new graduates, when the candidate is not one
2. **Function W (wrong) → N.** Function A (adjacent) is not N.
3. **Count gaps**, then:
   - no gaps → H
   - exactly one regular gap and no big gap → M
   - one big gap, or two or more regular gaps → L

### What counts as a gap

- **Function A** is one big gap. A perfect adjacent profile is still L.
- **Level step** is `job level − candidate level` on one integer ladder.
  - `+1` (job is one level above the person): a gap
  - `+2` or more: a big gap
  - `0` or `-1` (level with the job, or one level above it): no level gap
  - `-2`: a gap
  - `-3` or less: a big gap
  - `null`: no level signal
- **Years short** is `(required − held) / required` when the person is short, else 0. Under 50% is a gap. 50% or more is a big gap. If level already contributed a gap or a big gap, years are not counted again. A level step of `-1` or `0` did **not** contribute a gap, so years still count.
- **Required items**, written `met/total`:
  - 1 unmet → one gap
  - 2 or more unmet → two gaps (not one per extra item)
  - a missing **core** item (`!`) → one big gap, and that item is not also counted in the unmet tally
- **Preferred items** are stored as `met/total` or null and then ignored.

The ladder in the fixture is only a shared scale: 1 new grad, 2 mid, 3 senior, 4 director. The rules care about the step, not the names.

## Examples

All of these are synthetic. Preferred items are shown so it is obvious they do not move the grade.

**H.** Function R, level step −1, required 4/4, core not absent, years short 0, no barrier. Preferred 0/3. Grade H. One level of extra seniority is not a penalty, and a preferred miss is not a gap.

**M, from level only.** Function R, level step +1, required 3/3, years short 0.40, no barrier. Grade M. Years would have been their own gap, but level already counted one, so years are not added. One gap, not two.

**M, from years only.** Function R, level step 0, required 5/5, years short 0.25, no barrier. Grade M.

**L, adjacent function.** Function A, level step 0, required 4/4, years short 0. Grade L. Skills and level do not cancel a big gap.

**L, two unmet requirements.** Function R, level step 0, required 2/4, years short 0. Grade L. Two unmet items are counted as two gaps.

**L, missing core.** Function R, level step 0, required 2/3, core absent, years short 0. Grade L. The missing core is the one unmet item, so it is a big gap and not also a regular gap.

**L, years at least half short, and the person is one level *above* the job.** Function R, level step −1, required 3/3, years short 0.80. Grade L. Level step −1 is comparable, so it does not block the years rule. 80% short is a big gap.

**L, far over the level of the job.** Function R, level step −3, required 3/3, years short 0. Grade L.

**N, clearance.** Hard barrier `clearance`, even if function is R and every skill matches. Grade N. The same shape with `statutory_licence`, `working_language`, or `new_grad_only` is also N.

**N, wrong function.** Function W, no barrier. Grade N. Do not bother counting skills.

**Not a gap.** A posting that says the desk is in Tulsa, or that visa is discussed later, stays H when the dimensions above are clean. `derive_grade` rejects `location` and `visa` if they are stored in `hard_barrier`.

## How a pair is labeled

Graders read the **full, untruncated** posting and profile. They code the dimension fields. They do not see model scores (`label_meta.blind`). A second grader records a grade on the same pair. `adjudication.final` is the grade that matches the dimension record after that check; it is not an average. `gold.grade` must equal both `adjudication.final` and `derive_grade(gold)`.

`years_short` is stored on the gold object because the decision order needs it. It is null when the posting states no years requirement.

The dev and holdout split is by employer. An employer id appears in only one split, so a threshold fit on dev cannot see that employer's jobs.

## What this file is not

It is not a claim about any live model, any employer, or any private dataset. The fixture that uses it is generated for this repository and marked synthetic.
