# expense-auditor

[![CI](https://github.com/SlateGitOrg/expense-auditor/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/expense-auditor/actions/workflows/ci.yml)

![expense-auditor](assets/hero.png)

expense-auditor builds a short list of employees for a full expense audit. Instead of running
Benford's law on each person's handful of claims, it tests four behaviours (claims just under the
receipt limit, round amounts, the same amount repeated, and a first-digit profile) against what
peers in the same expense categories do, with exact tail probabilities and one
Benjamini-Hochberg correction across every employee and every test. The data is synthetic: a
seeded simulator produces a year of claim lines for 1,200 employees with eleven planted
behaviours, so every result can be scored against ground truth. Three notebooks walk through the
audit, the Benford conformity question, and why the per-employee shortcut flags the wrong people.

## The problem

An internal audit team reviewing a year of travel and expense claims for 1,200 employees can audit
only a few dozen people in full. Running Benford's law per employee flags low-volume claimants by
chance and fires on categories that never follow Benford (fixed per diems, parking tariffs),
while the behaviours that indicate invented or gamed claims (amounts just under the receipt
limit, round numbers, the same amount again and again) go untested. Auditors need a short list
where each flag names a behaviour, is measured against peers in the same categories, and
survives multiple-testing control.

## How it works

```mermaid
flowchart LR
    A["Claim lines<br/>(employee, category, amount)"] --> B["Applicability check<br/>per category"]
    B -->|"free-amount categories"| C["Peer rates per category<br/>leave-one-out"]
    B -->|"tariff categories dropped"| X["Excluded from all four tests"]
    C --> D["Per employee tests<br/>threshold, round, repeat, digit<br/>exact tails"]
    D --> E["One BH correction<br/>across all tests"]
    E --> F["Ranked audit list<br/>flags, effect, exposure"]
```

- `simulate.py` builds the ledger and keeps the ground truth.
- `applicability.py` marks a category as fixed when one amount takes more than 25% of its lines,
  and as Benford-suitable when it is not fixed and its 1st-99th percentile amounts span at least
  half an order of magnitude. Per diem and parking are fixed; airfare, hotel, meals, taxi and
  mileage are suitable.
- `peer.py` computes, for each employee, per-category peer rates with that employee's own claims
  removed, and turns the employee's category mix into an expected count.
- `behaviours.py` runs the tests, `poibin.py` supplies the exact Poisson-binomial tail, `fdr.py`
  the Benjamini-Hochberg step-up, and `audit.py` ranks employees by number of flags, then by the
  largest single-test effect, then by dollar exposure (see design decision 7).
- `benford.py` holds the expected distributions, chi-square and MAD with Nigrini's bands.
  `evaluate.py` scores an audit against the planted truth and implements the naive rule the third
  notebook compares against.

The four tests, all one-sided:

| Test | Statistic | Null |
|---|---|---|
| threshold | claims in [limit - $5, limit), limit $75 | Poisson-binomial with each claim's chance set by the peer rate in its category |
| round | claims that are whole multiples of $5 | same, with the peer round-number rate |
| repeat | count of the most repeated identical amount | seeded Monte Carlo (199 draws) redrawing amounts from peers; extreme results finished with an exact tail |
| digit | first-digit chi-square | the first-digit mix the employee's categories produce among peers (not the textbook curve); needs at least 50 testable claims |

Threshold, round and repeat need at least 10 claims in free-amount categories.

## Quick start

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"

expense-auditor audit --seed 17 --fdr 0.05   # ranked audit list
pytest -q                                    # unit tests and headless notebook execution
```

The notebooks are in `notebooks/` and are committed with outputs cleared. The test suite executes
each one with `nbclient` and checks the JSON in its last (`summary`-tagged) cell against the
package. To open them interactively, install a Jupyter front end such as `jupyterlab` (it is not a
dependency of this project) and use the Python 3 kernel from the same environment.

## Example output

Output of `expense-auditor audit --seed 17 --fdr 0.05`:

```text
expense-auditor audit  seed=17  fdr=0.05
tests run: 3430  rejected: 16  employees flagged: 11

 #  employee claims    exposure  flags
 1  E1110       136  $ 9,040.42  round 75 vs 12.1 (q=8.2e-43); repeat 9 identical vs 2.8 (q=3.3e-04)
 2  E0369        76  $ 1,042.76  repeat 17 identical vs 2.1 (q=6.3e-27); digit chi2 38.0 vs 6 df (q=2.9e-04)
 3  E0698       111  $ 2,812.14  threshold 29 vs 2.5 (q=9.4e-21); digit chi2 153.6 vs 8 df (q=4.0e-26)
 4  E0177       154  $ 2,136.88  threshold 28 vs 2.6 (q=1.3e-18); digit chi2 138.4 vs 8 df (q=4.4e-23)
 5  E0910       121  $ 3,134.81  repeat 16 identical vs 2.6 (q=8.2e-21); digit chi2 36.5 vs 8 df (q=3.2e-03)
 6  E0673        60  $   819.64  round 32 vs 6.4 (q=2.1e-14)
 7  E0132        76  $ 4,098.98  round 29 vs 4.0 (q=9.8e-18)
 8  E0517        62  $   740.95  threshold 11 vs 0.8 (q=1.4e-08)
 9  E0899        61  $   476.20  threshold 8 vs 1.4 (q=1.4e-02)
10  E0852       157  $ 5,148.50  digit chi2 47.9 vs 7 df (q=1.1e-05)
11  E0540       185  $28,950.19  digit chi2 97.1 vs 8 df (q=6.4e-15)

planted employees flagged with their planted behaviour: 11 of 11; clean employees flagged: 0 of 1189
naive per-employee Benford rule (first-digit MAD > 0.015) would flag 1178 of 1189 clean employees
```

`q` is the Benjamini-Hochberg adjusted p-value. For the first two behaviours the numbers are
observed vs expected claim counts, for repeats the size of the largest group of identical amounts,
and for digits the chi-square statistic against its degrees of freedom. Exposure is the dollar
amount of the implicated claims, each weighted by the share of such claims the peer rate cannot
explain, counted once per claim.

All 11 planted employees are flagged with the behaviour that was planted and none of the 1,189
clean employees is. Several planted employees carry a second flag that follows from the first:
a threshold gamer's amounts cluster at first digit 7 and a copy-paster's repeated amount skews
the digits, while a round-number inventor's amounts repeat because few round values exist. The naive rule flags almost every clean employee because nine digit shares from a few
dozen claims are never close to the Benford curve.

## Design decisions

1. **Peers are leave-one-out category rates, scaled by the employee's own mix.** A heavy
   traveller and a low-volume claimant are compared with what peers do in the categories each
   one actually claims in, and an employee never contributes to the rate they are judged against.
   The trade-off is the assumption that employees in a category draw from one common amount
   distribution. The simulator honours that; a real ledger would need strata (grade, site,
   cost centre) and a larger peer group per stratum.
2. **Exact Poisson-binomial tails, not a normal approximation.** Expected counts here are small
   (a clean employee with 60 free-amount claims expects about one in the $70-$75 window), where the normal
   approximation is poor and the p-values it gives in the tail are wrong by orders of
   magnitude. The dynamic programme costs O(n^2) per employee and uses only additions of
   non-negative terms, so deep tails keep relative precision (tested against brute force and the
   binomial).
3. **The repeat test is two-stage.** 199 Monte Carlo draws cannot produce a p-value below
   1/200, and with 3,430 tests no Benjamini-Hochberg threshold is that large, so a pure
   Monte Carlo test could never flag anyone. Results at or under 0.05 are finished with the
   exact Poisson-binomial tail for each repeated amount, Bonferroni-adjusted over the employee's
   distinct amounts and only for amounts repeated at least three times (a lone pair keeps its
   Monte Carlo p-value). An amount's peer frequency is floored at its category's collision
   probability (the average chance of any one amount), not at half a claim: a half-claim floor
   made a single coincidental pair among 11 claims look like p=3e-6 and flagged clean employees.
   Across seeds 1 to 24 (28,536 clean employees) these two changes cut clean-employee flags from 16 to 4, none of them repeat flags, with the same planted
   recovery. Results above 0.05 keep the Monte
   Carlo p-value.
4. **Digit tests compare with peers, not with Benford.** In the ledger only mileage is within
   Nigrini's "acceptable" band on first digits (notebook 2), because every category is bounded.
   Each employee is compared with the first-digit mix their own categories produce among peers,
   sparse cells are pooled until each expects at least 5 claims, and employees with fewer than
   50 testable claims get no digit test at all.
5. **One Benjamini-Hochberg correction across all employee x behaviour tests.** Splitting the
   family by behaviour or by employee would hide how many looks were taken. The tests for one
   employee are not independent (a rounding habit also creates repeats), which BH tolerates in
   practice but does not guarantee; the tests check the clean false-flag count on seeds 17, 2
   and 23 instead of relying on theory.
6. **Fixed-amount categories are excluded before any rate is computed.** About a third of
   per diem lines are $74, which sits inside the $70-$75 window, so leaving them in would make
   the threshold rate meaningless.
7. **Ranking ties are broken by an effect size that is not comparable across behaviours.** The
   list is ordered by number of flags first. The next key is the largest effect among the
   employee's rejected tests, but that effect is in each test's own units (digit MAD, repeat
   share, rate excess), so for employees with the same number of flags but different behaviours
   the order after the flag count is a convenience, not a like-for-like severity score. Use the
   adjusted p-values and dollar exposure to compare them.

## Testing

75 tests, all offline. They cover the Benford constants and bands, the Poisson-binomial against
brute-force enumeration and the binomial, Benjamini-Hochberg against a hand-worked example,
leave-one-out rates on a hand-built ledger, the minimum-n gates, determinism of the seeded Monte
Carlo, repeat-test calibration on clean ledgers, recovery of the planted employees on three seeds, the naive-rule comparison, the CLI, and
headless execution of all three notebooks with their summary JSON compared to the package.

```bash
GITHUB_ACTIONS=true CI=true COLUMNS=80 pytest -q
ruff check . && ruff format --check .
```

Last run: 75 passed.

## Project layout

```text
src/expense_auditor/
  simulate.py       ledger simulator and ground truth
  benford.py        Benford distributions, MAD bands, chi-square, digit extraction
  applicability.py  which categories can be digit-tested
  peer.py           leave-one-out category peer rates and expected counts
  poibin.py         exact Poisson-binomial by dynamic programming
  behaviours.py     threshold, round, repeat and digit tests with minimum-n gates
  fdr.py            Benjamini-Hochberg
  audit.py          one correction, ranking and dollar exposure
  evaluate.py       scoring against ground truth, the naive per-employee rule
  cli.py            expense-auditor audit
notebooks/          three notebooks, outputs cleared
tests/              unit tests, notebook execution, cleared-output check
.github/workflows/ci.yml
```

## License

MIT. See `LICENSE`.
