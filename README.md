# SynthShield

Detects mule-account rings and synthetic identities among new Nigerian fintech accounts, while keeping false alarms on honest customers low.

![A suspected ring in the dashboard](docs/ring.jpg)

**All data in this project is synthetic.** The results show how the method behaves in simulated worlds. They are not a forecast of performance at a real fintech.

## The problem

Fraud rings buy or borrow BVNs and NINs, open accounts in those names, and test one "probe" account. If it cashes out safely, they open many more within days. Victims' money lands in these accounts and leaves for crypto or a collector account, often within the hour.

Each account can look ordinary on its own. The ring shows up in what the accounts share: devices, contact details, payers, destinations and timing.

The opposite mistake matters just as much. Many honest Nigerians share a phone, live in a hostel, sign up through an agent, spell their name two ways, or use an email a spouse created. A careless system locks them out.

## Results

Every model is tested on accounts that opened **after** training ended, and on rings it has never seen. Each one gets the same budget: challenge about 0.5% of honest users.

Average over six independently generated worlds (± standard deviation):

| | PR-AUC | Fraud caught | Flags that are correct | Synthetic identities caught |
|---|---|---|---|---|
| Single-account rules | 0.34 ± 0.04 | 26% | 61% | 0% |
| ML without graph | 0.78 ± 0.02 | 69% | 75% | 42% |
| **SynthShield (ML + graph)** | **0.87 ± 0.02** | **82%** | **76%** | **63%** |

The graph version beat the same model without graph features in all six worlds.

The dashboard shows one further world (seed 42), which is harder than average: PR-AUC is 0.21 for rules, 0.76 without the graph and 0.81 with it. In that world, all 11 rings that could be tracked from launch were caught, typically 3 days after the probe account opened.

### On data someone else made

I wrote both the fraud and the detector above, so I also ran the method, untuned, on [NSMMF-250K](https://www.kaggle.com/datasets/elenwai/nsmmf-synthetic-fraud-dataset): Nigerian mobile-money data simulated by another author.

**The method did not transfer well.** Finding that dataset's 40 mule wallets among 14,996:

| | PR-AUC |
|---|---|
| Just counting how many people sent money | **0.27** |
| Trees + graph (SynthShield) | 0.21 |
| Trees, no graph | 0.16 |
| Graph neural network | 0.13 |

Its mules work alone. Only 8% sit in a linked group, and they hold money for days instead of cashing out quickly, so the signals SynthShield relies on are mostly missing. The graph's edge over plain trees is within the margin of error (95% interval −0.005 to 0.122).

On the same data, scoring single transactions, adding account history and graph features raised PR-AUC from 0.40 to 0.42. Mule transfers caught rose from 24% to 66%, but that figure is not proof of detection: 61 of the 62 went to wallets the model had already seen as mules in training.

**What I take from this:** SynthShield is a detector of *coordinated* fraud. Lone mules need a different approach.

### Ideas that did not work

- **A graph neural network.** It scored below the trees on PR-AUC in all six worlds (0.84 against 0.87). Blending the two added less than 0.01. The simpler model stays.
- **A textbook correction for late fraud reports.** It did worse than doing nothing (0.84 against 0.85).

### When labels are late and models get old

Real fraud reports arrive weeks later, and some never come. In this test only 58% of fraud had been reported by training day.

| Training labels | PR-AUC |
|---|---|
| Perfect (impossible in practice) | 0.88 |
| Whatever has been reported so far | 0.85 |
| Same, leaving out the newest month | 0.86 |

| Days since the model was trained | PR-AUC on the newest month |
|---|---|
| 0 | 0.84 |
| 30 | 0.84 |
| 60 | 0.83 |
| 90 | 0.81 |

Monthly retraining looks sufficient here, though these figures vary a lot between worlds (about ± 0.08).

### Effect of realistic fraud rates

About 2% of simulated accounts are fraudulent, which is more than a real fintech should expect. If 0.3% of new accounts were fraudulent, about 31% of light-check flags and 65% of holds would be correct in the seed 42 world. This is why the wider tier only triggers a light check.

### Who gets challenged by mistake

Share of honest users challenged, pooled over six worlds (60,048 honest users):

| Honest group | Rules | SynthShield |
|---|---|---|
| Everyone | 0.35% | 0.51% |
| BVN name written differently | 0.95% | 0.78% |
| Signed up through an agent | 0.72% | 0.10% |
| Living outside home state | 0.35% | 0.50% |
| Email from another culture | 0.34% | 0.93% |
| P2P crypto traders | 29.1% | 2.7% |
| Northern / Yoruba / Igbo / South-south names | 0.35 / 0.28 / 0.37 / 0.49% | 0.46 / 0.52 / 0.52 / 0.58% |

Two groups need watching. P2P traders behave much like mules. People whose email carries a name from another culture are challenged more than average; that is 11 people out of 1,179, so the size of the gap is uncertain, but it points the wrong way.

## Design choices worth explaining

**Cultural mismatch is measured, not used.** A northern name with an Igbo or Yoruba email is a pattern fraud teams report, but it also describes many honest people. Adding it, along with home-state mismatch and age, raised PR-AUC by about 0.01 and raised false alarms for people living outside their home state from 0.50% to 0.87%. The model checks instead whether the email resembles the holder's *own* name.

**Sharing is judged by who shares.** Families share addresses, phones and next of kin, usually with one surname. Fabricated identities share them between strangers. Adding shared contact details with this check raised synthetic identities caught from 51% to 63%, and helped in all six worlds. The model compares surnames between linked accounts and ignores where they come from.

**People decide, not the model.** A light check or hold opens a case. One analyst proposes an outcome and a different one approves it. Customers can appeal, and the original deciders cannot handle the appeal.

## How it works

```
generate.py ──► features.py + graph.py ──► model.py ──► evaluate.py, report.py
 accounts,        identity, behaviour,       LightGBM       metrics, fairness, validation report
 logins,          entity graph                  │
 transactions                                   ├──► explain.py ──► service.py ──► api.py
                                                │                                    │
                  studies: gnn.py               └──► dashboard/app.py ◄── cases.py + audit.py
                  label_study.py, external.py
```

- **Data.** 45,000 honest accounts, 110 rings and 130 synthetic-identity groups over 270 days, with about 2 million transactions. Honest look-alikes are included on purpose: families, hostels, agents, offices onboarding staff together, P2P traders, and people who pass on one lump sum.
- **2026 rules.** The simulated year includes the CBN's temporary BVN watchlist (May) and one-device rule with a ₦20,000 first-day cap (July). Rings adapt: phone farms become rarer, and new accounts wait out the cap.
- **Graph.** Rare links count for more, and anything shared by too many accounts is ignored. A shared device or phone number can join two accounts; weaker links need a second one. Each account also receives the weighted average behaviour of its neighbours.
- **Name matching.** "Muhammad Sani" and "SANI MOHAMMED" score 100%, because the matcher ignores word order and knows common spelling variants.
- **Explanations.** Exact TreeSHAP values are turned into sentences. A sentence appears only if the signal raised the score and the statement is true for that account.
- **Decision log.** Every decision is recorded in a chain of hashes, so later edits are detectable. Names and contact details are left out.

| Tier | Honest-user budget | What happens |
|---|---|---|
| Monitor | 2% | Silent re-scoring; the customer sees nothing |
| Light check | 0.5% | One selfie, or a 4-hour delay on risky transfers only |
| Hold | 0.1% | Transfers held up to 24 hours while analysts review |

Governance documents: [model card](docs/MODEL_CARD.md), [validation report](docs/VALIDATION_REPORT.md) and [impact assessment](docs/IMPACT_ASSESSMENT.md).

## Run it

Needs Python 3.10 or later (tested on 3.12).

```bash
pip install -r requirements.txt
python run.py
```

The first run generates the data and trains the models, which takes a minute or two. It then starts:

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

| Command | What it does | Time on a 16-thread laptop |
|---|---|---|
| `python run.py pipeline` | Regenerate data, retrain and re-evaluate | 1–2 minutes |
| `python run.py test` | Run the tests | under a minute |
| `python run.py robustness` | Six fresh worlds, neural network and label studies | about 12 minutes |
| `python run.py external` | The outside Nigerian test | about 8 minutes |

For the outside test, download `nsmmf_full.csv` (69 MB, public domain) from the Kaggle page above into `data/external/nsmmf/`. Saved results for both studies are already in `reports/`.

### API

| Endpoint | Purpose |
|---|---|
| `POST /score` | Score a new applicant |
| `GET /score/{account_id}` | Score an account already in the demo data |
| `GET /cases`, `POST /cases/{id}/propose`, `POST /cases/{id}/review` | Work the review queue |
| `POST /appeals` | Contest a decision by quoting its `decision_id` |
| `GET /audit/verify` | Check the decision log for tampering |

The API uses the same feature code as training, limited to the applicant's neighbourhood in the graph. A test checks that both give the same score.

## Sources

| | Public figure | Simulated |
|---|---|---|
| Average loss per fraud case | ₦383,000 (₦25.85bn over 67,518 cases, NIBSS 2025) | ₦337,000 |
| Lagos share of fraud | 63% (NIBSS 2025) | 64% |

- NIBSS figures, from press coverage: [Legit.ng](https://www.legit.ng/business-economy/industry/1693827-n2585bn-2025-nibss-reveals-biggest-fraud-technique-nigerian-banks), [The Guardian Nigeria](https://guardian.ng/?p=2769916), [AllAfrica](https://allafrica.com/stories/202601270398.html)
- Identity selling: [Nairametrics on an EFCC investigation](https://nairametrics.com/2025/07/25/efcc-discloses-12000-youths-selling-bvns-nins-to-fintechs-for-n5000-in-nigeria)
- 2026 rules, from press coverage and not checked against the circulars: [BusinessDay on the BVN watchlist](https://businessday.ng/news/article/cbn-tightens-bvn-rules-with-fraud-watchlist-phone-number-limits/), [Legit.ng on device rules](https://www.legit.ng/business-economy/money/1710605-8-cbn-rules-bvn-mobile-app-payments-starting-july-1/)
- Automated anti-money-laundering standards: [Tope Adebayo LP on Legal 500](https://www.legal500.com/intelligence/nigeria/government-public-sector/beyond-delisting-the-cbn%E2%80%99s-automated-aml-standards-and-nigeria%E2%80%99s-shift-to-continuous-compliance)

Everything else, including ring sizes, cash-out speed, how often people share contact details, report delays and churn costs, is my assumption.

## Limitations

- **It finds coordinated fraud, not lone mules.** The outside test shows this clearly.
- **The gains from shared contact details depend on my assumptions** about how often families and fraudsters share them.
- **Repeated scoring adds up.** Re-scoring every 3 days for 60 days challenged 3.0% of honest users at least once, not 0.5%.
- **Only new accounts are covered.** Older accounts bought by a ring are out of scope.
- **The validation is not independent.** I built the model and I checked it.
- **The review queue and API have no login.** Analyst names are taken on trust.
