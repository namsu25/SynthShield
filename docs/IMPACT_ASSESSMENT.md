# Data protection impact assessment (draft template)

This is a starting point written by a student project, not legal advice. A real deployment needs a data protection officer and a lawyer. It is framed around the Nigeria Data Protection Act 2023, whose Section 37 is reported to give people rights over decisions made solely by automated means.

| Question | Answer for this design |
|---|---|
| What is decided? | Whether to watch an account, ask for a light check, or delay transfers for up to 24 hours |
| Is it fully automated? | Silent monitoring, light checks and the first hold are automatic. Confirming fraud or clearing an account needs two people |
| What data is used? | Identity-check results, account activity, and devices, addresses, phone numbers and next of kin shared between accounts |
| Whose data? | Customers, and also their **next of kin**, who never signed up. They need their own notice and a lawful basis |
| What is left out on purpose? | Age, name origin, cultural mismatch and home-state mismatch |
| What is logged? | Account number, score, tier, action and input names. No customer names, emails or contact details |

## Main risks

| Risk | Who is hurt | What the design does | What remains |
|---|---|---|---|
| Honest user's transfers delayed | Customers, most of all P2P traders | 24-hour limit, two-person review, appeals | A delayed transfer can still cause real harm |
| Guilt by association | Families, hostel residents, agents' customers | Shared address or next of kin never links accounts alone; large groups are ignored | Relatives of a fraudster may still score higher |
| Unequal treatment | Any cultural group | Sensitive inputs excluded; false alarms tracked by group | Only tested on simulated people |
| Surveillance creep | All customers | Only accounts up to 60 days old are linked | Needs a retention policy, which this demo lacks |

## Before any real use

- Hash contact details before they reach the scoring service.
- Set how long links, logs and cases are kept.
- Tell customers and their next of kin what is used and why.
- Have someone independent validate the model.
- Add login and access control to the review queue.
