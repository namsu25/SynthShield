# Model card: SynthShield

**What it does.** Scores accounts up to 60 days old for the risk of being a mule or a synthetic identity, and gives reasons and a suggested action.

**What it is.** Five LightGBM models averaged, with logistic calibration. Inputs cover identity checks, account behaviour and links to other accounts. A graph neural network was tested as a challenger and lost, so it is not used for decisions.

**Trained on.** Synthetic data only, written by the project author. Do not use it on real customers.

**Intended use.** Portfolio demonstration, teaching and interviews.

**Not for.** Credit decisions, automatic account closure, reporting a person to the authorities, or any decision made without human review.

**Never used as an input.** Age, name origin, a mismatch between name origin and email origin, or living outside one's home state. They are kept only to measure fairness. Surnames are compared between linked accounts to see whether they match; their origin is ignored.

**Known weak spots.** Honest P2P crypto traders are challenged more often than others. Fraud that involves no links and no fast cash-out is hard to see. See the [validation report](VALIDATION_REPORT.md) and the README for figures.

**Human oversight.** Light checks and holds open a case. Two different analysts must agree to close it. Customers can appeal, and the original deciders cannot handle the appeal.

**Keeping it healthy.** Re-run the pipeline to retrain. Watch the input-shift table in the validation report, and the README's results on model age.
