# Full results

I set each model's alert threshold on normal traffic so that about 1% of it raises a false alarm. "Detection" is the share of attack flows caught at that threshold. A **flow** is a summary of one network conversation.

### E1: Familiar attacks

Random 70/15/15 split, tested on 42,361 attack flows and 214,886 benign flows.

| Model | Detection (1% false alarms) | Detection (0.1% false alarms) | False alerts per day* |
|---|---|---|---|
| Logistic regression | 99.14% | 92.39% | 10,457 |
| Random forest | >99.9% | >99.9% | 10,084 |
| XGBoost | >99.9% | >99.9% | 9,540 |

*At the 1% setting, assuming 1,000,000 benign flows a day.

**This is the optimistic result.** The test attacks come from the same network and the same attack sessions as the training data. Even so, a 1% false-alarm rate means about 10,000 false alerts a day.

Giving the models the destination port made almost no difference, so I left it out.

### E2: Attacks the model has never seen

For each attack family, I removed it from training, retrained the model, and measured how much of the hidden family it caught.

| Hidden family | Flows | Random forest | XGBoost |
|---|---|---|---|
| DDoS | 95,144 | 100% | 100% |
| DoS | 171,634 | 99.9% | 99.6% |
| Botnet | 736 | 96.9% | 91.3% |
| Web attack | 104 | 95.2% | 14.4% |
| Other | 47 | 93.6% | 57.4% |
| Brute force | 6,933 | 57.4% | 8.6% |
| Port scan | 7,810 | 39.8% | 7.7% |
| **Average over families** | | **83.3%** | **54.1%** |

- **E1 could not predict this.** The two models were nearly tied on familiar attacks, but far apart on new ones.
- **DoS and DDoS may look easy because they are similar.** When one is hidden, the model still trains on the other.
- **The average counts every family equally.** Weighted by flow count, XGBoost would score 94.9%, because DoS and DDoS make up most of the attacks and hide the weak spots.

### E3: A different network

I kept the models and thresholds from 2017 and tested them on 1,641,768 flows from a different network, recorded in 2018.

| | Random forest | XGBoost |
|---|---|---|
| **False alarms, 2017** | 1.0% | 1.0% |
| **False alarms, 2018** | **42.9%** | **7.5%** |

| Family caught in 2018 | Flows | Random forest | XGBoost |
|---|---|---|---|
| Brute force | 3,158 | 100% | 100% |
| Botnet | 4,563 | 100% | 97.1% |
| Port scan | 657 | 94.5% | 82.5% |
| DDoS | 40,758 | 86.5% | 23.4% |
| DoS | 49,796 | 14.4% | 23.2% |

- **The threshold did not transfer.** Benign flows scored almost exactly 0 in 2017, so the 1% threshold was tiny. Benign flows in 2018 scored slightly higher, and that was enough to cross it.
- **Random forest's detection is misleading here.** It flags 43% of all benign traffic, so catching many attacks means less.
- **DoS and DDoS were the easiest families in E2 and among the hardest here.** The same family name can cover different tools and different traffic.

### E4: Disguised attacks

I wrote an attack that makes random changes to an attack flow and keeps the ones that lower its score. It only sees the model's score, not how the model works. It follows three rules:

1. It only changes what a sender controls, such as their own packet sizes and timing.
2. It only **increases** values. An attacker can add padding or delay, but removing things could break the attack.
3. Each feature can grow by at most 5%, 10% or 20% of its normal benign range.

Of 2,000 attacks that each model caught, this share got past once disguised:

| Budget | Random forest | XGBoost |
|---|---|---|
| 5% | 0% | 0.10% |
| 10% | 0% | 0.15% |
| 20% | 0% | 1.35% |

**This does not prove the models are safe.** It shows that this simple attack mostly fails. A likely reason is that both models rely heavily on the server's replies, which the attacker can't change.

### E5: Training on disguised attacks

I added 20,000 disguised attacks to XGBoost's training data, retrained it, and repeated the tests.

| XGBoost | Before | After |
|---|---|---|
| Familiar attacks caught | >99.9% | >99.9% |
| False alarms | 0.95% | 1.00% |
| Disguised attacks that got past (10% budget) | 0.15% | 0% |
| Never-seen attacks caught (average) | 54.1% | 58.8% |
| Never-seen attacks caught (average without "Other") | 53.6% | 53.7% |

**It did not really help with new attacks.** The average rose, but almost all of that came from "Other", a family with only 47 flows. Port scans went from 7.7% to 8.6%, and brute force stayed at 8.6%. Resisting disguises and catching new attacks look like two different problems.

### What the models rely on

I used SHAP, which measures how much each feature pushed a flow's score toward "attack" or "benign".

![Most important features for XGBoost](reports/figures/importance_xgb.png)

Both models rely most on how much the size of the server's reply packets varies (`Bwd Packet Length Std`).

## How my results compare

Zaro (2026) asked a similar question on the same corrected 2017 data, also at a 1% false-alarm rate. I ran my own E2 before comparing. The paper has no "Other" family, so I left it out of my averages here.

| Never-seen attacks caught | Random forest (mine) | Random forest (paper) | XGBoost (mine) | XGBoost (paper) |
|---|---|---|---|---|
| Port scan | 39.8% | 48.1% | 7.7% | 9.7% |
| Brute force | 57.4% | 57.3% | 8.6% | 4.2% |
| Botnet | 96.9% | 94.0% | 91.3% | 20.6% |
| **Average of six families** | **81.5%** | **76.2%** | **53.6%** | **40.2%** |

- **The pattern matches.** Random forest handles new attacks better than XGBoost, and both struggle with port scans and brute force.
- **The biggest gap is XGBoost on botnets.** The paper averaged five runs and its botnet result varied a lot between them. I ran each test once, so my 91.3% could be a lucky run.
- **The paper also found that resisting disguised attacks doesn't mean catching new ones.** My E4 and E5 results point the same way.

## Data

I used the **corrected** versions of CIC-IDS2017 and CSE-CIC-IDS2018 by Liu et al. (2022), who found and fixed errors in the original datasets.

- **2017 (training and testing):** 2,099,976 flows became 1,714,975 after removing duplicates and 5 rows with invalid values. I removed duplicates before splitting, so identical flows can't appear in both training and test.
- **2018 (E3 only):** I took a random 5% of each day, up to 200,000 flows per day. That gave 2,000,000 flows, or 1,641,768 after cleaning.
- **"Attempted" attacks count as benign**, as the dataset authors recommend when in doubt. These flows were part of an attack but showed no malicious behavior.
- **No IP addresses, source ports or timestamps.** Otherwise the model could memorize which machines attacked, instead of what attacks look like.

The data is not included in this repo.

## References

- L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen. [Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018](https://ieeexplore.ieee.org/abstract/document/9947235). IEEE CNS, 2022.
- A. Zaro. [Adversarial Robustness Is Not Zero-Day Generalization: A Controlled Evaluation of Flow-Based Intrusion Detectors on Corrected CIC-IDS2017](https://arxiv.org/abs/2611.00713). arXiv, 2026.
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP, 2018. (the original dataset)