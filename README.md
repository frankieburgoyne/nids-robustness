# nids-robustness

A machine learning network intrusion detector, built to answer one question: **where does it break?**

On familiar attacks, my best models catch over 99.9%. When I hide one type of attack from training, XGBoost catches only 54% of it on average, and just 8% of port scans.

![Share of each hidden attack family caught](reports/figures/e2_loao.png)

## Why I built this

Many student projects train a model on the CIC-IDS2017 dataset and report about 99% accuracy. That number hides the questions a security team would ask:

1. Does it catch an attack type it has **never seen**?
2. Can an attacker **disguise** their traffic to get past it?
3. Does it work on a **different network**?

This project tests each one. The first is done, and the other two are in progress.

## Results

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

### What the models rely on

I used SHAP, which measures how much each feature pushed a flow's score toward "attack" or "benign".

![Most important features for XGBoost](reports/figures/importance_xgb.png)

Both models rely most on how much the size of the server's reply packets varies (`Bwd Packet Length Std`).

### In progress

- **E4:** can an attacker get past the detector by padding or delaying their traffic?
- **E5:** does training on disguised attacks help, and does it also help with new attacks?
- **E3:** does a model trained on the 2017 network work on the 2018 one?

## The tool

`nids scan` reads a CSV of flows, scores each one, and gives the top three reasons for every alert.

```bash
nids scan data/sample_flows.csv --model-dir models --model xgb --out data/alerts.csv
```

Example alert:

| score | verdict | reason_1 | reason_2 | reason_3 |
|---|---|---|---|---|
| 0.999999 | attack | Bwd Packet Length Std (+9.94) | Bwd Init Win Bytes (+1.79) | Fwd Packet Length Max (+0.934) |

The input needs the same feature columns as the dataset below. If any are missing, the tool names them and stops.

## Data

I used the **corrected** version of CIC-IDS2017 by Liu et al. (2022), who found and fixed errors in the original dataset.

- **Cleaning:** 2,099,976 flows became 1,714,975 after removing duplicates and 5 rows with invalid values. I removed duplicates before splitting, so identical flows can't appear in both training and test.
- **"Attempted" attacks count as benign**, as the dataset authors recommend when in doubt. These flows were part of an attack but showed no malicious behavior.
- **No IP addresses, source ports or timestamps.** Otherwise the model could memorize which machines attacked, instead of what attacks look like.

The data is not included in this repo.

## Run it yourself

You need Python 3.12 or newer. I built this on a laptop with 16 GB of RAM and no GPU.

**1. Install**

```bash
git clone https://github.com/frankieburgoyne/nids-robustness.git
cd nids-robustness
python -m venv .venv
source .venv/Scripts/activate    # Windows (Git Bash)
# source .venv/bin/activate      # Mac or Linux
python -m pip install -r requirements.txt
python -m pip install -e .
```

**2. Run the tests** (no dataset needed)

```bash
python -m pytest
```

**3. Get the data.** Download [CICIDS2017_improved.zip](https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip) (328 MB) and unzip its five CSV files into `data/raw/cicids2017/`. Then run:

```bash
python scripts/build_2017.py
```

**4. Train the models and run the experiments**

```bash
python scripts/run_e1.py            # trains and saves the models
python scripts/run_e2.py            # hidden attack families
python scripts/run_importance.py    # SHAP charts
```

**5. Try the tool**

```bash
python scripts/make_sample.py
nids scan data/sample_flows.csv --model-dir models --model xgb --out data/alerts.csv
```

## Limitations

- **One lab network.** The results so far come from a single simulated network over five days. Real traffic is messier.
- **Small families.** Web attack (104 flows) and Other (47 flows) are too small for precise percentages.
- **Related flows can be split up.** I removed exact duplicates, but similar flows from one attack can still land in both training and test, which makes E1 look better.
- **SHAP explains the model, not the attack.** It shows what the model used, which could be a shortcut in the data.
- **Not real-time.** It reads flow records from a file, not live traffic, and it doesn't block anything.

## References

- L. Liu, G. Engelen, T. Lynar, D. Essam, W. Joosen. [Error Prevalence in NIDS datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018](https://ieeexplore.ieee.org/abstract/document/9947235). IEEE CNS, 2022.
- I. Sharafaldin, A. H. Lashkari, A. A. Ghorbani. Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization. ICISSP, 2018. (the original dataset)