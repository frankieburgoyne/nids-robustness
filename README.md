# nids-robustness

A machine learning tool that flags attacks in network traffic, built to answer one question: **where does it break?**

| Test | Random forest | XGBoost |
|---|---|---|
| Familiar attacks caught | over 99.9% | over 99.9% |
| Attack types it never trained on (average caught) | 83% | 54% |
| False alarms on a different network (target: 1%) | **43%** | **7.5%** |
| Caught attacks that got past when disguised (at most) | 0% | 1.4% |

**The takeaway:** a near-perfect score on familiar traffic said almost nothing about new attacks or a new network.

I also trained XGBoost on disguised attacks. That stopped the few that got past at a 10% budget, but did little for attack types it had never seen.

See [RESULTS.md](RESULTS.md) for every experiment, the method, and how this compares to a 2026 paper.

![Share of each hidden attack family caught](reports/figures/e2_loao.png)

## The tool

It scores each network flow (a summary of one conversation) and gives the top three reasons for every alert. Use it from the command line or in a browser.

![Dashboard showing 178 alerts from 1,000 flows](reports/figures/dashboard.png)

## Run it

You need Python 3.12 or newer.

```bash
git clone https://github.com/frankieburgoyne/nids-robustness.git
cd nids-robustness
python -m venv .venv
source .venv/Scripts/activate    # Mac or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pytest                 # no dataset needed
```

The data isn't included. Download [CICIDS2017_improved.zip](https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CICIDS2017_improved.zip) (328 MB), unzip its five CSV files into `data/raw/cicids2017/`, then:

```bash
python scripts/build_2017.py     # prepare the data
python scripts/run_e1.py         # train the models
python scripts/make_sample.py    # save 1,000 flows to try
nids scan data/sample_flows.csv --out data/alerts.csv
streamlit run app/dashboard.py   # the same thing in a browser
```

The other experiments are in `scripts/`. The different-network test (`build_2018.py`, then `run_e3.py`) also needs the [2018 data](https://intrusion-detection.distrinet-research.be/CNS2022/Datasets/CSECICIDS2018_improved.zip) (9.7 GB), left zipped in `data/raw/`.

## Limitations

- Both datasets come from simulated lab networks. Real traffic is messier.
- I ran each test once, so small differences may be luck.
- The disguise attack is simple. A smarter attacker would do better.

Data: corrected CIC-IDS2017 and CSE-CIC-IDS2018 by [Liu et al. (2022)](https://ieeexplore.ieee.org/abstract/document/9947235).