# Literature

References used by `paper/paper.tex` are listed here with their citation keys in brackets. The energy-model sources support the model description; the following section records the dataset, forecaster and framework used by the pipeline. Split conformal prediction is described in the paper without a citation.

## Energy model and base-station sleep control

The model in `src/analysis/energy_model.py` is a simplified combination of literature-derived parameters and project assumptions. It is not a full implementation of any one cited model, and its energy outputs are estimates rather than measurements from the Milan dataset.

| Source | Contribution to this project |
|---|---|
| Auer et al., EARTH project, Deliverable D2.3 (2011), Table 8, macro row [`earth2011d23`] | Source of the linear power-model form and the parameters `P_max = 20 W` and `dp = 4.7`. The EARTH values `P0 = 130 W` and `P_sleep = 75 W` are used only as a sensitivity variant in `energy_eval.py`. |
| López-Pérez, De Domenico, Piovesan, Xinli, Bao, Qitao, Debbah, *A Survey on 5G Radio Access Network Energy Efficiency: Massive MIMO, Lean Carrier Design, Sleep Modes, and Machine Learning*, *IEEE Communications Surveys & Tutorials*, vol. 24, no. 1, pp. 653–697, 2022. doi:[10.1109/COMST.2022.3142532](https://doi.org/10.1109/COMST.2022.3142532) [`lopez2022survey`] | Background for the linear model, sleep modes and carrier shutdown. The survey describes different models for massive MIMO; the project does not implement those models. |
| Golard, Agram, Rottenberg, Quitin, Bol, Louveaux, *A Parametric Power Model of Multi-Band Sub-6 GHz Cellular Base Stations Using On-Site Measurements*, IEEE, 2024 ([paper](https://research.dial.uclouvain.be/bitstreams/c130d27d-3d3a-45a9-8324-289262692533/download)) [`golard2024power`] | Source used to derive the baseline fixed-power and sleep-power ratios. These ratios are combined with the EARTH parameters to set `P0 = 80 W` and `P_sleep = 40 W` in the project model. The paper's complete measured model is not implemented. |
| Wu, Chen, Zhou, Chen, Zhang, *Deep Reinforcement Learning with Spatio-temporal Traffic Forecasting for Data-Driven Base Station Sleep Control*, arXiv:2101.08391, 2021 ([arXiv](https://arxiv.org/abs/2101.08391)) [`wu2021deepbsc`] | Related work for the general inclusion of energy, service-quality and switching costs in a base-station sleep-control problem. It is not the source of the power parameters used here. |

The project makes additional simplifying assumptions. Capacity is proportional to the number of active units, and a cell's full capacity is estimated from its maximum activity on the calibration split (the default `cap_q = 1`). The default wake-up cost assumes one minute at full power; this is a modelling choice, since the cited sources do not provide a wake-up energy value in Wh for this setup.

Energy results should therefore be interpreted as model-based comparisons between policies, not as measured network consumption. The sensitivity analysis in `src/analysis/energy_eval.py` tests how some results change when selected model assumptions are varied.

## Data, forecaster and framework used by the pipeline

These sources are cited in the paper for what the pipeline uses, not to support claims. Their contents were not checked in the way the table above was.

| Source [bib key] | Used for | Where in the code / paper |
|---|---|---|
| Barlacchi et al., *A multi-source dataset of urban life in the city of Milan and the Province of Trentino*, Scientific Data 2, 150055, 2015 [`barlacchi2015milan`] | Milan grid of November 2013 (2500 cells, 10-min steps; activity = SMS + calls + Internet, arbitrary units) | `datasets/MILAN`; paper Sect. III-A (System Model, Data) |
| Shao, Zhang, Wang, Wei, Xu, *Spatial-Temporal Identity: A Simple yet Effective Baseline for Multivariate Time Series Forecasting*, ACM CIKM 2022 [`shao2022stid`] | Point forecaster (STID), 10-seed ensemble | `src/training/train_STID.py`; paper Sect. IV-A |
| BasicTS framework [`liang2024basicts`]; reference still to be fixed in the paper (`\todo`: Shao et al., *Exploring Progress in Multivariate Time Series Forecasting: Comprehensive Benchmarking and Heterogeneity Analysis*, IEEE TKDE 2024) | Training and evaluation of STID; normalised MAE cross-checked against ours | `analyse_result.py` (cross-check in `analysis_checks.csv`); paper Sect. IV-A, V |
