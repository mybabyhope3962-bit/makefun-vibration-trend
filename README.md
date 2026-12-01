# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mybabyhope3962-bit/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/mybabyhope3962-bit/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

An entry for make.fun's **Vibration Trend Classification and Onset Estimation** bounty, https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.

`main.py` (Python 3.13, standard library only) reads a JSON line with
`timestamps` and `values` arrays from each `.in` file in `MAKEFUN_INPUT_DIR`
and writes `{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR`. Labels: `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, `insufficient_data`.

How it works: robust statistics in log space (median / MAD). Inactive floor
readings are excluded with a two-stage low-cluster detector before the
insufficient-data rules A/B are applied; isolated glitches are removed only
when both neighbours agree, so genuine step and spike edges survive. Change
detection uses time-window medians with a persistence requirement, the shape
is classified by peak versus end-level recovery, and onsets are re-searched
at 13% of the total log gain for gradual rises. Tail-only unconfirmed rises
follow rule C. Every public example passes, and a 30,000-point case finishes
in well under the 1.2 s cap.
