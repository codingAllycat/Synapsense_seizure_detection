## Sanity check vs README (train OOF @ 0.59)
TC TPR 0.636 (138/217), FA alarmed 0.236 (2527/10706), NDA alarmed 0.043, WISDM alarmed 0.111

## 1a. FA recordings alarmed
2527 of 10706 FA recordings alarmed, from 70 of 98 people with FA recordings
| group | fa_recs | fa_alarmed | share_of_all_alarmed | cum_share | rate |
|---|---|---|---|---|---|
| osdb_39 | 6467 | 959 | 0.38 | 0.38 | 0.148 |
| osdb_697 | 400 | 294 | 0.116 | 0.496 | 0.735 |
| osdb_1246 | 268 | 119 | 0.047 | 0.543 | 0.444 |
| osdb_577 | 237 | 107 | 0.042 | 0.585 | 0.451 |
| osdb_310 | 186 | 101 | 0.04 | 0.625 | 0.543 |
| osdb_831 | 379 | 91 | 0.036 | 0.661 | 0.24 |
| osdb_1422 | 443 | 78 | 0.031 | 0.692 | 0.176 |
| osdb_359 | 131 | 70 | 0.028 | 0.72 | 0.534 |
| osdb_837 | 258 | 55 | 0.022 | 0.742 | 0.213 |
| osdb_1643 | 144 | 54 | 0.021 | 0.763 | 0.375 |
| osdb_1626 | 200 | 46 | 0.018 | 0.781 | 0.23 |
| osdb_146 | 48 | 45 | 0.018 | 0.799 | 0.938 |
share of alarmed FA recordings from top-k people: {1: np.float64(0.38), 3: np.float64(0.543), 5: np.float64(0.625), 10: np.float64(0.763)}

FA share alarmed per person (people with >= 5 FA recordings): median 0.333

Top 20 alarmed FA recordings by max p:
| seq | group | event_id | max_p | n_on | n_win | first_on |
|---|---|---|---|---|---|---|
| false_alarm_8922 | osdb_94 | 8922 | 0.926 | 7 | 27 | -33 |
| false_alarm_8923 | osdb_94 | 8923 | 0.926 | 7 | 28 | -26 |
| false_alarm_152133 | osdb_837 | 152133 | 0.912 | 16 | 34 | -47 |
| false_alarm_350184 | osdb_837 | 350184 | 0.909 | 8 | 35 | -76 |
| false_alarm_1337917 | osdb_1176 | 1337917 | 0.9 | 7 | 46 | -98 |
| false_alarm_27811 | osdb_310 | 27811 | 0.89 | 7 | 22 | -62 |
| false_alarm_43494 | osdb_359 | 43494 | 0.888 | 7 | 33 | 8 |
| false_alarm_84111 | osdb_697 | 84111 | 0.882 | 12 | 91 | -108 |
| false_alarm_84110 | osdb_697 | 84110 | 0.882 | 12 | 77 | -178 |
| false_alarm_1317024 | osdb_1246 | 1317024 | 0.878 | 4 | 33 | -2 |
| false_alarm_1302744 | osdb_1246 | 1302744 | 0.877 | 2 | 33 | -3 |
| false_alarm_7480 | osdb_59 | 7480 | 0.877 | 5 | 7 | -32 |
| false_alarm_7475 | osdb_59 | 7475 | 0.877 | 9 | 19 | -3 |
| false_alarm_1355458 | osdb_1176 | 1355458 | 0.876 | 4 | 29 | 63 |
| false_alarm_84354 | osdb_697 | 84354 | 0.874 | 7 | 77 | -2 |
| false_alarm_337280 | osdb_983 | 337280 | 0.873 | 9 | 71 | -123 |
| false_alarm_337279 | osdb_983 | 337279 | 0.873 | 9 | 106 | -8 |
| false_alarm_337282 | osdb_983 | 337282 | 0.873 | 7 | 78 | -182 |
| false_alarm_6983 | osdb_53 | 6983 | 0.872 | 8 | 57 | -125 |
| false_alarm_82667 | osdb_697 | 82667 | 0.871 | 2 | 67 | -10 |

max p of alarmed FA recordings: quantiles {0.0: 0.593, 0.25: 0.654, 0.5: 0.693, 0.75: 0.748, 1.0: 0.926}
alarm duration (windows on, 5 s step) of alarmed FA recordings: median 2.0  | share with only 1 on-window 0.413

## 1b. TC events caught vs missed (per person)
| group | tc_events | caught | missed | tpr |
|---|---|---|---|---|
| osdb_1643 | 128 | 96 | 32 | 0.75 |
| osdb_39 | 57 | 21 | 36 | 0.368 |
| osdb_1422 | 5 | 0 | 5 | 0 |
| osdb_1246 | 5 | 3 | 2 | 0.6 |
| osdb_83 | 3 | 3 | 0 | 1 |
| osdb_8 | 3 | 3 | 0 | 1 |
| osdb_481 | 2 | 2 | 0 | 1 |
| osdb_1100 | 2 | 2 | 0 | 1 |
| osdb_421 | 2 | 2 | 0 | 1 |
| osdb_487 | 2 | 1 | 1 | 0.5 |
| osdb_1110 | 1 | 0 | 1 | 0 |
| osdb_1652 | 1 | 1 | 0 | 1 |
| osdb_157 | 1 | 0 | 1 | 0 |
| osdb_1482 | 1 | 1 | 0 | 1 |
| osdb_1134 | 1 | 1 | 0 | 1 |
| osdb_1640 | 1 | 1 | 0 | 1 |
| osdb_483 | 1 | 0 | 1 | 0 |
| osdb_693 | 1 | 1 | 0 | 1 |
total 217 TC events, caught 138, missed 79; per-person mean TPR 0.679
excluding osdb_1643: 89 TC events, TPR 0.472

max p inside seizureTimes: caught median 0.799 | missed median 0.591
missed events: max p inside seizureTimes quantiles {0.0: 0.379, 0.25: 0.563, 0.5: 0.591, 0.75: 0.639, 1.0: 0.733}
missed events with max p >= 0.59 somewhere inside (but < 5 s in a row): 41
missed events that alarmed OUTSIDE seizureTimes (before/after): 3
seizureTimes duration (s, from labelled window centres): caught median 121.0 | missed median 106.0
missed durations: [1, 15, 15, 15, 20, 30, 40, 40, 45, 45, 45, 50, 60, 60, 67, 70, 75, 75, 75, 77, 80, 80, 80, 82, 84, 85, 85, 90, 90, 95, 95, 95, 95, 100, 100, 100, 100, 101, 105, 106, 109, 110, 111, 118, 119, 119, 120, 120, 125, 127, 129, 129, 130, 135, 135, 139, 140, 145, 154, 159, 161, 161, 161, 165, 174, 175, 190, 215, 225, 225, 230, 230, 250, 250, 256, 270, 270, 285, 299]
caught durations: [30, 40, 40, 40, 43, 57, 60, 60, 64, 65, 65, 65, 65, 65, 70, 70, 70, 70, 75, 75, 80, 80, 80, 80, 85, 85, 85, 85, 89, 89, 90, 90, 90, 94, 94, 94, 96, 99, 99, 99, 100, 100, 100, 100, 100, 105, 105, 105, 106, 109, 109, 109, 110, 110, 112, 112, 114, 114, 114, 114, 115, 115, 117, 119, 120, 120, 120, 120, 120, 122, 122, 124, 125, 125, 125, 129, 134, 139, 140, 140, 140, 144, 144, 150, 152, 159, 160, 161, 161, 161, 161, 161, 161, 161, 170, 172, 185, 194, 195, 197, 200, 200, 202, 204, 209, 218, 221, 224, 226, 227, 229, 229, 230, 230, 234, 234, 239, 239, 244, 250, 254, 259, 265, 281, 284, 289, 299, 326, 346, 354, 355, 360, 369, 410, 415, 432, 480, 580]

## 1c. Where in seizureTimes the caught TC alarms start
latency first alarm inside seizureTimes (s from seizure start): quantiles {0.0: 0.0, 0.1: 3.0, 0.25: 17.0, 0.5: 33.5, 0.75: 60.8, 0.9: 87.7, 1.0: 227.0}
as fraction of seizure duration: quantiles {0.0: 0.0, 0.25: 0.11, 0.5: 0.27, 0.75: 0.44, 1.0: 0.91}
caught events whose alarm was already on before seizureTimes start: 6 / 138
note: the alarm needs p >= thr for 5 s, so the minimum latency is ~5 s after p first crosses.
latency per person (median s, n):
| group | median | size |
|---|---|---|
| osdb_1100 | 37 | 2 |
| osdb_1134 | 3 | 1 |
| osdb_1246 | 31 | 3 |
| osdb_1482 | 0 | 1 |
| osdb_1640 | 3 | 1 |
| osdb_1643 | 42 | 96 |
| osdb_1652 | 20 | 1 |
| osdb_39 | 34 | 21 |
| osdb_421 | 20.5 | 2 |
| osdb_481 | 12.5 | 2 |
| osdb_487 | 41 | 1 |
| osdb_693 | 13 | 1 |
| osdb_8 | 7 | 3 |
| osdb_83 | 4 | 3 |