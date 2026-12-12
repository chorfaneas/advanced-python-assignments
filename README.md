# Advanced Python Programming – Assignments

Coursework for the MSc in *Advanced Informatics and Computing Systems – Software Development and Artificial Intelligence* (track: *Artificial Intelligence and Smart Software Applications*), Department of Informatics, University of Piraeus. Course: **Advanced Programming in Python**.

## Contents
| Folder | Description |
|---|---|
| `mati-wildfire-twitter/` | Final assignment: analysis of Twitter activity about the 2018 Mati wildfire – keyword-based relevance filtering, burst detection with moving averages, author activity and engagement ranking, hourly/weekly patterns, retweet dependency and influential "catalyst" authors. Plots in `plots/`. |
| `challenge-1-longest-increasing-path/` | Longest strictly increasing path in a matrix (DFS with memoisation) and generation of random matrices with an embedded path; answers in `answers_en.pdf`. |
| `challenge-2-rock-paper-scissors/` | Monte Carlo simulation of Rock–Paper–Scissors sequences: expected scores, best sequences, score distributions, sensitivity and balance analysis; report in `report.pdf`. |

## Technologies
Python, pandas, NumPy, Matplotlib, seaborn.

## Installation and running
```bash
pip install -r requirements.txt
cd challenge-1-longest-increasing-path && python challenge_1.py
cd challenge-2-rock-paper-scissors && python challenge_2.py
cd mati-wildfire-twitter && python mati_twitter_analysis.py
```

## Data
The Mati tweets dataset (`mati.csv`) was provided by the course instructor and is not redistributed.
Place it at `mati-wildfire-twitter/data/mati.csv`. The two challenges need no data.
