# Listener-Declared Context in Spotify's Personalized Recommendations

**INT3501 Service Science, final project, Group 3**
University of Engineering and Technology, VNU Hanoi. Supervisor: Dr. Nguyen Thi Cam Van.

| Member | Student ID | Class |
|---|---|---|
| Nguyen Quoc Huy | 23020082 | K68I-IT1 |
| Bui An Huy | 23020079 | K68I-IT1 |

Spotify's personalized recommendations do not let listeners say what they are doing right now (focus, workout, commute, chill). The project analyses the recommendation service with the Work System Framework, BPMN and a Resource–Value Map. It proposes a one-tap context declaration and tests the proposal in two ways: a discrete-event simulation (Chapter 4) and a user model trained on real Spotify listening logs (Chapter 5).

## Contents

| Path | What it is |
|---|---|
| [`Group3_INT3501_report.pdf`](Group3_INT3501_report.pdf) | The report (compiled) |
| [`report/`](report) | LaTeX source of the report |
| [`slides/`](slides) | Presentation slides (`.pptx` and `.pdf`) |
| [`simulator/`](simulator) | Listening-session simulator used in Chapter 4, with its results |

## Build the report

From `report/`, with a full TeX Live installation (or upload the folder to Overleaf):

```bash
cd report
latexmk -pdf main.tex
```

## Run the simulator

Requires Python 3.10 or newer. Details and options are in [`simulator/README.md`](simulator/README.md).

```bash
cd simulator
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_all.py      # full run, 5–15 min
.venv/bin/python run_tobe_c.py   # adds TO-BE C
.venv/bin/python demo.py         # quick comparison for the live demo, about 1 s
```

Seeds are fixed, so every run reproduces the numbers in the report. A full run writes its tables to `simulator/results/` and copies the figures to `report/figures/sim/`.

## Data

- **Chapter 4** uses **simulated data only**. The simulator is calibrated to published skip statistics (Lamere, 2014) and does not measure real listeners.
- **Chapter 5** uses the mini release of the Music Streaming Sessions Dataset (Brost et al., 2019), from the public Kaggle mirror [frasonfrancis/spotify-skip-action-datasets](https://www.kaggle.com/datasets/frasonfrancis/spotify-skip-action-datasets). The data are not redistributed here.
