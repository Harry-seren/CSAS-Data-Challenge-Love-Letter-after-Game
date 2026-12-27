# Love Letter After Game

This project measures the contribution of the second defender in a double press. It was developed for the 2027 CSAS Women's Soccer Data Challenge using SkillCorner event and tracking data. The central question is how much dangerous space the second defender takes away by closing down the ball carrier, cutting off a passing lane, or doing both.

## How it works

1. **Find the press.** Start with the first recorded pressure event during a player possession in build-up or chance creation. Analyze up to one second and stop sooner if the possession or the first engagement ends.
2. **Identify the second defender.** Use observed movement to determine whether another defender closes down the carrier or covers a viable forward passing lane. Label a confirmed lane as newly covered or already covered at the start. Two simultaneous pressers count toward double-press frequency. Scoring a distinct second defender requires an observable order.
3. **Measure escape space.** Estimate where the attacking side can safely carry the ball or reach after one pass. Weight those areas by attacking threat and defensive structure. Recalculate the space at the same moment after replacing the second defender's actual position and velocity with an estimate of ordinary defensive movement. The other players use their observed positions.
4. **Check actual outcomes.** Compare the direction and net value of successful passes between scored double presses with and without space reduction. Compare five-second regains separately. Pass and regain statistics describe associations. The escape-space score comes from player movement and the estimated space available.
5. **Rank teams.** Add positive and negative second-defender contributions and report the total per 100 eligible pressing episodes. The default ranking requires five matches, 100 eligible episodes, 20 scored doubles, and at least 80% scoring coverage among ordered doubles.

The relative contribution is `(reference space - observed space) / reference space`. For example, reducing 100 units of reference space to 80 units yields a contribution of +20%. The reference is estimated from ordinary defensive movement in other matches. It represents how much space would be available under that modeled movement, with the rest of the observed play held fixed.

## Setup

Use Python 3.11 or later. Create a virtual environment from the repository root.

```sh
python -m venv .venv
```

Activate it on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, use `source .venv/bin/activate`. Then install the dependencies.

```sh
python -m pip install -r requirements.txt
```

Use authorized SkillCorner data. The default input folder is `data/`, and `--data-dir` can point to an existing folder with this layout.

```text
data/
  matches.csv
  match_info/<match_id>.json.gz
  events_v3/<match_id>.csv.gz
  tracking_v3.0/<match_id>.jsonl.gz
```

The local workflow uses complete v3 tracking files. The calibrated online workflow reads SkillCorner v4.0 Parquet tracking at 10 Hz and uses v3 events. Calibration requires local match information and v3 events for the 20 predefined training matches. Online reads prompt for authorized credentials or use the `SKILLCORNER_USERNAME` and `SKILLCORNER_PASSWORD` environment variables. Keep data and credentials in your local environment.

## Reproduce the calibrated analysis

Calibrate on the 20 Women's Super League training matches. The command writes a frozen model to `outputs/calibration20/wsl20.npz`. It also saves five separate fits so each training match can be checked using a fit from other games.

```sh
python calibrate.py --data-dir data
```

Run the one-second validation on the predefined validation fixtures from the same league and season. Each finished match is saved locally, so rerunning the command picks up unfinished matches.

```sh
python validate.py --data-dir data
```

If some fixtures lack event data, rebuild the summaries from the completed fixtures. The resulting fixture list records the actual coverage.

```sh
python validate.py --data-dir data --check-only --allow-incomplete
```

To analyze specific matches in the same season, pass their IDs to the online runner. This example uses a validation match. The runner checks that the target match did not contribute to the calibration.

```sh
python run.py --data-dir data --online 1904037 --calibration outputs/calibration20/wsl20.npz --window 1.0
```

The model parameters are generated locally from authorized data. The commands above recreate them from the source in this repository.

## Reading the output

| Output | What it contains |
| --- | --- |
| `presses.csv` | One row per pressing episode, with participant count, the second defender's action, space values, and observed pass outcome. |
| `teams.csv` | Double-press frequency, second-defender contribution per 100 eligible episodes, and the ranking where the sample meets the thresholds. |
| `pass_check.csv` and `pass_by_match.csv` | Pass direction and average net pass value for successful passes, with sample counts. |
| `regain_check.csv` | Five-second regain rates for scored doubles with and without space reduction. |

The validation runner writes the same tables under `outputs/validation16/` with a `full_` prefix for the one-second window. It also writes the analyzed fixture list, model diagnostics, and checks showing how the results vary when individual games or extreme scoring episodes are omitted.

## Tests

```sh
python -m pip install pytest
python -m pytest -q
```

The tests run without match data or a SkillCorner account.
