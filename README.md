# F1 Race Strategy Simulator

A command-line tool that finds the fastest tyre strategy for a Formula 1 race. It simulates every valid one-stop and two-stop strategy with soft, medium and hard tyres, and ranks them by total race time.

## Requirements

- Python 3.10 or newer
- Internet access, only for `--year`/`--country` or `--session-key` (no API key needed)

## Installation

```
pip install -r requirements.txt
```

## Usage

```
python project.py                                  # defaults, 57 laps
python project.py --laps 52 --pit-loss 22          # custom race
python project.py --year 2025 --country Bahrain    # fit model from OpenF1
python project.py --session-key 9165               # fit from a session key
```

Session keys are listed at `https://api.openf1.org/v1/sessions`. If a country hosted several races in a year, the earliest is used and a warning lists the others.

| Option | Default | Description |
|---|---|---|
| `--laps` | 57 | Race distance (minimum 16) |
| `--base` | fitted or 90.0 | Fresh medium lap time in seconds; overrides the fitted value |
| `--pit-loss` | 21.0 | Seconds lost per pit stop |
| `--year` | none | Season, used with `--country` |
| `--country` | none | Country name, used with `--year` |
| `--session-key` | none | OpenF1 session key, instead of `--year`/`--country` |
| `--fuel` | 0.03 | Fuel burn correction in seconds per lap |
| `--top` | 3 | Number of strategies to show |

## Model

- Lap time = base + compound offset + degradation × tyre age
- Race time = sum of stint times + pit loss × number of stops

When fitted from OpenF1, the tool corrects for fuel burn, discards out-laps, lap 1 and slow outliers, then fits a straight line per compound. The slope is the degradation and the intercept is the fresh-tyre pace. If the API can't be reached or a compound has fewer than 15 usable laps, the tool falls back to the built-in defaults with a warning.

## Limitations

- Degradation is linear; real tyres often fall off a "cliff"
- Traffic, safety cars, track evolution and tyre-set rules are not modelled
- Pit stops cost a fixed time
- Only dry compounds are used

## Tests

```
pip install pytest
pytest
```