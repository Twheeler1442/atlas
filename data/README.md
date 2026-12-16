# Put your data here

Drop a `.csv` or `.parquet` file into this folder. In Codespaces, drag it from your computer onto the
`data` folder in the Explorer on the left. Files here are ignored by git, so your data never gets committed.

Commands below use `atlas`; if your shell can't find it, use `python -m atlas.cli` instead.

## 1. Let ATLAS look at it

```bash
atlas start data/your_file.csv
```

Nothing is registered yet. It lists your columns and suggests the three it needs, then prints the exact
command for step 2.

## 2. Start the mission

```bash
atlas start data/your_file.csv --target cancelled --id customer_id --date as_of
```

| Flag | What it is | Example |
|---|---|---|
| `--target` | The yes/no outcome you want to predict. Exactly two values (1/0, Yes/No, True/False). | `cancelled` |
| `--id` | What each row is about. One customer can have many rows. | `customer_id` |
| `--date` | When the prediction is made for that row. Anything recorded after this date is a leak. | `as_of` |
| `--positive-label` | Which target value means "yes". Guessed for 1, true, yes; otherwise required. | `Churned` |
| `--horizon-days` | How far after the date the outcome is measured. Default 30. | `90` |
| `--split` | `temporal` (default: train on the past, test on the future), `group` (keeps each ID on one side), or `stratified_random`. With repeated IDs a random split is blocked; accepting that finding switches it to `group`. | `group` |
| `--exclude` | Columns never to use as features. | `name email` |

ATLAS registers the file (fingerprinted, never edited), writes the mission contract, and runs the
leak and quality checks. It prints every finding and your next commands with the real IDs filled in.

`atlas start` also prints ATLAS's model advice and builds "days since" variables from other date columns
(`--no-date-features` to skip). See and change them with `atlas models <mission id>` and
`atlas variables <mission id>`; `atlas explain <mission id>` explains every finding in plain English.

## 3. Decide the findings, train, lock, report

```bash
atlas resolve <finding id> --status accepted --rationale "known only after cancellation"
atlas apply <mission id>                       # new mission version with your accepted fixes
atlas run <new mission id> --approve --work    # trains the models you picked, plus the baseline
atlas compare <run id>                         # which model won, and is it really better
atlas weights <run id>                         # what each model relies on
atlas lock <run id> --work                     # lock the winner and score the sealed holdout once
atlas report <run id> --out reports/my_model.md
```

Critical and high findings block training until you decide them. `accepted` applies ATLAS's fix,
`justified` keeps the column with your reason on record, `dismissed` says the finding is wrong.

Prefer clicking? Run `atlas serve` (already running in Codespaces): the **Data**, **Findings**, **Models** and
**Variables and weights** tabs do steps 2 and 3 in the browser, with the rows, charts and explanations in view.

## What ATLAS can and can't do today

- **Yes/no outcomes only.** No regression, multi-class or forecasting yet.
- **It needs an ID column and a date column.** If your data has no date, add the date each row was
  recorded and use `--split stratified_random`.
- **Models: you pick** from logistic regression, random forest and gradient boosting (`--models` on
  `atlas start`, `atlas models <mission> --use ...`, or the Models tab). Each is compared with a prior baseline.
- **Limits:** 200 MB, 5 million rows, 2,000 columns by default (`ATLAS_MAX_UPLOAD_MB`, `ATLAS_MAX_ROWS`,
  `ATLAS_MAX_COLUMNS` raise them).
- Everything runs locally. Nothing is sent anywhere.
