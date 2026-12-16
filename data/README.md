# Your data

The quickest path is the browser: open the command center (<http://127.0.0.1:8000>, or the preview tab in a
Codespace), select **New analysis → Choose a file** or **Try an example**, and follow the steps. Nothing below is
needed for that.

This folder is for the terminal path. Drop a `.csv` or `.parquet` file here (in Codespaces, drag it onto the `data`
folder in the Explorer). Files here are ignored by git, so your data never gets committed. Commands use `atlas`; if
your shell can't find it, use `python -m atlas.cli` instead.

## 1. Let ATLAS look at it

```bash
atlas start data/your_file.csv
```

Nothing is registered yet. It lists your columns, suggests the three it needs and prints the exact command for
step 2.

## 2. Confirm the goal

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
| `--split` | `temporal` (default: train on the past, test on the future), `group` (each ID on one side), or `stratified_random`. With repeated IDs a random split is blocked; accepting that finding switches it to `group`. | `group` |
| `--models` | Model types to train: `logistic`, `random_forest`, `gradient_boosting` (default: all three). | `logistic gradient_boosting` |
| `--exclude` | Columns never to use as features. | `name email` |
| `--no-date-features` | Don't build "days since" variables from other date columns. | |

ATLAS registers the file (fingerprinted, never edited), writes the mission contract, runs the checks, prints every
finding with why it matters, its model advice, and your next commands.

## 3. Decide, train, compare, lock, report

```bash
atlas explain latest                           # every finding in plain English
atlas resolve <finding id> --status accepted --rationale "known only after cancellation"
atlas apply latest                             # new version with your fixes, checked again automatically
atlas run latest --approve --work              # trains the models you picked, plus the baseline
atlas compare latest                           # best per model type, and whether it is really ahead
atlas weights latest                           # what each model relies on
atlas lock latest --work                       # ATLAS's pick, scored once on the sealed final-test rows
atlas report latest --out reports/my_model.md
```

`latest` means the newest mission version or run; every command also takes a full ID. Critical and high findings
block training until you decide them: `accepted` applies ATLAS's fix, `justified` keeps the column with your reason
on record, `dismissed` says the finding is wrong. To lock a model ATLAS did not recommend, pass `--trial <id>` and a
`--rationale` of at least 10 characters. If no model beats the baseline, keep the report and skip the lock.

## Limits

- **Yes/no outcomes only.** No regression, multi-class or forecasting yet.
- **An ID column and a date column are required.** A file with too few dates stops at the checks with a repair
  message; use `--split group` or `--split stratified_random` instead.
- **Models:** a baseline, logistic regression, random forest and gradient boosting.
- **Size:** 200 MB, 5 million rows, 2,000 columns by default (`ATLAS_MAX_UPLOAD_MB`, `ATLAS_MAX_ROWS`,
  `ATLAS_MAX_COLUMNS` raise them). CSV must be UTF-8 with one header row. Excel is not supported yet.
- Everything runs on the machine running ATLAS. Nothing is sent anywhere.
