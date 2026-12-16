# Run ATLAS privately and scale when needed

ATLAS runs on a machine you control. Each person who downloads the project gets an independent workspace. A
public GitHub repository can document and distribute ATLAS while your own running instance, datasets and results
stay private.

**Start here.** Use your existing computer. Run the example, then try your own file. Add private remote access
only if you need to use the dashboard from another device.

| I want to… | Start with | Where training runs |
|---|---|---|
| Use ATLAS at my desk | [Windows](#windows) or [macOS and Linux](#macos-and-linux) | My computer |
| Open my dashboard from my phone or laptop | [Private remote access](#private-remote-access) | The same host computer |
| Keep ATLAS available while my laptop is off | [A dedicated host](#a-dedicated-host) | A home server or private VM |
| Give other people a way to try it | Share the repository or the Codespaces button in the README | Each person's own environment |
| Offer accounts on a shared service | [Scaling roadmap](#scaling-roadmap) | Requires further development |

> **Current limit.** ATLAS 0.3.0 is a single-user application with no built-in sign-in. Anyone who can reach its
> API can act in the same workspace. Keep its default loopback binding (ATLAS refuses any other address). Never
> forward port 8000 from your router or expose this release as a public web service.

## Windows

### 1. Download the project

1. Open [Twheeler1442/atlas](https://github.com/Twheeler1442/atlas). Select **Code → Download ZIP**.
2. In File Explorer, right-click the ZIP, select **Extract All**, and open the extracted folder.
3. Open the inner folder until you see `pyproject.toml`, `apps`, `atlas` and `data` together. If you already have
   a clone, use that folder.
4. Click the File Explorer address bar. Type `powershell` and press Enter.

### 2. Check the folder and Python

Paste each block into that PowerShell window. Press Enter and wait for the prompt before pasting the next block.

```powershell
Test-Path .\pyproject.toml
```

Expect `True`. If it prints `False`, open PowerShell from the folder that contains the file.

```powershell
py -3.12 --version
```

Expect `Python 3.12.x`. ATLAS requires Python 3.11 or newer. If the launcher is missing, try `python --version`. If
it prints a compatible version, use `python` in place of `py -3.12` in the next block. Otherwise install Python 3.12
from python.org and reopen PowerShell.

### 3. Install once

```powershell
py -3.12 -m venv .venv
```

A quiet return to the prompt is normal. This creates the project's own Python environment.

```powershell
.\.venv\Scripts\python.exe -m pip install -e "."
```

Keep the quotes and dot. The dot tells Python to install the current project. Wait for installation to finish.
You do not need to activate a script, change PowerShell policy or enter an API key.

### 4. Create a sample run (optional)

```powershell
.\.venv\Scripts\python.exe -m atlas.cli demo
```

The demo intentionally blocks one attempt because some fields reveal the answer. It remedies the planted issues
and runs a new evaluation. Wait for `matched: True` and a path under `reports/`. Skip this step on future launches.
You can also skip it entirely and use **Try an example** in the browser.

### 5. Start the dashboard

```powershell
.\.venv\Scripts\python.exe -m atlas.cli serve
```

Leave the window open. Open the dashboard at <http://127.0.0.1:8000> in your browser. On future visits repeat just
this step from the same folder. Continue to [Check the dashboard](#check-the-dashboard).

## macOS and Linux

### 1. Open Terminal in the project folder

Download and extract the project ZIP, or use an existing clone. Open a terminal in the folder containing
`pyproject.toml`. On macOS you can type `cd ` with a trailing space, drag the folder into Terminal and press Return.

```bash
ls pyproject.toml
python3 --version
```

Expect the filename and Python 3.11 or newer. Python 3.12 is a suitable starting point. If your distribution
separates Python's virtual environment support (for example `python3-venv` on Debian and Ubuntu), install the
matching package before continuing.

### 2. Install once

Paste each block separately and wait for the prompt.

```bash
python3 -m venv .venv
```

```bash
.venv/bin/python -m pip install -e "."
```

### 3. Create a sample run (optional)

```bash
.venv/bin/python -m atlas.cli demo
```

An initial blocked run is intentional. Wait for `matched: True` and a report path.

### 4. Start the dashboard

```bash
.venv/bin/python -m atlas.cli serve
```

Leave the terminal open and visit <http://127.0.0.1:8000>. Next time, use just this last command in the same
project folder.

## Check the dashboard

1. On the host, open the health check at <http://127.0.0.1:8000/api/v1/health>. Look for `"status":"healthy"` and
   `"location":"local"`.
2. Open <http://127.0.0.1:8000>. With no projects you see **What would you like to predict?** If you ran the demo,
   choose **Project → demo**: the Run list shows its evaluated run (the blocked attempt and the reproduction are
   kept with it, not listed as separate results).
3. Open **Overview** for the outcome and the next decision, **Checks** to see what the demo corrected, **Models and
   results** for the validation comparison and final score, and **Pipeline** for the task graph.
4. Once no work is running, press Ctrl+C in the server terminal. Restart with the same `serve` command. Reload the
   page: the address bar keeps your project, version and run, and the same view comes back without starting any
   work. If the project is missing, check your working folder before starting another run.

## Use your own file

### In the browser (no terminal needed)

1. Select **New analysis → Choose a file**, or drop a UTF-8 CSV or Parquet file with one header row onto the page.
   Nothing is trained yet: you see a ten-row preview, every column's type, missing values and distinct counts.
2. Check the suggested goal. ATLAS proposes the outcome, the ID column and the prediction date, and says which
   clues suggested each one. A prediction date should reflect when you would actually have made the prediction.
   Confirm that the outcome already covers the intended period, and pick which value means yes.
3. Select **Confirm and check**. Fix what **Checks** flags (each fix button names the action, such as **Exclude
   column** or **Remove duplicates**), then select **Apply and recheck**.
4. Select **Train**. Check the improvement against the baseline before approving the one-time final test. If no
   model qualifies, keep the finding with **Save findings (report)** instead of using the final test.

### From a terminal

Put the file in `data/` on the host computer. The examples assume it is named `customers.csv`. Open a second
terminal in the same project folder.

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m atlas.cli start "data/customers.csv"
```

macOS or Linux:

```bash
.venv/bin/python -m atlas.cli start "data/customers.csv"
```

This first command previews the columns and suggests the three ATLAS needs. Use the second command only after
editing the names to match your file.

```powershell
.\.venv\Scripts\python.exe -m atlas.cli start "data/customers.csv" --target cancelled --id customer_id --date as_of --project my-analysis
```

```bash
.venv/bin/python -m atlas.cli start "data/customers.csv" --target cancelled --id customer_id --date as_of --project my-analysis
```

It prints the findings and every next command. `atlas apply` checks the new version again by itself, and every
command accepts `latest` instead of an ID (for example `atlas run latest --approve --work`). Refresh the dashboard
and choose `my-analysis` to continue in the browser. See the [data guide](../data/README.md) for flags.

## Private remote access

This optional route lets you open the same dashboard on a second device. The host must stay powered on, awake,
connected and running ATLAS. The browser shows the host's workspace, and uploads go to the host.

### 1. Decide who can connect

Use a private Tailscale network, called a tailnet, with only your trusted devices. Install Tailscale on the host
and the viewing device and sign in to the same personal network.

Review the access controls first. If you share a network, restrict access to the host's HTTPS service to your
identity or designated devices. If you cannot confirm who can reach it, keep ATLAS local. Treat anyone allowed to
connect as having full control of this ATLAS instance.

### 2. Share only the running dashboard

First confirm that the local dashboard works. Keep the ATLAS terminal open. In a second terminal on the host,
check for existing Tailscale web services.

```bash
tailscale serve status
```

If this machine already serves another app at the default HTTPS address, choose a separate host or resolve that
configuration first. On an unused host, paste the next command.

```bash
tailscale serve 8000
```

If prompted, review and enable HTTPS for your private network. The terminal should display a private HTTPS address
ending in `.ts.net`. Leave the command running in the foreground. Use Serve for this setup; Funnel would publish a
service on the internet. If Linux reports a permission error, run it with `sudo`; on Windows use an administrator
terminal.

### 3. Verify from a second device

1. Connect the second device to your personal Tailscale network.
2. Copy the exact HTTPS address printed by Serve into its browser. Entering `127.0.0.1` on the second device would
   point back to that device.
3. Verify that the same projects appear and that the location chip in the header reads **This computer** (the
   host). Test with synthetic data first (**Try an example**).
4. Disconnect Tailscale on that device and try a fresh request to the private address with `/api/v1/health`
   appended. It should fail. Reconnect and verify it works again. Also verify that any other users on a shared
   network are denied.

To stop remote access, press Ctrl+C in the foreground Serve terminal. Check `tailscale serve status` again. The
local ATLAS server is separate and can stay open. See the [Tailscale Serve guide](https://tailscale.com/kb/1312/serve)
and the [`tailscale serve` command reference](https://tailscale.com/kb/1242/tailscale-serve) for platform details.

## A dedicated host

If the dashboard must work while your primary computer is off, install ATLAS on an always-on home computer or a
private Linux VM. Use a dedicated, non-administrator account on a machine you control. Follow the Linux
instructions there, keep incoming public access to port 8000 closed and use the private access steps above.

For a small demo, start by testing the repository's development environment target of 2 CPUs and 4 GB RAM. This
is a starting point for measurement. Real memory requirements vary with data width, category counts, model type
and concurrent trials.

- Manual sessions last while the host and foreground commands are running. A reboot requires restarting those
  commands.
- Unattended operation needs a service manager configured to start ATLAS after reboot, keep the same working
  directory and use the project's Python executable. Manage private remote access separately. Reboot once and
  verify the health endpoint, saved run history and access restrictions.
- Cloud storage means your uploaded data and model artifacts reside on the VM. Choose the host accordingly. A
  personal PC avoids a separate hosting subscription.

## Protect and restore your work

| Default path | Contents |
|---|---|
| `.atlas/atlas.db` | SQLite ledger for projects, decisions, tasks and results |
| `.atlas/artifacts/` | Stored datasets (including browser uploads), fitted models, predictions and supporting evidence |
| `.atlas/data/` | Generated data and other working files |
| `data/` and `reports/` | User-provided inputs and exported reports |

1. Wait for active tasks to finish. Stop the server and confirm that worker processes have exited. A browser tab
   closing does not stop a worker.
2. Back up the entire hidden `.atlas/` directory together, plus original inputs and exported reports. Include any
   custom paths you set in the environment (`ATLAS_DB_PATH`, `ATLAS_ARTIFACT_ROOT`, `ATLAS_DATA_ROOT`). Keep a
   protected copy outside the Git repository.
3. Record the code revision and Python package versions. Restore a copy in a separate working folder using the
   same revision. Check that an old project opens and that you can download its report before relying on the
   backup.
4. Check `git status --short` before committing. The repository ignores the default data and state directories.
   Files copied elsewhere can still be committed. Avoid including secrets, private URLs, logs or screenshots
   containing customer records.

## Scaling roadmap

The first row describes current use. Later rows describe engineering work or operational choices. More repository
users do not consume resources on your server when each runs a separate copy.

| Stage | Signal to move here | Design | Check before expanding |
|---|---|---|---|
| 1. Personal instance | One operator and a few experiments | One host, loopback FastAPI, SQLite, local artifacts and workers launched for training and final evaluation | Demo completes, stored results survive a restart, a backup restores |
| 2. Larger personal workloads | Measured memory pressure, long runs or little free disk | Add RAM, CPU or storage on one machine. Bound concurrent training and add a service manager. Keep one copy of the ledger. | Benchmark a representative file before and after resizing. Compare peak RAM, wall time, disk growth and dashboard responsiveness. |
| 3. Private team | More than one person needs the same service or data | Add authentication, project membership, per-request authorization, owner-scoped storage, audit logs, retention controls and job budgets. Use separate private instances until these exist. | Two test users cannot read, modify, train against or export each other's projects without grants. Test direct API requests as well as the UI. |
| 4. Multiple worker hosts | One machine cannot meet the measured queue-time or capacity target | Move ledger state to a transactional server database such as PostgreSQL. Put artifacts in private object storage. Run managed queue consumers with leases, retries and idempotent completion. | Terminate a worker mid-trial. A replacement completes the work once, with one committed result and no duplicate final test. |
| 5. Public service | A shared product has real demand | Add per-user quotas, upload validation, request limits, deletion workflows, spend controls, monitoring, restore drills and incident response. Scale web and worker processes separately. | Load-test concurrent uploads and cancellations. Check tenant isolation, failure recovery, data deletion and worst-case cost. |

### What needs code changes

- ATLAS currently uses SQLite and filesystem paths. Setting a database URL alone cannot migrate the ledger or
  artifact store. Avoid attaching several independent app replicas to a shared SQLite file.
- Preserve the existing task leases, recorded decisions, event stream and final-test restrictions when replacing
  storage. Add a retention policy that covers derived data, models and backups.
- Keep one evaluation implementation across hosting environments. On a fixed synthetic dataset, pin package
  versions and seeds. Compare input and split hashes, feature choices, findings and metrics within documented
  tolerances. Compare runtime separately.
- Final-window isolation is in place as of 0.3.0: model advice and the Data tab's outcome rates read training rows
  only, validation and final-test outcomes are sealed in row views until used, and a test
  (`tests/integration/test_review_fixes.py::test_flipping_final_test_labels_changes_no_advice_or_chart`) shows that
  flipping every final-test label changes nothing a user sees before the lock. Keep that test passing when the
  storage layer changes.
