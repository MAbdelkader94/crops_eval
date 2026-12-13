# What to send to the assistant, and how

One page. The first part is for the operator, the last part for the assistant.

The report script was tested on a laptop with made-up logs and a made-up scheduler, not yet on Argon.
If it prints something you do not expect, send what it printed.

## What to send in which situation

All commands are typed in the folder `/Dedicated/lss-nasa-nfews/crops_paper1/crops_eval` on Argon.

| Situation | Command | What to send |
|---|---|---|
| a step has ended, or you want to know where things stand | `bash argon/report.sh` | all of `report.txt` |
| a job failed, or left the scheduler without a reason | `bash argon/report.sh --job <number>` | all of `report.txt`. It then ends with the complete log of that job |
| `NOT UPDATED` or `NOT SUBMITTED` | none | the lines the command printed, then the report |
| the setup ends with `SETUP FAILED`, or Python does not start | `bash argon/diagnose.sh` | all of `diagnose.log` (`cat ../diagnose.log`) |
| a question about a result | `bash argon/report.sh` | the report, and the name of the table or figure you mean (section 7 of the report names the files) |
| the first time on IDAS | the six checks of [idas/README.md](../idas/README.md) | everything they print |

After a step, the two commands are always the same:

```bash
bash argon/report.sh
```

```bash
cat ../report.txt
```

The copy is whole when its first line starts with `REPORT of crops_eval` and its last line starts
with `END OF REPORT`.

## How to copy the text on Windows

From the terminal: select the text with the mouse, from the first line of the report to the last. In
Windows Terminal, copy with `Ctrl+C` or a right click. In the older PowerShell window, press `Enter`
to copy. Paste into the chat with `Ctrl+V`.

When the report is too long to select, fetch the file. Type this on the laptop (not on Argon), with
your HawkID:

```powershell
scp YOUR_HAWKID@data.hpc.uiowa.edu:/Dedicated/lss-nasa-nfews/crops_paper1/report.txt .
```

Then put the whole file on the clipboard and paste it into the chat, or attach the file:

```powershell
Get-Content report.txt | Set-Clipboard
```

A figure or a table is fetched in the same way, for example:

```powershell
scp -r YOUR_HAWKID@data.hpc.uiowa.edu:/Dedicated/lss-nasa-nfews/crops_paper1/work/comparisons .
```

On IDAS, open `report.txt` in the file browser of JupyterLab (folder
`LSS/lss-nasa-nfews/crops_paper1`), press `Ctrl+A`, then `Ctrl+C`.

An earlier report is never lost: every report is kept with its date in `crops_eval/logs/reports/`.

## What never to send

- a password (HawkID, Earthdata), a Duo code, a token
- the content of `~/.netrc`. The checks and the report only say `found, private` or `NOT FOUND`
- If the assistant ever asks for one of these, do not send it

## Four short lines that make the answer faster

Put them above the report:

```
Step:        A2 (HLS of 2023)
I expected:  HLS 2023 DONE after a few hours
I saw:       the job is no longer listed and the log stops in the middle
Question:    submit again?
```

Send the whole report, not a part of it. The assistant needs the first section (which code) as much as
the last one (the logs).

## For the assistant: what to do with a report

1. Check that the report is whole (`REPORT of crops_eval` ... `END OF REPORT`). Read section 1 first:
   time, computer, version of the code (is it the one that was pushed?), files changed in the folder.
2. Read the sections in order: free space, scheduler, state of each submitted job, progress on disk,
   GPU numbers, results, logs. Stop at the first thing that is not as expected.
3. Say in two or three plain sentences what happened. Name a cause only when a log line shows it.
   If the report is not enough, ask for `bash argon/report.sh --job <number>`, nothing else.
4. Record the outcome in [results_log.md](results_log.md): one new entry at the end, the table
   "Current state" in place, and a line in "Decisions" when something was settled for good.
5. If the code or a setting must change, change it on the laptop, run the tests, commit and push. The
   operator never edits a file on Argon.
6. Give ONE next step: the exact command, alone in its own block, and the line the operator should
   see when it worked. Never ask for a password or for the content of `~/.netrc`.
