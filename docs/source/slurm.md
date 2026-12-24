# Slurm Utilities

[[source]](https://github.com/ashawkey/kiuikit/blob/main/kiui/slurm.py)

`kiui slurm` and `ks` run the same commands. Add `--computer` (or `-c`) to a table query for tab-separated output. A successful empty queue prints just the header and exits with status 0. If a required Slurm command fails, the CLI reports the error on stderr and exits nonzero; do not treat that as an empty result.

## Examples

```bash
kiui slurm --help
# short alias:
ks --help

# check cluster information (sinfo) — partitions, nodes, state with color
ks info
ks i # short cut

# check node details (scontrol show node) + running jobs on that node
ks i <nodename>

# check job details (scontrol show job / sacct fallback)
ks job <jobid>
ks j <jobid> # short cut
# also supports job name lookup (active jobs via squeue, then history via sacct)
ks j <jobname>

# show current user's jobs (squeue) with color-coded state, pending wait times
ks queue
ks q # short cut

# show all users' jobs
ks q -a

# show specific user's jobs
ks q -u <username>

# check job history (sacct), default last 3 days
ks history
ks h # short cut

# check job history for the last 7 days
ks h -d 7

# check job history for all visible users (sacct --allusers; cluster access rules still apply)
ks h -a

# ── Log viewing ────────────────────────────────────────────────────

# Show per-rank training log (rank 0 by default, log_0.txt)
ks log <jobid>
ks l <jobid> # short cut

# Show a specific rank's log
ks l <jobid> -r 2

# Show the raw sbatch shell log (job.out)
ks l <jobid> -b

# Show the unified all-rank APS log
ks l <jobid> --aps

# With --batch, show stderr (job.err) instead
ks l <jobid> -b -e

# Show last 500 lines
ks l <jobid> -n 500

# Show all lines (no truncation)
ks l <jobid> -a

# Stream the log (tail -f)
ks l <jobid> -f

# Interactive: pick from your running jobs
ks l
ks l -u <username>

# ── Cancel jobs ────────────────────────────────────────────────────

# Interactive cancel (checkbox selection + confirmation)
ks cancel
ks c # short cut

# Direct cancel specific job(s) by ID
ks c <jobid>
ks c <jobid1> <jobid2>
ks c <jobid> -u <username>  # also require this owner

# List pending jobs for the current user, confirm, then cancel only matching IDs
ks c --pending
# Same workflow for all active jobs belonging to a selected user
ks c --all -u <username>

# ── Pending jobs ───────────────────────────────────────────────────

# Show top 10 pending jobs sorted by priority (all users + your jobs)
ks pending
ks p # short cut

# Show top 20 pending jobs
ks p -n 20

# ── Resource usage ─────────────────────────────────────────────────

# Show cluster resource usage by user (sorted by GPU count)
ks usage
ks u # short cut

# Show top 10 users by resource usage
ks u -n 10

# Filter usage by partition
ks u -p batch
```

**Cancellation scope.** In all modes, including explicit job IDs, the default owner is the passwd name of the process's **effective UID**, not `$USER` or `$LOGNAME`. If it cannot be resolved, specify `-u USER`; this selects an owner, not additional privileges. Before asking for confirmation, `ks` shows the owner, state restriction and exact IDs. The final `scancel` retains that owner and those IDs. Explicit IDs cannot be combined with `--all` or `--pending`. `SCANCEL_STATE` is not a substitute for an explicit `--pending` request.

**Pending-only guarantee.** A job may start while you are confirming. `ks c --pending` therefore requires the controller to check `--state=PENDING` in the cancellation RPC itself. Merely accepting `--ctld` is not enough. For a nonempty local selection, `ks` checks **both** `scancel --version` and the controller's `SLURM_VERSION` in `scontrol show config` (not `scontrol --version`). Both must report a stable version of at least **23.11.6**, or **23.11.7** for array tasks/ranges. Unknown versions, failed probes, step/federated or unrecognized IDs, and routing/interactive overrides (`SLURM_CLUSTERS`, `SCANCEL_INTERACTIVE`, `SCANCEL_SIBLING`) are refused. No per-job or unfiltered retry is made. Cancels without a state condition do not require these version probes. Success means the request was sent, not that every listed ID still matched.

Sources: SchedMD's [23.11.6 RPC change and 23.11.7 array fix](https://github.com/SchedMD/slurm/blob/slurm-23-11-7-1/NEWS#L4-L69), [controller handler](https://github.com/SchedMD/slurm/blob/slurm-23-11-7-1/src/slurmctld/proc_req.c#L6043-L6064), and [scancel `--ctld` exceptions](https://slurm.schedmd.com/scancel.html#OPT_ctld).

**Usage counts.** GPUs are estimated from each running job's per-node request (`squeue %b`), not measured utilization or authoritative allocation totals. For example, `gres/gpu:3090:2,gres/gpu:a100:1` requests three GPUs per node. Requests not represented in `%b` are not counted. Nodes are summed per job (shared nodes can count more than once), and Pending counts `squeue` rows (an unexpanded array may occupy one row).
