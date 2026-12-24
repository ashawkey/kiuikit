import argparse
import subprocess
import getpass
import glob
import os
import re
from datetime import datetime, timedelta
from typing import List, Optional, Sequence, Tuple, Dict
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box
from rich.text import Text
import questionary


console = Console()


def _print_rows(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> None:
    """Print machine-friendly TSV without styling or alignment."""
    print("\t".join(headers))
    for row in rows:
        values = [str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ") for value in row]
        print("\t".join(values))


def _run_cmd(cmd: Sequence[str], timeout: float = 30.0) -> Tuple[int, str, str]:
    try:
        p = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        return p.returncode, (p.stdout or "").strip(), (p.stderr or "").strip()
    except FileNotFoundError:
        return 127, "", "not found"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"
    except OSError as exc:
        return 1, "", str(exc)


class _SlurmError(RuntimeError):
    """An error to report at the CLI boundary, not in the command's data stream."""


def _checked_output(cmd: Sequence[str]) -> str:
    code, out, err = _run_cmd(cmd)
    if code != 0:
        raise _SlurmError(f"{cmd[0]} exited with status {code}: {err or 'no diagnostic'}")
    return out


class JobInfo:
    def __init__(self, jid: str, data: Dict[str, str], source: str):
        self.jid = jid
        self.data = data
        self.source = source # "scontrol" or "sacct"

    @property
    def stdout_path(self) -> Optional[str]:
        path = self.data.get("StdOut")
        if not path or path in ["(null)", "N/A", "None", "/dev/null"]:
            return None
        return self._resolve_path(path)

    @property
    def stderr_path(self) -> Optional[str]:
        path = self.data.get("StdErr")
        if not path or path in ["(null)", "N/A", "None", "/dev/null"]:
            return None
        return self._resolve_path(path)
    
    @property
    def user(self) -> Optional[str]:
        # scontrol: UserId=user(uid)
        uid_str = self.data.get("UserId")
        if uid_str:
            match = re.search(r"([^\s\(]+)", uid_str)
            if match:
                return match.group(1)
        # sacct: User
        return self.data.get("User")
    
    @property
    def job_name(self) -> Optional[str]:
        return self.data.get("JobName")

    @property
    def node_list(self) -> Optional[str]:
        val = self.data.get("NodeList")
        if not val or val in ["(null)", "N/A", "None"]:
            return None
        return val

    def _resolve_path(self, path: str) -> str:
        if not path:
            return path
        
        # Replace %j, %A with JobID
        path = path.replace("%j", self.jid)
        path = path.replace("%A", self.jid)
        
        # Replace %u with User
        u = self.user
        if u:
            path = path.replace("%u", u)
            
        # Replace %x with JobName
        x = self.job_name
        if x:
            path = path.replace("%x", x)

        return path

    def output_logs(self, rank: int = 0) -> Tuple[Optional[str], Dict[str, Optional[str]]]:
        """Resolve the real program output files for this job.

        Slurm's job-level StdOut often only captures the sbatch wrapper echoes.
        The actual program output may be written by the srun step itself, where
        sacct reports a separate step-level StdOut (for example ``<jobid>.0``).

        Returns ``(preferred_path, available)`` where ``available`` maps logical
        names ("rank", "aps", "batch", "batch_err") to concrete paths (or None).
        ``preferred_path`` is the rank/step log if present and non-empty, else the
        APS log, else ``job.out`` (covers jobs that have not reached ``srun`` yet).
        """
        stdout_path = self.stdout_path
        available: Dict[str, Optional[str]] = {"rank": None, "aps": None, "batch": None, "batch_err": None}
        if not stdout_path:
            return None, available

        log_dir = os.path.dirname(stdout_path)
        available["batch"] = stdout_path
        available["batch_err"] = self.stderr_path

        rank_log = os.path.join(log_dir, f"log_{rank}.txt")
        if os.path.isfile(rank_log):
            available["rank"] = rank_log

        # srun can override --output, which appears only on the step rows in sacct
        # (e.g. JobID 123.0), not in scontrol's job-level StdOut.
        fields = "JobID,JobName%200,User,StdOut"
        code, out, err = _run_cmd(["sacct", "-j", self.jid, "-o", fields, "-P", "--units=M"])
        if code == 0 and out.strip():
            lines = out.splitlines()
            headers = lines[0].split("|")
            for line in lines[1:]:
                values = line.split("|")
                if len(values) != len(headers):
                    continue
                row = dict(zip(headers, values))
                step_id = row.get("JobID", "")
                step_out = row.get("StdOut", "")
                if "." not in step_id or step_id.endswith((".batch", ".extern")) or not step_out:
                    continue
                step_data = {
                    **self.data,
                    "StdOut": step_out,
                    "User": row.get("User") or self.user or "",
                    "JobName": row.get("JobName") or self.job_name or "",
                }
                step_path = JobInfo(self.jid, step_data, "sacct").stdout_path
                if step_path and os.path.isfile(step_path):
                    available["rank"] = step_path
                    break

        search_dirs = [log_dir]
        if available["rank"]:
            search_dirs.insert(0, os.path.dirname(available["rank"]))

        # APS/unified logs commonly include the job id in the filename. Match on
        # jobid to be robust to job names that contain underscores/special chars.
        aps_matches = []
        for d in dict.fromkeys(search_dirs):
            aps_matches.extend(glob.glob(os.path.join(d, f"*{self.jid}*.log")))
        if aps_matches:
            available["aps"] = max(aps_matches, key=lambda p: os.path.getmtime(p))

        def _nonempty(p: Optional[str]) -> bool:
            try:
                return bool(p) and os.path.getsize(p) > 0
            except OSError:
                return False

        if _nonempty(available["rank"]):
            preferred = available["rank"]
        elif _nonempty(available["aps"]):
            preferred = available["aps"]
        else:
            preferred = stdout_path

        return preferred, available

def get_job_info(target: str) -> List[JobInfo]:
    """
    Get job information for a job ID or Name.
    Returns a list of JobInfo objects (handles multiple jobs with same name).
    Tries `scontrol` first (active jobs), then `sacct` (history).
    """
    # 1. Resolve Job IDs
    job_ids = []
    if target.isdigit():
        job_ids.append(target)
    else:
        # Resolve name to IDs using squeue (active)
        cmd = ["squeue", "--name", target, "--noheader", "--format=%i"]
        code, out, err = _run_cmd(cmd)
        if code == 0 and out:
            job_ids = [line.strip() for line in out.splitlines() if line.strip()]
        
        # If not found in squeue, try finding recent jobs with this name in sacct
        if not job_ids:
            # Look back 7 days by default for name resolution
            start_date = (datetime.now() - timedelta(days=7)).strftime("%Y-%m-%d")
            cmd = ["sacct", "-n", "-o", "JobID", "--name", target, "-S", start_date, "-X", "-P"]
            out = _checked_output(cmd)
            job_ids = [line.strip() for line in out.splitlines() if line.strip()]
            if not job_ids and code != 0:
                raise _SlurmError(f"squeue exited with status {code}: {err or 'no diagnostic'}")

    if not job_ids:
        raise _SlurmError(f"No job found matching '{target}'.")

    results = []
    seen_ids = set()

    # Process each Job ID
    for jid in job_ids:
        if jid in seen_ids:
            continue
        seen_ids.add(jid)

        # A. Try scontrol (Active Jobs)
        cmd = ["scontrol", "show", "job", jid]
        code, out, err = _run_cmd(cmd)
        
        if code == 0:
            data = {}
            # Robust parsing for scontrol
            pattern = re.compile(r"\s+([A-Za-z0-9_]+)=")
            # Prepend space to match first key
            text_to_parse = " " + out.replace("\n", " ")
            
            matches = list(pattern.finditer(text_to_parse))
            for i in range(len(matches)):
                key = matches[i].group(1)
                start_val = matches[i].end()
                end_val = matches[i+1].start() if i + 1 < len(matches) else len(text_to_parse)
                val = text_to_parse[start_val:end_val].strip()
                data[key] = val
            
            results.append(JobInfo(jid, data, "scontrol"))
            continue

        # B. Try sacct (History)
        # Request specific fields we care about
        fields = "JobID,JobName%200,Partition,User,State,ExitCode,Start,End,Elapsed,NodeList,StdOut,StdErr"
        cmd_s = ["sacct", "-j", jid, "-o", fields, "-P", "--units=M"] # -P for pipe, --units=M to force MB
        out_s = _checked_output(cmd_s)

        if out_s.strip():
            lines = out_s.splitlines()
            if len(lines) >= 2:
                headers = lines[0].split("|")
                # Use the first data row (allocation)
                values = lines[1].split("|")
                
                data = {}
                if len(values) == len(headers):
                    for h, v in zip(headers, values):
                        data[h] = v
                    
                    results.append(JobInfo(jid, data, "sacct"))
                    continue
    
        raise _SlurmError(f"Could not retrieve info for job {jid} (scontrol: {err or code}; no accounting record).")
         
    return results

def job_details(target: str, computer: bool = False):
    """
    Show detailed information for a job ID or job name.
    """
    infos = get_job_info(target)
    if not infos:
        return

    if computer:
        rows = []
        for info in infos:
            keys = sorted(info.data) if info.source == "scontrol" else info.data
            rows.extend((info.jid, info.source, key, info.data[key]) for key in keys)
        _print_rows(("JobID", "Source", "Field", "Value"), rows)
        return

    for info in infos:
        grid = Table.grid(expand=True)
        grid.add_column(style="bold cyan", max_width=25)
        grid.add_column()
        
        if info.source == "scontrol":
            keys = sorted(info.data.keys())
            for k in keys:
                grid.add_row(f"{k}:", info.data[k])
        else: # sacct
            for k, v in info.data.items():
                grid.add_row(f"{k}:", v)
            
        console.print(Panel(grid, title=f"Job Details ({info.source}): {info.jid}", border_style="blue"))


def node_details(target: str, computer: bool = False):
    """
    Show detailed information for a node using `scontrol show node` and `squeue`.
    """
    # 1. Get Node Info
    cmd = ["scontrol", "show", "node", target]
    out = _checked_output(cmd)

    # Extract key metrics
    metrics = {}
    for key in ["State", "CPUAlloc", "CPUTot", "RealMemory", "AllocMem", "Gres", "AllocTRES", "CfgTRES"]:
        match = re.search(rf"\b{key}=([^\s]+)", out)
        if match:
            metrics[key] = match.group(1)
        else:
            metrics[key] = "N/A"

    # Format Memory
    def to_gb(mb_str):
        try:
            val = float(mb_str)
            return f"{val / 1024:.1f} GB"
        except:
            return mb_str

    mem_str = f"{to_gb(metrics['AllocMem'])} / {to_gb(metrics['RealMemory'])}"
    cpu_str = f"{metrics['CPUAlloc']} / {metrics['CPUTot']}"
    
    # GPU parsing
    gpu_str = metrics['Gres']
    if gpu_str == "(null)" or gpu_str == "N/A":
        # Try to find gpu in CfgTRES
        if "gpu" in metrics['CfgTRES']:
             gpu_str = metrics['CfgTRES']

    plain_rows = [
        (target, "State", metrics["State"]),
        (target, "CPUAlloc", metrics["CPUAlloc"]),
        (target, "CPUTot", metrics["CPUTot"]),
        (target, "AllocMemory", to_gb(metrics["AllocMem"])),
        (target, "TotalMemory", to_gb(metrics["RealMemory"])),
        (target, "Gres", gpu_str),
        (target, "AllocTRES", metrics["AllocTRES"]),
    ]
    if not computer:
        grid = Table.grid(expand=True)
        grid.add_column(style="bold cyan", max_width=20)
        grid.add_column()
        grid.add_row("State:", metrics['State'])
        grid.add_row("CPU (Alloc/Total):", cpu_str)
        grid.add_row("Memory (Alloc/Total):", mem_str)
        grid.add_row("Gres:", gpu_str)
        if metrics['AllocTRES'] != "N/A":
            grid.add_row("Alloc TRES:", metrics['AllocTRES'])

        console.print(Panel(grid, title=f"Node Details: [bold]{target}[/bold]", border_style="blue"))

    # 2. Get Running Jobs
    # Use %200j to prevent truncation
    cmd_q = ["squeue", "-w", target, "--noheader", "-o", "%i|%u|%200j|%t|%M"]
    out_q = _checked_output(cmd_q)

    if out_q.strip():
        job_rows = []
        for line in out_q.splitlines():
            parts = line.strip().split("|")
            if len(parts) >= 5:
                job_rows.append([p.strip() for p in parts[:5]])
        if computer:
            for jobid, user, name, state, time_str in job_rows:
                plain_rows.extend([
                    (target, f"Job.{jobid}.User", user),
                    (target, f"Job.{jobid}.Name", name),
                    (target, f"Job.{jobid}.State", state),
                    (target, f"Job.{jobid}.Time", time_str),
                ])
        else:
            table = Table(box=box.SIMPLE, show_header=True, header_style="bold cyan", expand=True)
            table.add_column("JobID")
            table.add_column("User", style="yellow")
            table.add_column("Name", overflow="fold")
            table.add_column("State")
            table.add_column("Time")

            for row in job_rows:
                table.add_row(*row)

            console.print(Panel(table, title=f"Jobs on {target}", border_style="green"))
    elif not computer:
        console.print(Panel(f"No jobs running on {target}.", border_style="dim"))

    if computer:
        _print_rows(("Node", "Field", "Value"), plain_rows)


def _get_unique_node_summary() -> Tuple[int, Dict[str, int]]:
    """Get unique node counts by state using sinfo -N (one line per node)."""
    cmd = ["sinfo", "-N", "-h", "-o", "%N|%T"]
    out = _checked_output(cmd)

    node_state: Dict[str, str] = {}
    if out.strip():
        for line in out.splitlines():
            parts = line.split("|")
            if len(parts) < 2:
                continue
            node_name, state = parts[0].strip(), parts[1].strip()
            node_state[node_name] = state

    state_counts: Dict[str, int] = {"idle": 0, "mix": 0, "alloc": 0, "drain": 0, "down": 0, "other": 0}
    for state in node_state.values():
        s = state.replace("*", "").lower()
        if "idle" in s:
            state_counts["idle"] += 1
        elif "mix" in s:
            state_counts["mix"] += 1
        elif "alloc" in s:
            state_counts["alloc"] += 1
        elif "drain" in s:
            state_counts["drain"] += 1
        elif "down" in s:
            state_counts["down"] += 1
        else:
            state_counts["other"] += 1

    return len(node_state), state_counts


def info(computer: bool = False):
    """
    Wrapper for `sinfo` to show partition and node status.
    """
    # %P: Partition, %a: Avail, %l: TimeLimit, %D: Nodes, %T: State, %N: NodeList
    cmd = ["sinfo", "-o", "%P|%a|%l|%D|%T|%N"]
    out = _checked_output(cmd)

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan", expand=True)
    table.add_column("Partition", style="bold")
    table.add_column("Avail")
    table.add_column("TimeLimit")
    table.add_column("Nodes", justify="right")
    table.add_column("State")
    table.add_column("NodeList", style="dim")

    lines = out.splitlines()
    if lines and "PARTITION" in lines[0]:
        lines = lines[1:]

    plain_rows = []
    for line in lines:
        parts = line.split("|")
        if len(parts) < 6:
            continue
        
        partition, avail, timelimit, nodes_str, state, nodelist = [p.strip() for p in parts]
        plain_rows.append((partition, avail, timelimit, nodes_str, state, nodelist))

        state_clean = state.replace("*", "")
        
        if "idle" in state_clean:
            state_style = "green"
        elif "mix" in state_clean:
            state_style = "yellow"
        elif "alloc" in state_clean:
            state_style = "blue"
        elif "drain" in state_clean:
            state_style = "red"
        elif "down" in state_clean:
            state_style = "bold red"
        else:
            state_style = "white"

        avail_style = "green" if avail == "up" else "red"

        table.add_row(
            partition,
            Text(avail, style=avail_style),
            timelimit,
            nodes_str,
            Text(state, style=state_style),
            nodelist
        )

    if computer:
        _print_rows(("Partition", "Avail", "TimeLimit", "Nodes", "State", "NodeList"), plain_rows)
        return

    # Unique node summary (deduplicated across partitions)
    total_nodes, state_counts = _get_unique_node_summary()

    summary_parts = []
    if state_counts["idle"] > 0:
        summary_parts.append(f"[green]Idle: {state_counts['idle']}[/green]")
    if state_counts["mix"] > 0:
        summary_parts.append(f"[yellow]Mix: {state_counts['mix']}[/yellow]")
    if state_counts["alloc"] > 0:
        summary_parts.append(f"[blue]Alloc: {state_counts['alloc']}[/blue]")
    if state_counts["drain"] > 0:
        summary_parts.append(f"[red]Drain: {state_counts['drain']}[/red]")
    if state_counts["down"] > 0:
        summary_parts.append(f"[bold red]Down: {state_counts['down']}[/bold red]")
    
    summary_str = ", ".join(summary_parts)
    title = f"Slurm Nodes (Total: {total_nodes} | {summary_str})"

    console.print(Panel(table, title=title, border_style="blue"))


def log_output(target: Optional[str] = None, num_lines: Optional[int] = 100, show_all: bool = False, show_stderr: bool = False, user: Optional[str] = None, rank: int = 0, batch: bool = False, aps: bool = False, follow: bool = False, computer: bool = False):
    """
    Show logs for a job.

    By default shows the per-rank training log (``log_<rank>.txt``, rank 0),
    which is where the launcher tees the actual program output. Use ``--batch``
    for the raw sbatch shell log (``job.out``), ``--aps`` for the unified
    all-rank log, ``--rank N`` for another rank, and ``--follow`` to stream.
    """
    if target is None:
        if user is None:
            user = getpass.getuser()
        
        # Get running jobs only
        cmd = ["squeue", "-u", user, "-t", "RUNNING", "-o", "%i|%P|%200j|%u|%t|%M|%D", "--noheader"]
        out = _checked_output(cmd)

        if not out.strip():
            console.print(f"[green]No active jobs found for user {user}.[/green]")
            return

        choices = []
        lines = out.splitlines()
        for line in lines:
            parts = line.split("|")
            if len(parts) < 7:
                continue
            
            jobid, partition, name, username, state, time_str, nodes = [p.strip() for p in parts]
            
            # Format for display
            display_text = f"{jobid:<10} | {state:<10} | {partition:<10} | {name}"
            choices.append(questionary.Choice(display_text, value=jobid))

        if not choices:
            console.print(f"[green]No active jobs found for user {user}.[/green]")
            return

        target = questionary.select(
            "Select a job to view logs (Enter to confirm):",
            choices=choices,
            style=questionary.Style([
                ('qmark', 'fg:#673ab7 bold'),       
                ('question', 'bold'),               
                ('answer', 'fg:#f44336 bold'),      
                ('pointer', 'fg:#673ab7 bold'),     
                ('highlighted', 'fg:#673ab7 bold'), 
                ('selected', 'fg:#cc5454'),         
                ('separator', 'fg:#cc5454'),        
                ('instruction', ''),                
                ('text', ''),                       
                ('disabled', 'fg:#858585 italic')   
            ])
        ).ask()
        
        if not target:
            return

    infos = get_job_info(target)
    if not infos:
        return
        
    # Warn if multiple jobs found
    if len(infos) > 1:
        console.print(f"[yellow]Warning:[/yellow] Multiple jobs found for '{target}'. Showing logs for the first one: {infos[0].jid}")

    info = infos[0]

    preferred, available = info.output_logs(rank=rank)

    # Select the file to read based on flags (default: per-rank training log).
    if show_stderr:
        # job.err holds the sbatch shell stderr; per-rank logs already combine
        # stdout+stderr, so --stderr always means the batch error log.
        if not available["batch_err"]:
            raise _SlurmError(f"No stderr log (job.err) found for job {info.jid}.")
        chosen = available["batch_err"]
        chosen_label = "stderr (job.err)"
    elif batch:
        chosen = available["batch"]
        chosen_label = "batch (job.out)"
    elif aps:
        if not available["aps"]:
            raise _SlurmError(f"No APS unified log found for job {info.jid}.")
        chosen = available["aps"]
        chosen_label = "APS unified (all ranks)"
    else:
        chosen = preferred
        if chosen == available["rank"]:
            chosen_label = f"rank {rank} (log_{rank}.txt)"
        elif chosen == available["aps"]:
            chosen_label = "APS unified (all ranks)"
        else:
            chosen_label = "batch (job.out) — job may not have started yet"

    if not chosen:
        raise _SlurmError(f"No log file found for job {info.jid}.")

    if not computer:
        console.rule(f"[bold blue]Reading logs for Job {info.jid} — {chosen_label}[/bold blue]", style="blue")
        console.print("[bold]Potential log paths:[/bold]")
        for label, path in available.items():
            if path:
                marker = "[bold green]*[/bold green]" if path == chosen else " "
                console.print(f" {marker} [cyan]{label}:[/cyan] {path}", soft_wrap=True)
        console.rule(style="blue")

    # Construct command
    tail_cmd = ["tail"]

    if show_all and not follow:
        tail_cmd.extend(["-n", "+1"])
    elif num_lines is not None:
        tail_cmd.extend(["-n", str(num_lines)])

    if follow:
        tail_cmd.append("-f")

    tail_cmd.append(chosen)

    try:
        # Use subprocess to stream output to stdout directly
        subprocess.run(tail_cmd, check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise _SlurmError(f"tail: {exc}") from exc
    except KeyboardInterrupt:
        pass


def _require_pending_rpc(job_ids: Sequence[str]) -> None:
    """Do not let a state-dependent cancel fall back to client-side filtering."""
    for option in ("SLURM_CLUSTERS", "SCANCEL_INTERACTIVE", "SCANCEL_SIBLING"):
        if option in os.environ:
            raise _SlurmError(f"Refusing --pending: cannot verify local filtered RPC with {option} set.")

    # scancel may fall back for step IDs or federated IDs (bits above MAX_JOB_ID).
    # Accept local jobs and array tasks/ranges; reject unknown or truncated IDs.
    local_id = r"([1-9][0-9]{0,7})"
    array_suffix = r"(?:_(?:[0-9]+|\[[0-9]+(?:[-,:][0-9]+)*(?:%[0-9]+)?\]))?"
    for jid in job_ids:
        m = re.fullmatch(local_id + array_suffix, jid)
        if not m or int(m[1]) > 0x03FFFFFF:
            raise _SlurmError(f"Refusing --pending: not a verified local job or array ID: {jid!r}.")

    # SchedMD NEWS: 23.11.6 added REQUEST_KILL_JOBS; 23.11.7 fixed array scope.
    minimum = (23, 11, 7) if any("_" in jid for jid in job_ids) else (23, 11, 6)
    probes = (
        ("scancel", ["scancel", "--version"], r"\Aslurm ([^\n]+)\Z"),
        ("slurmctld", ["scontrol", "show", "config"], r"(?m)^[ \t]*SLURM_VERSION[ \t]*=[ \t]*([^\n]*)$"),
    )
    for component, cmd, pattern in probes:
        try:
            versions = re.findall(pattern, _checked_output(cmd))
        except _SlurmError as exc:
            raise _SlurmError(f"Refusing --pending: could not verify {component}: {exc}") from exc
        version = versions[0].strip() if len(versions) == 1 else ""
        match = re.fullmatch(r"([0-9]{2})\.([0-9]{2})\.([0-9]{1,3})", version)
        if not match or tuple(map(int, match.groups())) < minimum:
            required = ".".join(map(str, minimum))
            raise _SlurmError(f"Refusing --pending: need verified {component} >= {required}; got {version!r}.")


def _cancel_jobs(job_ids: List[str], job_names: Optional[Dict[str, str]] = None, *,
                 user: str, pending_only: bool = False):
    """Confirm and cancel a list of job IDs."""
    if not job_ids:
        console.print("[yellow]No jobs to cancel.[/yellow]")
        return

    if pending_only:
        _require_pending_rpc(job_ids)

    console.print(f"[bold red]You are about to cancel {len(job_ids)} job(s):[/bold red]")
    console.print(f"Owner: {user} | State: {'PENDING only' if pending_only else 'any'}", markup=False)
    for jid in job_ids:
        label = f"  - {jid}"
        if job_names and jid in job_names:
            label += f" ({job_names[jid]})"
        console.print(label, markup=False)

    confirm = questionary.confirm("Are you sure?").ask()
    if not confirm:
        console.print("[yellow]Cancellation aborted.[/yellow]")
        return

    cmd_cancel = ["scancel", "--ctld", "--user", user]
    if pending_only:
        cmd_cancel.append("--state=PENDING")
    _checked_output([*cmd_cancel, "--", *job_ids])
    console.print("[green]Cancellation request sent for matching jobs.[/green]")


def cancel(
    targets: Optional[List[str]] = None,
    user: Optional[str] = None,
    all_jobs: bool = False,
    pending_only: bool = False,
):
    """
    Cancel jobs. Direct mode if job IDs given, bulk mode with --all/--pending,
    interactive otherwise.
    """
    if targets and (all_jobs or pending_only):
        raise _SlurmError("Job IDs cannot be combined with --all or --pending.")
    if not pending_only and os.environ.get("SCANCEL_STATE"):
        raise _SlurmError("Refusing implicit SCANCEL_STATE; unset it and use --pending for a state-limited cancel.")
    if user is None:
        try:
            import pwd
            user = pwd.getpwuid(os.geteuid()).pw_name
        except (ImportError, AttributeError, KeyError, OSError) as exc:
            raise _SlurmError("Cannot resolve the effective UID's passwd identity; specify --user (-u).") from exc
    if not user or not user.strip():
        raise _SlurmError("--user (-u) requires a non-empty user.")
    if targets:
        _cancel_jobs(targets, user=user)
        return

    cmd = ["squeue", "-u", user, "-o", "%i|%P|%200j|%u|%t|%M|%D", "--noheader"]
    if pending_only:
        cmd.extend(["--local", "-t", "PD"])
    out = _checked_output(cmd)

    if not out.strip():
        if pending_only:
            console.print(f"[green]No pending jobs found for user {user}.[/green]")
        else:
            console.print(f"[green]No active jobs found for user {user}.[/green]")
        return

    choices = []
    job_map: Dict[str, str] = {}
    job_ids: List[str] = []

    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 7:
            continue
        jobid, partition, name, username, state, time_str, nodes = [p.strip() for p in parts]
        display_text = f"{jobid:<10} | {state:<10} | {partition:<10} | {name}"
        choices.append(questionary.Choice(display_text, value=jobid))
        job_map[jobid] = name
        job_ids.append(jobid)

    if not job_ids:
        if pending_only:
            console.print(f"[green]No pending jobs found for user {user}.[/green]")
        else:
            console.print(f"[green]No active jobs found for user {user}.[/green]")
        return

    if all_jobs or pending_only:
        _cancel_jobs(job_ids, job_map, user=user, pending_only=pending_only)
        return

    selected_job_ids = questionary.checkbox(
        "Select jobs to cancel (Enter to confirm):",
        choices=choices,
        style=questionary.Style([
            ('qmark', 'fg:#673ab7 bold'),
            ('question', 'bold'),
            ('answer', 'fg:#f44336 bold'),
            ('pointer', 'fg:#673ab7 bold'),
            ('highlighted', 'fg:#673ab7 bold'),
            ('selected', 'fg:#cc5454'),
            ('separator', 'fg:#cc5454'),
            ('instruction', ''),
            ('text', ''),
            ('disabled', 'fg:#858585 italic')
        ])
    ).ask()

    if not selected_job_ids:
        console.print("[yellow]No jobs selected.[/yellow]")
        return

    _cancel_jobs(selected_job_ids, job_map, user=user)


def queue(user: Optional[str] = None, all_users: bool = False, computer: bool = False):
    """
    Wrapper for `squeue` to show jobs.
    """
    # %i: JobID, %P: Partition, %j: Name, %u: User, %t: State, %M: Time, %D: Nodes, %R: Reason/NodeList, %V: SubmitTime
    # Use %200j to prevent truncation
    cmd = ["squeue", "-o", "%i|%P|%200j|%u|%t|%M|%D|%R|%V"]
    
    title = "All Jobs"
    if not all_users:
        if user is None:
            user = getpass.getuser()
        cmd.extend(["-u", user])
        title = f"Jobs for user: [bold gold1]{user}[/bold gold1]"
    
    out = _checked_output(cmd)

    lines = out.splitlines()
    if lines and "JOBID" in lines[0]:
        lines = lines[1:]
    
    if not lines:
        if computer:
            _print_rows(("JobID", "Partition", "Name", "User", "State", "Time", "Nodes", "Reason", "SubmitTime"), ())
        else:
            console.print(Panel(f"No jobs found for {user if user else 'all users'}.", title=title, border_style="green"))
        return

    if computer:
        rows = []
        for line in lines:
            parts = line.split("|")
            if len(parts) >= 9:
                rows.append([p.strip() for p in parts[:9]])
        _print_rows(("JobID", "Partition", "Name", "User", "State", "Time", "Nodes", "Reason", "SubmitTime"), rows)
        return

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan", expand=True)
    table.add_column("JobID", style="bold", no_wrap=True)
    table.add_column("Partition")
    table.add_column("Name", overflow="fold")
    table.add_column("User", style="yellow")
    table.add_column("State")
    table.add_column("Time")
    table.add_column("Nodes", justify="right")
    table.add_column("Reason / NodeList", style="dim")

    for line in lines:
        parts = line.split("|")
        if len(parts) < 9:
            continue
        
        jobid, partition, name, username, state, time_str, nodes, reason, submit_time_str = [p.strip() for p in parts]
        
        # Colorize state
        if state == "R": # Running
            state_style = "bold green"
            state_text = "RUNNING"
        elif state == "PD": # Pending
            state_style = "bold yellow"
            state_text = "PENDING"
        elif state == "CG": # Completing
            state_style = "bold blue"
            state_text = "COMPLETING"
        elif state == "CD": # Completed
            state_style = "green"
            state_text = "COMPLETED"
        elif state == "F": # Failed
            state_style = "red"
            state_text = "FAILED"
        elif state == "CA": # Cancelled
            state_style = "red"
            state_text = "CANCELLED"
        else:
            state_style = "white"
            state_text = state

        # Highligh reason if pending
        if state == "PD":
            reason_style = "yellow"
            
            # Calculate waiting time
            try:
                # squeue output example: 2023-10-27T10:00:00
                submit_time = datetime.fromisoformat(submit_time_str)
                delta = datetime.now() - submit_time
                
                days = delta.days
                seconds = delta.seconds
                hours = seconds // 3600
                minutes = (seconds % 3600) // 60
                sec = seconds % 60
                
                # Format: D-HH:MM:SS or HH:MM:SS matching slurm format
                if days > 0:
                    time_fmt = f"{days}-{hours:02d}:{minutes:02d}:{sec:02d}"
                else:
                    time_fmt = f"{hours:02d}:{minutes:02d}:{sec:02d}"
                    
                time_str = Text(time_fmt, style="yellow")
            except Exception:
                pass
        else:
            reason_style = "dim"

        table.add_row(
            jobid,
            partition,
            name,
            username,
            Text(state_text, style=state_style),
            time_str,
            nodes,
            Text(reason, style=reason_style)
        )

    # Print the table directly
    console.print(Panel(table, title=title, border_style="green"))

def history(user: Optional[str] = None, days: int = 3, all_users: bool = False, computer: bool = False):
    """
    Wrapper for `sacct` to show job history.
    """
    # -X: no steps
    # -o: output format
    # -P: parsable output (pipe separated)
    # Use JobName%200 to ensure full name
    cmd = ["sacct", "-X", "-P", "-o", "JobID,JobName%200,Partition,User,State,ExitCode,Start,End,Elapsed"]
    
    # Calculate start time
    start_date = datetime.now() - timedelta(days=days)
    cmd.extend(["-S", start_date.strftime("%Y-%m-%d")])

    title = f"Job History (Last {days} days)"
    if all_users:
        cmd.append("--allusers")
    else:
        if user is None:
            user = getpass.getuser()
        cmd.extend(["-u", user])
        title = f"Job History for user: [bold gold1]{user}[/bold gold1] (Last {days} days)"

    out = _checked_output(cmd)

    lines = out.splitlines()
    
    # Header check
    if not lines or "JobID" not in lines[0]:
        if computer:
            _print_rows(("JobID", "Name", "Partition", "User", "State", "ExitCode", "Start", "End", "Elapsed"), ())
        else:
            console.print(Panel(f"No job history found in the last {days} days.", title=title, border_style="blue"))
        return

    lines = lines[1:] # Skip header

    if not lines:
        if computer:
            _print_rows(("JobID", "Name", "Partition", "User", "State", "ExitCode", "Start", "End", "Elapsed"), ())
        else:
            console.print(Panel(f"No job history found in the last {days} days.", title=title, border_style="blue"))
        return

    rows = [line.strip().split("|")[:9] for line in lines]
    rows = [row for row in rows if len(row) == 9]
    rows.sort(key=lambda row: (row[7] in ("", "Unknown"), row[7]))
    if computer:
        _print_rows(("JobID", "Name", "Partition", "User", "State", "ExitCode", "Start", "End", "Elapsed"), rows)
        return

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan", expand=True)
    table.add_column("JobID", style="bold", no_wrap=True)
    table.add_column("Name", overflow="fold")
    table.add_column("Partition")
    table.add_column("User", style="yellow")
    table.add_column("State")
    table.add_column("ExitCode")
    table.add_column("Start")
    table.add_column("End")
    table.add_column("Elapsed")

    for row in rows:
        jobid, name, partition, username, state, exitcode, start, end, elapsed = row

        # Colorize state
        state_first = state.split()[0]
        
        if state_first == "COMPLETED":
            state_style = "green"
        elif state_first == "RUNNING":
            state_style = "bold green"
        elif state_first == "PENDING":
            state_style = "bold yellow"
        elif state_first in ["FAILED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL"]:
            state_style = "bold red"
        elif state_first.startswith("CANCELLED"):
            state_style = "red"
        else:
            state_style = "white"

        table.add_row(
            jobid,
            name,
            partition,
            username,
            Text(state, style=state_style),
            exitcode,
            start,
            end,
            elapsed
        )

    console.print(Panel(table, title=title, border_style="blue"))

def _parse_gpu_count(tres_per_node: str) -> int:
    """Extract GPU count from squeue %b (tres-per-node) field."""
    total = 0
    for entry in tres_per_node.split(","):
        match = re.fullmatch(r"(?:gres/)?gpu(?::[^:,]+)?:(\d+)", entry.strip())
        if match:
            total += int(match.group(1))
    return total


def usage(partition: Optional[str] = None, top_n: Optional[int] = None, computer: bool = False):
    """
    Show cluster resource usage grouped by user, sorted by GPU count.
    """
    cmd = ["squeue", "--noheader", "-o", "%u|%t|%D|%C|%b"]
    if partition:
        cmd.extend(["-p", partition])

    out = _checked_output(cmd)

    users: Dict[str, Dict[str, int]] = {}

    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 5:
            continue
        user, state, nodes_str, cpus_str, tres_per_node = [p.strip() for p in parts]

        if user not in users:
            users[user] = {"running": 0, "pending": 0, "nodes": 0, "gpus": 0, "cpus": 0}

        if state == "R":
            try:
                n_nodes = int(nodes_str)
                n_cpus = int(cpus_str)
            except ValueError:
                n_nodes = 0
                n_cpus = 0
            gpus_per_node = _parse_gpu_count(tres_per_node)
            users[user]["running"] += 1
            users[user]["nodes"] += n_nodes
            users[user]["cpus"] += n_cpus
            users[user]["gpus"] += gpus_per_node * n_nodes
        elif state == "PD":
            users[user]["pending"] += 1

    if not users:
        if computer:
            _print_rows(("Rank", "User", "Running", "GPUs", "Nodes", "CPUs", "Pending"), ())
        else:
            msg = "No jobs found."
            if partition:
                msg = f"No jobs found in partition '{partition}'."
            console.print(f"[green]{msg}[/green]")
        return

    sorted_users = sorted(users.items(), key=lambda x: (x[1]["gpus"], x[1]["nodes"]), reverse=True)

    if top_n is not None and top_n > 0:
        sorted_users = sorted_users[:top_n]

    totals = {"running": 0, "pending": 0, "nodes": 0, "gpus": 0, "cpus": 0}
    for _, d in users.items():
        for k in totals:
            totals[k] += d[k]

    if computer:
        rows = [
            (rank, user, d["running"], d["gpus"], d["nodes"], d["cpus"], d["pending"])
            for rank, (user, d) in enumerate(sorted_users, 1)
        ]
        _print_rows(("Rank", "User", "Running", "GPUs", "Nodes", "CPUs", "Pending"), rows)
        return

    table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan", expand=True)
    table.add_column("#", justify="right", style="dim", no_wrap=True)
    table.add_column("User", style="bold yellow")
    table.add_column("Running", justify="right")
    table.add_column("GPUs", justify="right", style="bold")
    table.add_column("Nodes", justify="right")
    table.add_column("CPUs", justify="right")
    table.add_column("Pending", justify="right", style="dim")

    for rank, (user, d) in enumerate(sorted_users, 1):
        table.add_row(
            str(rank),
            user,
            str(d["running"]),
            str(d["gpus"]),
            str(d["nodes"]),
            str(d["cpus"]),
            str(d["pending"]),
        )

    title_parts = [f"Running: {totals['running']} jobs",
                   f"{totals['gpus']} GPUs",
                   f"{totals['nodes']} nodes"]
    if totals["pending"] > 0:
        title_parts.append(f"Pending: {totals['pending']}")
    subtitle = f"{len(users)} users"
    if partition:
        subtitle += f" | partition: {partition}"
    if top_n is not None and top_n < len(users):
        subtitle += f" | showing top {top_n}"
    title = f"Cluster Usage ({' | '.join(title_parts)})"

    console.print(Panel(table, title=title, subtitle=subtitle, border_style="blue"))


def pending(user: Optional[str] = None, top_n: int = 10, computer: bool = False):
    """
    Show top pending jobs sorted by priority for all users and the current user.
    """
    current_user = user or getpass.getuser()

    cmd = [
        "squeue", "-t", "PD", "--sort=-Q",
        "--noheader", "-o", "%Q|%i|%P|%200j|%u|%M|%D|%R|%V",
    ]
    out = _checked_output(cmd)

    rows_all = []
    rows_me = []
    for line in out.splitlines():
        parts = line.split("|")
        if len(parts) < 9:
            continue
        priority, jobid, partition, name, username, time_str, nodes, reason, submit_time_str = [
            p.strip() for p in parts
        ]
        row = (priority, jobid, partition, name, username, time_str, nodes, reason, submit_time_str)
        rows_all.append(row)
        if username == current_user:
            rows_me.append(row)

    def _build_table(rows, limit):
        table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan", expand=True)
        table.add_column("#", justify="right", style="dim", no_wrap=True)
        table.add_column("Priority", justify="right", style="bold magenta")
        table.add_column("JobID", style="bold", no_wrap=True)
        table.add_column("Partition")
        table.add_column("Name", overflow="fold")
        table.add_column("User", style="yellow")
        table.add_column("Wait Time")
        table.add_column("Nodes", justify="right")
        table.add_column("Reason", style="dim")

        for rank, (priority, jobid, partition, name, username, time_str, nodes, reason, submit_time_str) in enumerate(rows[:limit], 1):
            try:
                submit_time = datetime.fromisoformat(submit_time_str)
                delta = datetime.now() - submit_time
                days = delta.days
                seconds = delta.seconds
                hours = seconds // 3600
                minutes = (seconds % 3600) // 60
                sec = seconds % 60
                if days > 0:
                    wait_str = f"{days}-{hours:02d}:{minutes:02d}:{sec:02d}"
                else:
                    wait_str = f"{hours:02d}:{minutes:02d}:{sec:02d}"
            except Exception:
                wait_str = time_str or "N/A"

            table.add_row(
                str(rank),
                priority,
                jobid,
                partition,
                name,
                username,
                Text(wait_str, style="yellow"),
                nodes,
                Text(reason, style="yellow"),
            )
        return table

    total_all = len(rows_all)
    total_me = len(rows_me)

    if computer:
        rows = []
        for scope, pending_rows in (("all", rows_all), (current_user, rows_me)):
            for rank, row in enumerate(pending_rows[:top_n], 1):
                priority, jobid, partition, name, username, time_str, nodes, reason, submit_time = row
                rows.append((scope, rank, priority, jobid, partition, name, username, time_str, nodes, reason, submit_time))
        _print_rows(
            ("Scope", "Rank", "Priority", "JobID", "Partition", "Name", "User", "Time", "Nodes", "Reason", "SubmitTime"),
            rows,
        )
        return

    # All users table
    title_all = f"Top Pending Jobs — All Users (showing {min(top_n, total_all)}/{total_all})"
    if total_all == 0:
        console.print(Panel("[green]No pending jobs in the cluster.[/green]", title=title_all, border_style="blue"))
    else:
        console.print(Panel(_build_table(rows_all, top_n), title=title_all, border_style="blue"))

    # Current user table
    title_me = f"Top Pending Jobs — [bold gold1]{current_user}[/bold gold1] (showing {min(top_n, total_me)}/{total_me})"
    if total_me == 0:
        console.print(Panel(f"[green]No pending jobs for {current_user}.[/green]", title=title_me, border_style="green"))
    else:
        console.print(Panel(_build_table(rows_me, top_n), title=title_me, border_style="green"))


def main(argv: Optional[Sequence[str]] = None, prog: str = "ks"):
    parser = argparse.ArgumentParser(prog=prog, description="kiui slurm utilities")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # Info command
    info_parser = sub.add_parser("info", aliases=["i"], help="Show cluster node and partition information (sinfo), or node details if name provided.")
    info_parser.add_argument("target", nargs="?", help="Node Name (optional). If provided, shows details for that node.")

    # Job command
    job_parser = sub.add_parser("job", aliases=["j"], help="Show detailed information for a job ID or job name using `scontrol show job`.")
    job_parser.add_argument("target", help="Job ID or Name.")

    # Queue command
    q_parser = sub.add_parser("queue", aliases=["q"], help="Show jobs (squeue)")
    q_scope = q_parser.add_mutually_exclusive_group()
    q_scope.add_argument("--all", "-a", action="store_true", help="Show jobs from all users")
    q_scope.add_argument("--user", "-u", type=str, help="Show jobs from specific user")

    # History command
    h_parser = sub.add_parser("history", aliases=["h"], help="Show job history (sacct)")
    h_parser.add_argument("--days", "-d", type=int, default=3, help="Number of days to look back (default: 3)")
    h_scope = h_parser.add_mutually_exclusive_group()
    h_scope.add_argument("--all", "-a", action="store_true", help="Show jobs from all users")
    h_scope.add_argument("--user", "-u", type=str, help="Show jobs from specific user")

    # Log command
    l_parser = sub.add_parser("log", aliases=["l"], help="Show job logs (per-rank training log by default)")
    l_parser.add_argument("target", nargs="?", help="Job ID or Name")
    l_parser.add_argument("--lines", "-n", type=int, default=100, help="Output the last N lines (default: 100)")
    l_parser.add_argument("--all", "-a", action="store_true", help="Output all lines")
    l_parser.add_argument("--follow", "-f", action="store_true", help="Stream the log (tail -f)")
    l_parser.add_argument("--rank", "-r", type=int, default=0, help="Show log_<rank>.txt for this rank (default: 0)")
    l_parser.add_argument("--batch", "-b", action="store_true", help="Show the raw sbatch shell log (job.out)")
    l_parser.add_argument("--aps", action="store_true", help="Show the unified all-rank APS log")
    l_parser.add_argument("--stderr", "-e", action="store_true", help="Show the sbatch stderr log (job.err); per-rank logs already combine stdout+stderr")
    l_parser.add_argument("--user", "-u", type=str, help="Show jobs from specific user (interactive mode only)")

    # Cancel command
    c_parser = sub.add_parser("cancel", aliases=["c"], help="Cancel jobs (interactive if no IDs given)")
    c_parser.add_argument("targets", nargs="*", help="Job ID(s) to cancel directly (interactive if omitted)")
    c_parser.add_argument("--user", "-u", type=str, help="Show/cancel jobs from specific user")
    c_group = c_parser.add_mutually_exclusive_group()
    c_group.add_argument("--all", "-a", action="store_true", help="Cancel all active jobs for the selected user")
    c_group.add_argument("--pending", "-p", action="store_true", help="Cancel all pending jobs for the selected user")

    # Pending command
    p_parser = sub.add_parser("pending", aliases=["p"], help="Show top pending jobs sorted by priority")
    p_parser.add_argument("--top", "-n", type=int, default=10, help="Number of top jobs to show (default: 10)")
    p_parser.add_argument("--user", "-u", type=str, help="Override current user for the per-user table")

    # Usage command
    u_parser = sub.add_parser("usage", aliases=["u"], help="Show cluster resource usage by user")
    u_parser.add_argument("--top", "-n", type=int, default=None, help="Show only the top N users")
    u_parser.add_argument("--partition", "-p", type=str, default=None, help="Filter by partition")

    command_parsers = (info_parser, job_parser, q_parser, h_parser, l_parser, c_parser, p_parser, u_parser)
    for command_parser in command_parsers:
        command_parser.add_argument(
            "--computer", "-c", action="store_true",
            help="Print plain tab-separated rows without ANSI styling or table formatting",
        )

    args = parser.parse_args(list(argv) if argv is not None else None)

    global console
    previous_console = console
    try:
        if args.computer:
            # Only TSV rows (or streamed log data) belong on stdout.
            console = Console(stderr=True, no_color=True, force_terminal=False)
        _dispatch(args)
    except _SlurmError as exc:
        parser.exit(1, f"{prog}: {exc}\n")
    finally:
        console = previous_console


def _dispatch(args):
    if args.cmd in ["info", "i"]:
        if args.target:
            node_details(args.target, computer=args.computer)
        else:
            info(computer=args.computer)
    elif args.cmd in ["job", "j"]:
        job_details(args.target, computer=args.computer)
    elif args.cmd in ["queue", "q"]:
        queue(user=args.user, all_users=args.all, computer=args.computer)
    elif args.cmd in ["history", "h"]:
        history(user=args.user, days=args.days, all_users=args.all, computer=args.computer)
    elif args.cmd in ["log", "l"]:
        log_output(args.target, num_lines=args.lines, show_all=args.all, show_stderr=args.stderr, user=args.user, rank=args.rank, batch=args.batch, aps=args.aps, follow=args.follow, computer=args.computer)
    elif args.cmd in ["cancel", "c"]:
        cancel(targets=args.targets or None, user=args.user, all_jobs=args.all, pending_only=args.pending)
    elif args.cmd in ["pending", "p"]:
        pending(user=args.user, top_n=args.top, computer=args.computer)
    elif args.cmd in ["usage", "u"]:
        usage(partition=args.partition, top_n=args.top, computer=args.computer)

if __name__ == "__main__":
    main()
