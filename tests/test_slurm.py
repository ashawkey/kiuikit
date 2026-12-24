"""CLI regressions; no test may launch a Slurm command."""

import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kiui import __main__ as cli
from kiui import slurm


@pytest.fixture(autouse=True)
def run(monkeypatch):
    mock = Mock(side_effect=AssertionError("unexpected subprocess"))
    monkeypatch.setattr(slurm.subprocess, "run", mock)
    monkeypatch.setattr(slurm.getpass, "getuser", lambda: "alice")
    monkeypatch.setattr(slurm.os, "geteuid", lambda: 1234, raising=False)
    monkeypatch.setitem(sys.modules, "pwd", Mock(getpwuid=Mock(return_value=SimpleNamespace(pw_name="alice"))))
    for key in ("SLURM_CLUSTERS", "SCANCEL_INTERACTIVE", "SCANCEL_SIBLING", "SCANCEL_STATE"):
        monkeypatch.delenv(key, raising=False)
    return mock


def result(stdout="", *, rc=0, stderr=""):
    return subprocess.CompletedProcess([], rc, stdout, stderr)


def answer(monkeypatch, prompt, value):
    monkeypatch.setattr(slurm.questionary, prompt, Mock(return_value=Mock(ask=lambda: value)))


@pytest.mark.parametrize("flags,owner,state", [
    (["--pending"], "alice", ["--state=PENDING"]),
    (["--all", "-u", "bob"], "bob", []),
    ([], "alice", []),  # interactive selection
])
def test_cancel_keeps_confirmed_ids_and_filters(run, monkeypatch, capsys, flags, owner, state):
    probes = [result("slurm 23.11.6"), result("SLURM_VERSION = 23.11.6")] if state else []
    run.side_effect = [result(f"17|batch|train|{owner}|PD|0:00|1\n18|batch|eval|{owner}|PD|0:00|1"), *probes, result()]
    answer(monkeypatch, "checkbox", ["18"])
    answer(monkeypatch, "confirm", True)
    slurm.main(["c", *flags])
    query, *checks, cancel = [call.args[0] for call in run.call_args_list]
    assert checks == ([["scancel", "--version"], ["scontrol", "show", "config"]] if state else [])
    assert ("--local" in query) == bool(state)
    scope = capsys.readouterr().out
    assert f"Owner: {owner} | State: {'PENDING only' if state else 'any'}" in scope
    assert query[:3] == ["squeue", "-u", owner]
    assert ("PD" in query) == bool(state)
    ids = ["17", "18"] if flags else ["18"]
    assert cancel == ["scancel", "--ctld", "--user", owner, *state, "--", *ids]


def test_direct_cancel_keeps_owner_and_never_retries(run, monkeypatch, capsys):
    answer(monkeypatch, "confirm", True)
    run.side_effect = [result(rc=1, stderr="unsupported filter")]
    with pytest.raises(SystemExit) as ex:
        cli.main(["slurm", "cancel", "123", "-u", "bob", "--computer"])
    assert ex.value.code != 0
    assert run.call_count == 1
    assert run.call_args.args[0] == ["scancel", "--ctld", "--user", "bob", "--", "123"]
    out, err = capsys.readouterr()
    assert out == ""
    assert "scancel" in err and "unsupported filter" in err


@pytest.mark.parametrize("args", [["c", "123", "--pending"], ["c", "--all", "123"], ["c", "--user", "", "123"], ["h", "-a", "-u", "bob"]])
def test_contradictory_or_empty_scope_is_rejected(run, capsys, args):
    with pytest.raises(SystemExit) as ex:
        slurm.main(args)
    assert ex.value.code != 0
    run.assert_not_called()
    out, err = capsys.readouterr()
    assert not out and err


def test_empty_pending_snapshot_does_not_cancel(run):
    run.side_effect = [result()]
    slurm.main(["c", "--pending", "-u", "bob"])
    assert run.call_count == 1
    assert run.call_args.args[0][:3] == ["squeue", "-u", "bob"]


def test_no_cancel_after_declined_confirmation(run, monkeypatch):
    answer(monkeypatch, "confirm", False)
    slurm.main(["c", "123"])
    run.assert_not_called()


def pending_snapshot(jid):
    return result(f"{jid}|batch|train|alice|PD|0:00|1")


@pytest.mark.parametrize("client,controller,jid", [
    ("slurm 23.11.5", None, "17"),  # knows --ctld, but filters on the client
    ("unknown", None, "17"),
    ("slurm 24.05.1rc1", None, "17"),
    ("slurm 24.05.1", "SLURM_VERSION = 23.11.5", "17"),
    ("slurm 24.05.1", "other = 25.11.0", "17"),
    ("slurm 24.05.1", "SLURM_VERSION = 24.11.0\nSLURM_VERSION = 23.02.0", "17"),
    ("slurm 24.05.1", "SLURM_VERSION = unknown", "17"),
    ("slurm 23.11.6", None, "17_2"),  # array scope fix is in .7
    ("slurm 24.05.1", "SLURM_VERSION = 23.11.6", "17_[1-4]"),
])
def test_pending_refuses_unverified_versions(run, monkeypatch, capsys, client, controller, jid):
    run.side_effect = [pending_snapshot(jid), result(client)] + ([result(controller)] if controller else [])
    confirm = Mock(side_effect=AssertionError("must refuse before confirmation"))
    monkeypatch.setattr(slurm.questionary, "confirm", confirm)
    with pytest.raises(SystemExit) as ex:
        cli.main(["slurm", "cancel", "--pending", "--computer"])
    assert ex.value.code != 0
    out, err = capsys.readouterr()
    assert not out and "Refusing --pending" in err
    assert [call.args[0] for call in run.call_args_list[1:]] == (
        [["scancel", "--version"]] + ([["scontrol", "show", "config"]] if controller else []))
    confirm.assert_not_called()


def test_cancel_rejects_implicit_state_filter(run, monkeypatch, capsys):
    monkeypatch.setenv("SCANCEL_STATE", "PENDING")
    with pytest.raises(SystemExit) as ex:
        slurm.main(["c", "17"])
    assert ex.value.code != 0
    assert "SCANCEL_STATE" in capsys.readouterr().err
    run.assert_not_called()


def test_failed_pending_rpc_is_not_retried(run, monkeypatch, capsys):
    run.side_effect = [pending_snapshot("17"), result("slurm 24.11.3"), result("SLURM_VERSION = 24.11.3"),
                       result(rc=1, stderr="RPC unavailable")]
    answer(monkeypatch, "confirm", True)
    with pytest.raises(SystemExit) as ex:
        slurm.main(["c", "--pending", "--computer"])
    assert ex.value.code != 0
    out, err = capsys.readouterr()
    assert not out and "RPC unavailable" in err
    assert run.call_count == 4
    assert run.call_args.args[0] == ["scancel", "--ctld", "--user", "alice", "--state=PENDING", "--", "17"]


def test_pending_refuses_failed_controller_probe(run, capsys):
    run.side_effect = [pending_snapshot("17"), result("slurm 24.11.3"), result(rc=1, stderr="denied")]
    with pytest.raises(SystemExit) as ex:
        slurm.main(["c", "-p"])
    assert ex.value.code != 0
    assert "could not verify slurmctld" in capsys.readouterr().err
    assert run.call_count == 3


def test_pending_array_after_fix_uses_one_scoped_cancel(run, monkeypatch):
    jid = "17_[1-4,9]"
    run.side_effect = [pending_snapshot(jid), result("slurm 24.11.3"),
                       result("ClusterName = mock\nSLURM_VERSION           = 23.11.7"), result()]
    answer(monkeypatch, "confirm", True)
    slurm.main(["c", "-p"])
    assert run.call_args.args[0] == ["scancel", "--ctld", "--user", "alice", "--state=PENDING", "--", jid]


@pytest.mark.parametrize("jid,overrides", [("17.1", {}), ("67108864", {}), ("17_[1-...", {}),
                                          ("17", {"SCANCEL_INTERACTIVE": "1"}), ("17", {"SLURM_CLUSTERS": "a,b"})])
def test_pending_refuses_other_rpc_paths(run, monkeypatch, capsys, jid, overrides):
    for key, value in overrides.items():
        monkeypatch.setenv(key, value)
    run.side_effect = [pending_snapshot(jid)]
    with pytest.raises(SystemExit) as ex:
        slurm.main(["c", "-p"])
    assert ex.value.code != 0
    assert "Refusing --pending" in capsys.readouterr().err
    assert run.call_count == 1


def test_direct_cancel_defaults_to_effective_uid_not_environment(run, monkeypatch, capsys):
    for key in ("USER", "LOGNAME", "SCANCEL_USER"):
        monkeypatch.setenv(key, "wrong")
    monkeypatch.setattr(slurm.getpass, "getuser", Mock(side_effect=AssertionError("untrusted login name")))
    run.side_effect = [result()]

    def confirm(_):
        preview = capsys.readouterr().out
        assert "Owner: alice | State: any" in preview and "17" in preview
        return Mock(ask=lambda: True)

    monkeypatch.setattr(slurm.questionary, "confirm", confirm)
    slurm.main(["c", "17"])
    sys.modules["pwd"].getpwuid.assert_called_once_with(1234)
    assert run.call_args.args[0] == ["scancel", "--ctld", "--user", "alice", "--", "17"]


@pytest.mark.parametrize("args", [["17"], [], ["--all"], ["--pending"]])
def test_unmapped_uid_requires_explicit_owner(run, capsys, args):
    sys.modules["pwd"].getpwuid.side_effect = KeyError(1234)
    with pytest.raises(SystemExit) as ex:
        slurm.main(["c", *args])
    assert ex.value.code != 0
    assert "--user (-u)" in capsys.readouterr().err
    run.assert_not_called()


def test_explicit_owner_works_without_passwd_or_version_probes(run, monkeypatch):
    sys.modules["pwd"].getpwuid.side_effect = KeyError(1234)
    run.side_effect = [result()]
    answer(monkeypatch, "confirm", True)
    slurm.main(["c", "-u", "bob", "17"])
    sys.modules["pwd"].getpwuid.assert_not_called()
    assert run.call_count == 1
    assert run.call_args.args[0] == ["scancel", "--ctld", "--user", "bob", "--", "17"]


def test_usage_counts_gpu_items_per_node(run, capsys):
    run.side_effect = [result("alice|R|2|8|gres/gpu:3090:2,gpu:a100:1,gres/mps:100\n"
                              "bob|R|1|4|gres/gpu:4\ncarol|R|1|4|N/A\nalice|PD|1|2|gpu:8")]
    slurm.main(["u", "-c"])
    out, err = capsys.readouterr()
    assert not err
    assert out.splitlines()[1:] == ["1\talice\t1\t6\t2\t8\t1", "2\tbob\t1\t4\t1\t4\t0", "3\tcarol\t1\t0\t1\t4\t0"]


@pytest.mark.parametrize("args,command", [(["q"], "squeue"), (["h"], "sacct"), (["i"], "sinfo"),
                                          (["i", "node1"], "scontrol"), (["p"], "squeue"),
                                          (["u"], "squeue"), (["l"], "squeue"), (["c"], "squeue")])
def test_required_query_failure_is_not_empty_data(run, capsys, args, command):
    run.side_effect = [result(rc=1, stderr="controller unavailable")]
    with pytest.raises(SystemExit) as ex:
        cli.main(["slurm", *args, "--computer"])
    assert ex.value.code != 0
    out, err = capsys.readouterr()
    assert out == ""
    assert "kiui slurm" in err and command in err and "controller unavailable" in err


@pytest.mark.parametrize("entry,args", [(slurm.main, ["q", "-c"]), (cli.main, ["slurm", "queue", "--computer"])])
def test_empty_queue_is_successful_tsv(run, capsys, entry, args):
    run.side_effect = [result("JOBID|PARTITION|NAME|USER|ST|TIME|NODES|NODELIST(REASON)|SUBMIT_TIME")]
    entry(args)
    out, err = capsys.readouterr()
    assert out.splitlines() == ["JobID\tPartition\tName\tUser\tState\tTime\tNodes\tReason\tSubmitTime"]
    assert not err


@pytest.mark.parametrize("error,diagnostic", [(FileNotFoundError(), "not found"), (subprocess.TimeoutExpired("squeue", 30), "timeout")])
def test_missing_or_timed_out_command(run, capsys, error, diagnostic):
    run.side_effect = error
    with pytest.raises(SystemExit) as ex:
        slurm.main(["queue"])
    assert ex.value.code != 0
    out, err = capsys.readouterr()
    assert not out and diagnostic in err


def test_failed_summary_does_not_report_zero_nodes(run, capsys):
    run.side_effect = [result("batch|up|infinite|1|idle|n1"), result(rc=1, stderr="summary failed")]
    with pytest.raises(SystemExit) as ex:
        slurm.main(["i"])
    assert ex.value.code != 0
    out, err = capsys.readouterr()
    assert "Total: 0" not in out and "summary failed" in err


@pytest.mark.parametrize("args,first,failed_command", [
    (["i", "n1"], result("NodeName=n1 State=IDLE"), "squeue"),
    (["j", "17"], result(rc=1, stderr="invalid job id"), "sacct"),
])
def test_failed_secondary_query_has_no_partial_tsv(run, capsys, args, first, failed_command):
    run.side_effect = [first, result(rc=1, stderr="unavailable")]
    with pytest.raises(SystemExit) as ex:
        slurm.main([*args, "--computer"])
    assert ex.value.code != 0
    out, err = capsys.readouterr()
    assert not out and failed_command in err and "unavailable" in err


def test_historical_job_fallback_can_succeed(run, capsys):
    run.side_effect = [result(rc=1, stderr="invalid job id"), result("JobID|State\n17|COMPLETED")]
    slurm.main(["j", "17", "-c"])
    out, err = capsys.readouterr()
    assert "17\tsacct\tState\tCOMPLETED" in out and not err


@pytest.mark.parametrize("args,scope", [([], ["-u", "alice"]), (["-u", "bob"], ["-u", "bob"]), (["-a"], ["--allusers"])])
def test_history_scope(run, args, scope):
    run.side_effect = [result()]
    slurm.main(["h", *args, "-c"])
    cmd = run.call_args.args[0]
    assert cmd[0] == "sacct" and cmd[-len(scope):] == scope
