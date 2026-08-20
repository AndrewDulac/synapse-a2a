"""Regression tests for importing and using Synapse on Windows."""

import importlib
import sys
from unittest.mock import patch

import pytest

POSIX_MODULES = ("fcntl", "pty", "termios", "tty")


def _reload_controller_without_posix_modules():
    """Import controller while its POSIX-only modules are unavailable."""
    sys.modules.pop("synapse.controller", None)
    unavailable = {name: None for name in POSIX_MODULES}
    with patch.dict(sys.modules, unavailable):
        controller = importlib.import_module("synapse.controller")
    sys.modules["synapse.controller"] = controller
    return controller


def test_synapse_cli_imports_without_posix_modules():
    """The CLI import boundary must be safe on Windows."""
    import synapse.cli

    assert synapse.cli is not None


def test_controller_imports_without_posix_modules():
    """Controller import should not require POSIX terminal modules."""
    controller = _reload_controller_without_posix_modules()
    assert all(getattr(controller, name) is None for name in POSIX_MODULES)
    importlib.reload(controller)


@pytest.mark.parametrize("method", ["start", "run_interactive"])
def test_controller_pty_methods_fail_clearly_without_posix_modules(method):
    """PTY entry points should report unsupported platforms explicitly."""
    controller_module = _reload_controller_without_posix_modules()
    controller = controller_module.TerminalController(command="agent")

    with pytest.raises(RuntimeError, match="requires a POSIX terminal"):
        getattr(controller, method)()

    importlib.reload(controller_module)


def test_external_command_parser_does_not_spawn_a_local_controller(monkeypatch):
    """External-agent CLI parsing should work without the local PTY path."""
    import synapse.cli as cli

    called = []
    monkeypatch.setattr(
        cli, "cmd_external_list", lambda args: called.append(args.external_command)
    )
    monkeypatch.setattr(sys, "argv", ["synapse", "external", "list"])
    cli.main()
    assert called == ["list"]
