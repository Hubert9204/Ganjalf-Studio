# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a step of a plan has the calculations and the simulators the chat has (core/plugins/agent_toolset.py)."""

from __future__ import annotations

import pytest

from core.creative.cad import install as cad_install
from core.plugins import agent_toolset, agents

BUILDER = next(a for a in agents.BUILT_IN_AGENTS if a["id"] == "general-purpose")
REVIEWER = next(a for a in agents.BUILT_IN_AGENTS if a["id"] == "reviewer")
EXPLORE = next(a for a in agents.BUILT_IN_AGENTS if a["id"] == "explore")


@pytest.fixture(autouse = True)
def _cad_there(monkeypatch):
    monkeypatch.setattr(cad_install, "installed", lambda: "1")


def _names(agent, task, folder):
    return [
        tool["function"]["name"]
        for tool in agent_toolset.engineering_tools(agent, task, str(folder))
    ]


@pytest.mark.parametrize(
    "task, wanted",
    [
        ("Simula il filtro RC passa basso e misura la frequenza di taglio", "simulate_circuit"),
        ("Write the Verilog of a BCD counter and its testbench", "simulate_digital"),
        ("Calcola le perdite di carico del tubo da 50 mm lungo 30 metri", "calculate"),
        ("Modella la staffa e prepara il file STL per la stampa 3D", "creative_cad"),
        ("Scrivi il firmware per Arduino Uno che legge il sensore", "build_firmware"),
    ],
)
def test_a_step_has_the_tool_its_task_is_about(tmp_path, task, wanted):
    names = _names(BUILDER, task, tmp_path)
    assert wanted in names
    assert len(names) == len(set(names))


def test_a_step_about_something_else_is_not_loaded_with_them(tmp_path):
    assert _names(BUILDER, "Traduci il README in inglese e correggi i refusi", tmp_path) == []


def test_the_reviewer_may_redo_a_figure_and_write_nothing(tmp_path):
    names = _names(
        REVIEWER, "Controlla il circuito e calcola di nuovo la tensione del partitore", tmp_path
    )
    assert names == ["calculate"]


def test_who_only_reads_or_has_its_own_tools_gets_none(tmp_path):
    task = "Simula il circuito e calcola la corrente"
    assert _names(EXPLORE, task, tmp_path) == []
    assert _names({"id": "mine:writer", "tools": ["Read", "Write"]}, task, tmp_path) == []


def test_in_a_creative_project_the_3d_tool_is_not_given_twice(tmp_path, monkeypatch):
    from core.creative.apps import service
    monkeypatch.setattr(service, "offered", lambda workdir: True)
    assert "creative_cad" not in _names(BUILDER, "Prepara il file STL per la stampa 3D", tmp_path)
