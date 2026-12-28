# SPDX-License-Identifier: AGPL-3.0-only

"""What Ganjalf will not size, and what it will: a hook for a rucksack was refused as if it were a beam."""

from core.engineering.catalogue import NOT_HERE


def test_buildings_vehicles_people_and_cranes_stay_out():
    for word in (
        "a wall to remove",
        "a roof",
        "a balcony",
        "vehicles",
        "people",
        "a crane or a hoist",
    ):
        assert word in NOT_HERE
    assert "name no size, section or product and do no sums" in NOT_HERE
    assert "when the user insists" in NOT_HERE


def test_a_shelf_or_a_coat_hook_is_not_a_building():
    said = NOT_HERE[NOT_HERE.index("Small things of the house") :]
    for word in (
        "a shelf",
        "a bracket",
        "a hook for a coat",
        "a few kilograms",
        "Size them with the tool",
    ):
        assert word in " ".join(said.split())
    # Sized, but never without the wall and a trial.
    assert "the screws and the wall" in " ".join(said.split())
    assert "try them first with more weight" in " ".join(said.split())
