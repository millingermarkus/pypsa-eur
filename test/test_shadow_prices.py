# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""Tests for storing and summarising shadow prices of solved networks."""

import pandas as pd
import pypsa
import pytest

from scripts.make_summary import (
    calculate_component_shadow_prices,
    calculate_global_constraint_shadow_prices,
    calculate_nodal_weighted_prices,
)
from scripts.solve_network import store_unassigned_duals


@pytest.fixture
def n(tmp_path):
    """
    Two snapshots of 2 hours each. Cheap biomass is limited by e_sum_max and a
    custom cap, cheap wind by p_nom_max, so all limits bind.
    """
    n = pypsa.Network()
    n.set_snapshots(pd.date_range("2050-01-01", periods=2, freq="2h"))
    n.snapshot_weightings.loc[:, :] = 2.0

    n.add("Bus", "AC", carrier="AC")
    n.add("Bus", "solid biomass", carrier="solid biomass")
    n.add("Load", "demand", bus="AC", p_set=[10, 20])
    n.add("Generator", "backup", bus="AC", p_nom=100, marginal_cost=100)
    n.add(
        "Generator",
        "wind",
        bus="AC",
        carrier="onwind",
        p_nom_extendable=True,
        p_nom_max=4,
        capital_cost=1,
    )
    n.add(
        "Generator",
        "forest residues",
        bus="solid biomass",
        carrier="solid biomass",
        p_nom=100,
        e_sum_max=20,
        marginal_cost=5,
    )
    n.add(
        "Link",
        "biomass power",
        bus0="solid biomass",
        bus1="AC",
        carrier="solid biomass to electricity",
        p_nom=100,
        efficiency=0.5,
    )

    def custom(n, sns):
        p = n.model["Generator-p"].loc[:, ["forest residues"]]
        lhs = (p * n.snapshot_weightings.generators).sum()
        n.model.add_constraints(lhs <= 16, name="solid_biomass_limit")

    n.optimize(solver_name="highs", extra_functionality=custom)
    store_unassigned_duals(n)

    # stored duals survive saving
    fn = tmp_path / "solved.nc"
    n.export_to_netcdf(fn)
    return pypsa.Network(fn)


def test_custom_constraint_dual_stored(n):
    gc = n.global_constraints
    assert gc.at["solid_biomass_limit", "type"] == "custom"
    # biomass power replaces backup at 100 EUR/MWh_el, i.e. 50 EUR/MWh biomass,
    # minus the 5 EUR/MWh fuel cost
    assert gc.at["solid_biomass_limit", "mu"] == pytest.approx(-45)


def test_component_scalar_duals_stored(n):
    # wind's potential binds: its value is the avoided backup cost minus capex
    assert n.generators.at["wind", "mu_p_nom_upper"] != 0
    assert "mu_e_sum_max" in n.generators.columns


def test_global_constraint_shadow_prices(n):
    s = calculate_global_constraint_shadow_prices(n)
    assert s.loc[("custom", "solid_biomass_limit")] == pytest.approx(-45)


def test_component_shadow_prices(n):
    s = calculate_component_shadow_prices(n)
    attrs = s.index.get_level_values("attribute")
    assert "mu_p_nom_upper" in attrs
    assert s.loc[("Generator", "mu_p_nom_upper", "onwind", "wind")] != 0


def test_nodal_weighted_prices(n):
    s = calculate_nodal_weighted_prices(n)
    # electricity price is set by the backup generator in both snapshots
    assert s.loc[("AC", "AC")] == pytest.approx(100)
    # biomass bus has no load, but is weighted by the withdrawal of the link
    assert s.loc[("solid biomass", "solid biomass")] == pytest.approx(50)
