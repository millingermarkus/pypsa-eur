# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT

"""Tests for solid biomass imports from a world supply curve."""

from pathlib import Path

import numpy as np
import pandas as pd
import pypsa
import pytest
from pydantic import ValidationError

from scripts.lib.validation.config.sector import _SolidBiomassImportConfig
from scripts.prepare_sector_network import (
    add_global_biomass_import_tiers,
    global_biomass_import_tiers,
)

CURVES = Path("data/gtm_biomass/import_supply_curves.csv")


@pytest.fixture
def curves():
    return pd.DataFrame(
        {
            "option": "a",
            "year": [2030, 2030, 2040],
            "tier": [1, 2, 1],
            "supply_million_m3": [100.0, 50.0, 200.0],
            "price_usd2010_per_m3": [48.0, 96.0, 48.0],
            "emissions_tco2_per_m3": [-0.48, 0.96, 0.0],
        }
    )


@pytest.fixture
def config():
    return {
        "option": "a",
        "import_share": {2030: 0.1, 2040: 0.0},
        "energy_density": 2.0,
        "usd_to_eur": 0.5,
        "supply_chain_cost": 3.0,
    }


def test_tiers_convert_units(curves, config):
    tiers = global_biomass_import_tiers(curves, config, 2030, nyears=0.5)
    assert tiers.amount.tolist() == pytest.approx([10e6, 5e6])
    assert tiers.price.tolist() == pytest.approx([15, 27])
    assert tiers.emissions.tolist() == pytest.approx([-0.24, 0.48])


def test_zero_share_disables_year(curves, config):
    assert global_biomass_import_tiers(curves, config, 2040).empty


def test_scalar_share(curves, config):
    tiers = global_biomass_import_tiers(curves, config | {"import_share": 0.5}, 2040)
    assert tiers.amount.tolist() == pytest.approx([200e6])


@pytest.mark.parametrize("change, year", [({"option": "b"}, 2030), ({}, 2050)])
def test_missing_curve_raises(curves, config, change, year):
    with pytest.raises(ValueError, match="supply curve"):
        global_biomass_import_tiers(curves, config | change, year)


def test_validation():
    with pytest.raises(ValidationError):
        _SolidBiomassImportConfig(global_supply_curve={"import_share": {2030: 1.5}})
    with pytest.raises(ValidationError):
        _SolidBiomassImportConfig(
            supply_curve={"enable": True}, global_supply_curve={"enable": True}
        )


def solve(curves, config, demand, co2_price):
    """Cheapest supply of a constant biomass demand with a CO2 price."""
    n = pypsa.Network()
    n.set_snapshots(range(10))
    n.add("Bus", ["EU solid biomass import", "co2 atmosphere"])
    n.add("Store", "co2", bus="co2 atmosphere", e_nom=1e9, e_min_pu=-1)
    n.stores.loc["co2", "marginal_cost"] = -co2_price
    n.add("Load", "demand", bus="EU solid biomass import", p_set=demand / 10)
    add_global_biomass_import_tiers(
        n, global_biomass_import_tiers(curves, config, 2030)
    )
    status, _ = n.optimize(solver_name="highs")
    assert status == "ok"
    used = n.stores_t.p.sum().filter(like="solid biomass import")
    return used, n.stores_t.e["co2"].iloc[-1]


def test_dispatch_books_emissions_per_tier(curves, config):
    used, co2 = solve(curves, config, demand=22e6, co2_price=0)
    assert used.tolist() == pytest.approx([20e6, 2e6])
    assert co2 == pytest.approx(20e6 * -0.24 + 2e6 * 0.48)


@pytest.mark.skipif(not CURVES.exists(), reason="supply curves not available")
def test_curve_file():
    curves = pd.read_csv(CURVES)
    options = {"low_start", "low_start_no_credit", "high_start", "pooled"}
    assert options | {"pooled_no_credit"} == set(curves.option)
    for (_, year), curve in curves.groupby(["option", "year"]):
        assert (curve.supply_million_m3 > 0).all()
        assert curve.price_usd2010_per_m3.is_monotonic_increasing
        # without rising emissions, a CO2 price would change the order of the tiers
        assert (np.diff(curve.emissions_tco2_per_m3) >= 0).all()
    no_credit = curves[curves.option.str.endswith("no_credit")]
    assert (no_credit.emissions_tco2_per_m3 >= 0).all()
