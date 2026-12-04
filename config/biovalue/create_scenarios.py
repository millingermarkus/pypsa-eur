# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>
#
# SPDX-License-Identifier: MIT
"""
Create the biovalue scenarios and their cost files.

Writes

- ``config/biovalue/scenarios.yaml`` with one scenario per combination of
  technology scenario, CO2 limit, sequestration potential and solid biomass
  limit,
- one ``config/biovalue/config.biovalue_<set>.yaml`` per technology scenario
  that selects its scenarios via ``run.name``,
- ``data/biovalue/costs_<role>_<level>.csv`` with the cost assumptions of each
  role of biomass at optimistic and pessimistic level.

The technology scenarios (Table 2 of the biovalue paper) combine an optimistic
or pessimistic level for each of the three roles of biomass:

===============================  =======  ===========  ===========  ===========
Technology scenario              run set  electricity  fuels        carbon
===============================  =======  ===========  ===========  ===========
Optimistic                       base     optimistic   optimistic   optimistic
Restricted VRE, costly nuclear   PE       pessimistic  optimistic   optimistic
Costly fuel technologies         efuel    optimistic   pessimistic  optimistic
Costly CCS                       ccs      optimistic   optimistic   pessimistic
Pessimistic                      all      pessimistic  pessimistic  pessimistic
===============================  =======  ===========  ===========  ===========

The values per role and level (Table 3) are in ``VALUES``, taken from
``biovalue_scenario_values.xlsx`` (sheet 'Suggested values'). They enter the
configuration as follows:

- grid extension: ``electricity.transmission_limit``
- onshore wind and utility PV capacity per km2: ``adjustments.sector.factor``
  on ``p_nom_max``, relative to ``capacity_per_sqkm`` in
  ``config/config.default.yaml``
- CO2 sequestration cost: ``sector.co2_sequestration_cost``
- capture efficiency: ``sector.cc_fraction`` (SMR CC, waste CHP CC, bioH2) and
  the capture rates of all other carbon capture routes in the cost file
- all other values: cost files in ``data/biovalue/``

Usage (from the repository root)::

    python config/biovalue/create_scenarios.py
"""

from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
DEFAULT_CONFIG = HERE.parent / "config.default.yaml"
COST_DIR = ROOT / "data" / "biovalue"

# Table 3 values per role of biomass and level (biovalue_scenario_values.xlsx)
VALUES = {
    "electricity": {
        "optimistic": dict(lv=2.0, onwind=3.0, solar=5.1, nuclear=6000),
        "pessimistic": dict(lv=1.0, onwind=1.0, solar=1.7, nuclear=10806),
    },
    "fuels": {
        "optimistic": dict(
            electrolysis=500, electrolysis_eff=0.75, ft=900, ft_eff=0.78
        ),
        "pessimistic": dict(
            electrolysis=1509, electrolysis_eff=0.60, ft=1800, ft_eff=0.65
        ),
    },
    "carbon": {
        "optimistic": dict(
            capture_eff=0.95,
            sequestration=10,
            dac=3.0e6,
            dac_heat=1.1,
            capture=2.5e6,
            cement_capture=2.3e6,
        ),
        "pessimistic": dict(
            capture_eff=0.80,
            sequestration=50,
            dac=7.0e6,
            dac_heat=1.6,
            capture=4.0e6,
            cement_capture=3.7e6,
        ),
    },
}

# Table 2: level of each role per technology scenario (run set)
RUN_SETS = {
    "base": dict(electricity="optimistic", fuels="optimistic", carbon="optimistic"),
    "PE": dict(electricity="pessimistic", fuels="optimistic", carbon="optimistic"),
    "efuel": dict(electricity="optimistic", fuels="pessimistic", carbon="optimistic"),
    "ccs": dict(electricity="optimistic", fuels="optimistic", carbon="pessimistic"),
    "all": dict(electricity="pessimistic", fuels="pessimistic", carbon="pessimistic"),
}

# (Co2L relative to 1990, sequestration potential in Mt/a)
CO2_SEQ = [(-0.1, 650), (0.0, 650), (0.0, 200), (0.1, 650)]

# solid biomass limits in TWh/a
SOLID = [0, 50, 100, 150, 200, 250] + list(range(500, 3501, 250))

# capture rate parameters of the carbon capture routes in the cost data
CAPTURE_RATES = [
    ("biomass CHP capture", "capture_rate"),
    ("cement capture", "capture_rate"),
    ("biogas CC", "capture rate"),
    ("BtL", "capture rate"),
    ("BioSNG", "capture rate"),
    ("biomass-to-methanol", "capture rate"),
]

SOURCE = "biovalue_scenario_values.xlsx"


def cost_rows(role: str, level: str) -> list[tuple]:
    """Rows (technology, parameter, value, unit) of a role's cost file."""
    v = VALUES[role][level]
    if role == "electricity":
        return [("nuclear", "investment", v["nuclear"], "EUR/kW_e")]
    if role == "fuels":
        return [
            ("electrolysis", "investment", v["electrolysis"], "EUR/kW_e"),
            ("electrolysis", "efficiency", v["electrolysis_eff"], "per unit"),
            ("Fischer-Tropsch", "investment", v["ft"], "EUR/kW_FT"),
            ("Fischer-Tropsch", "efficiency", v["ft_eff"], "per unit"),
        ]
    return [
        ("direct air capture", "investment", v["dac"], "EUR/(tCO2/h)"),
        ("direct air capture", "heat-input", v["dac_heat"], "MWh_th/t_CO2"),
        ("biomass CHP capture", "investment", v["capture"], "EUR/(tCO2/h)"),
        ("cement capture", "investment", v["cement_capture"], "EUR/(tCO2/h)"),
    ] + [(tech, param, v["capture_eff"], "per unit") for tech, param in CAPTURE_RATES]


def write_cost_files() -> None:
    COST_DIR.mkdir(parents=True, exist_ok=True)
    for role, levels in VALUES.items():
        for level in levels:
            rows = [
                ("all", tech, param, value, unit, f"{SOURCE} ({role}, {level})", "")
                for tech, param, value, unit in cost_rows(role, level)
            ]
            pd.DataFrame(
                rows,
                columns=[
                    "planning_horizon",
                    "technology",
                    "parameter",
                    "value",
                    "unit",
                    "source",
                    "further description",
                ],
            ).to_csv(COST_DIR / f"costs_{role}_{level}.csv", index=False)


def capacity_adjustments(onwind: float, solar: float) -> dict:
    """
    Factors on p_nom_max that turn the default capacity densities into the
    given ones (MW/km2). Utility PV covers both fixed-tilt and single-axis
    tracking, which keep their default ratio.
    """
    renewable = yaml.safe_load(DEFAULT_CONFIG.read_text())["renewable"]
    onwind_factor = onwind / renewable["onwind"]["capacity_per_sqkm"]
    solar_factor = solar / renewable["solar"]["capacity_per_sqkm"]
    return {
        "sector": {
            "factor": {
                "Generator": {
                    "onwind": {"p_nom_max": round(onwind_factor, 4)},
                    "solar": {"p_nom_max": round(solar_factor, 4)},
                    "solar-hsat": {"p_nom_max": round(solar_factor, 4)},
                }
            }
        }
    }


def co2_tag(value: float) -> str:
    return ("m" if value < 0 else "") + f"{abs(value):.1f}".replace(".", "p")


def scenario(levels: dict, co2: float, seq: int, solid: int) -> dict:
    elec = VALUES["electricity"][levels["electricity"]]
    carbon = VALUES["carbon"][levels["carbon"]]
    cost_files = [
        f"data/biovalue/costs_{role}_{lvl}.csv" for role, lvl in levels.items()
    ]
    return {
        "electricity": {"transmission_limit": f"v{elec['lv']:.1f}"},
        "co2_budget": {"upper": {2050: co2}},
        "costs": {"custom_cost_fn": ["data/custom_costs.csv"] + cost_files},
        "sector": {
            "co2_sequestration_potential": {2050: seq},
            "co2_sequestration_cost": carbon["sequestration"],
            "cc_fraction": carbon["capture_eff"],
            "solid_biomass_limit": {"limit": solid},
        },
        "adjustments": capacity_adjustments(elec["onwind"], elec["solar"]),
    }


class NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def main() -> None:
    write_cost_files()

    scenarios = {}
    run_names = {}
    for set_name, levels in RUN_SETS.items():
        names = []
        for co2, seq in CO2_SEQ:
            for solid in SOLID:
                name = f"{set_name}_co2{co2_tag(co2)}_seq{seq}_solid{solid}"
                scenarios[name] = scenario(levels, co2, seq, solid)
                names.append(name)
        run_names[set_name] = names

    header = (
        "# SPDX-FileCopyrightText: Contributors to PyPSA-Eur <https://github.com/pypsa/pypsa-eur>\n"
        "#\n"
        "# SPDX-License-Identifier: CC0-1.0\n"
        "\n"
        "# Generated by config/biovalue/create_scenarios.py, do not edit by hand.\n"
    )

    with open(HERE / "scenarios.yaml", "w") as f:
        f.write(header + "\n")
        yaml.dump(scenarios, f, Dumper=NoAliasDumper, sort_keys=False)

    for set_name, names in run_names.items():
        with open(HERE / f"config.biovalue_{set_name}.yaml", "w") as f:
            f.write(header + f"# Run set '{set_name}' of the biovalue runs.\n" + "\n")
            yaml.dump(
                {"run": {"name": names}}, f, Dumper=NoAliasDumper, sort_keys=False
            )

    print(f"Wrote {len(scenarios)} scenarios in {len(run_names)} run sets.")  # noqa: T201


if __name__ == "__main__":
    main()
