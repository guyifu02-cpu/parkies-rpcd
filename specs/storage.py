# -*- coding: utf-8 -*-
from __future__ import annotations

"""BES 容量效率（A2）与设计空间可行性（A4b）。"""

from parkies.framework.cases import EVExperimentSpec
from parkies.framework.cases import _spec
from parkies.framework.cases import as_cases
from dataclasses import dataclass
from typing import Any, Dict, List
from specs.ev import _scale_ev_types


@as_cases("object")
def bes_capacity_specs() -> List[EVExperimentSpec]:
    """BES-HVAC-EV complementarity experiments inspired by HVAC+BES co-control studies."""
    out: List[EVExperimentSpec] = []
    for m in [0.50, 0.75, 1.00, 1.25, 1.50]:
        out.append(_spec("A2-2_bes_power_capacity", f"BP{m:.2f}x".replace(".", "p"),
                         f"BES charge/discharge power scaled to {m:.2f}x.",
                         overrides={"bes_p_max": 300.0*m},
                         tag="BES功率容量", mech="BES power capacity determines fast peak support and V2G substitution."))
    for m in [0.88, 0.92, 0.95, 0.98]:
        out.append(_spec("A2-3_bes_efficiency", f"BEff{m:.2f}".replace(".", "p"),
                         f"BES round-trip efficiency set to {m:.2f}.",
                         overrides={"eta_ch": m ** .5, "eta_dis": m ** .5},
                         tag="BES效率", mech="Lower efficiency discourages BES cycling and may shift flexibility to EV/HVAC."))
    return out


@dataclass(frozen=True)
class DesignSpaceSpec:
    case_id: str
    pv_scale: float
    wt_scale: float
    bes_scale: float
    ev_penetration: float
    description: str

    @property
    def config(self) -> str:
        return self.case_id

    def overrides(self) -> Dict[str, Any]:
        ev_types = _scale_ev_types(self.ev_penetration)
        bs = float(self.bes_scale)
        return dict(
            pv_peak_kw=1000.0 * float(self.pv_scale),
            wt_rated=400.0 * float(self.wt_scale),
            bes_capacity=1000.0 * bs,
            bes_soc_min=150.0 * bs,
            bes_soc_max=850.0 * bs,
            bes_soc_init=500.0 * bs,
            bes_soc_ref=500.0 * bs,
            bes_p_max=300.0 * bs,
            ev_types=ev_types,
            config=self.config,
        )


@as_cases("object")
def design_space_specs() -> List[DesignSpaceSpec]:
    # 16 representative points rather than the full 3^4 factorial grid.
    return [
        DesignSpaceSpec("D00_Baseline", 1.0, 1.0, 1.0, 1.0, "Nominal design."),
        DesignSpaceSpec("D01_LowPV", 0.7, 1.0, 1.0, 1.0, "Low PV capacity."),
        DesignSpaceSpec("D02_LowWT", 1.0, 0.7, 1.0, 1.0, "Low wind capacity."),
        DesignSpaceSpec("D03_LowRES", 0.7, 0.7, 1.0, 1.0, "Low PV and wind."),
        DesignSpaceSpec("D04_HighRES", 1.3, 1.3, 1.0, 1.0, "High PV and wind."),
        DesignSpaceSpec("D05_SmallBES", 1.0, 1.0, 0.5, 1.0, "Small BES."),
        DesignSpaceSpec("D06_LargeBES", 1.0, 1.0, 1.5, 1.0, "Large BES."),
        DesignSpaceSpec("D07_HighEV", 1.0, 1.0, 1.0, 1.2, "High EV penetration."),
        DesignSpaceSpec("D08_LowRES_SmallBES", 0.7, 0.7, 0.5, 1.0, "Low RES, small BES."),
        DesignSpaceSpec("D09_HighRES_LargeBES", 1.3, 1.3, 1.5, 1.0, "High RES, large BES."),
        DesignSpaceSpec("D10_PVLow_WTHigh", 0.7, 1.3, 1.0, 1.0, "PV-low and WT-high mix."),
        DesignSpaceSpec("D11_PVHigh_WTLow", 1.3, 0.7, 1.0, 1.0, "PV-high and WT-low mix."),
        DesignSpaceSpec("D12_LowRES_LargeBES", 0.7, 0.7, 1.5, 1.0, "Can large BES compensate low RES?"),
        DesignSpaceSpec("D13_HighRES_SmallBES", 1.3, 1.3, 0.5, 1.0, "Curtailment-prone high RES with small BES."),
        DesignSpaceSpec("D14_SmallBES_HighEV", 1.0, 1.0, 0.5, 1.2, "Small BES and high EV."),
        DesignSpaceSpec("D15_LargeBES_HighEV", 1.0, 1.0, 1.5, 1.2, "Large BES and high EV."),
    ]
