"""图 4-15 的四组工作时段舒适带。"""
from parkies.framework.grid import Case


def hvac_variants():
    cases = [Case("C0_E1_default", group="A1-2_comfort_band")]
    names = ("C1_mild_relax_22p8_26p4", "C2_relax_22p5_26p7", "C3_wide_safe_22p3_27p0")
    for i, (low, high) in enumerate(((22.8, 26.4), (22.5, 26.7), (22.3, 27.0)), 1):
        cases.append(Case(names[i - 1], dict(temp_min_work=(low,) * 10, temp_max_work=(high,) * 10),
                          group="A1-2_comfort_band"))
    return cases
