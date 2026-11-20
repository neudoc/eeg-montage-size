from features import target_columns
from measure_table import category, group_of


def test_groups_cover_every_target_once() -> None:
    groups = [group_of(family, name) for family, name in target_columns()]
    assert len(groups) == 773 and all(groups)
    assert len(set(groups)) == 49
    assert group_of("spectral", "F3.logpow_alpha") == "Absolute power, alpha"
    assert group_of("spectral", "F3.logpow_total") == "Total power"
    assert group_of("functional", "wpli_beta.global") == "Weighted phase-lag index, beta"
    assert group_of("microstate", "ms_transition.AB") == "Microstate transition probabilities"
    assert group_of("topography", "asymmetry_theta.F3_F4") == "Right-left asymmetry"
    assert group_of("topography", "alpha_cog_x") == "Alpha centre of gravity"


def test_category_boundaries() -> None:
    assert category(0.80) == "reliable" and category(0.7999) == "approximate"
    assert category(0.50) == "approximate" and category(0.4999) == "not recoverable"
