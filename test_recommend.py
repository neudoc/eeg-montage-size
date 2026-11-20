from recommend import recommend


def test_intersection_and_representative() -> None:
    feature = {"A": 0.9, "B": 0.8, "C": 0.7, "D": 0.6, "E": 0.5}
    signal = {"A": 0.5, "B": 0.9, "C": 0.8, "D": 0.7, "E": 0.1}
    result = recommend(feature, signal, top=3)
    assert result["both"] == ["B", "C"]              # in the top 3 of both criteria, ordered by mean rank
    assert result["representative"] == "B"
    assert result["rank_feature"]["A"] == 1 and result["rank_signal"]["A"] == 4
    assert result["pareto"] == ["A", "B"]            # nothing beats A on features or B on both


def test_empty_intersection_reports_the_pareto_set() -> None:
    feature = {"A": 0.9, "B": 0.8, "C": 0.1, "D": 0.2}
    signal = {"A": 0.1, "B": 0.2, "C": 0.9, "D": 0.8}
    result = recommend(feature, signal, top=1)
    assert result["both"] == [] and result["representative"] is None
    assert sorted(result["pareto"]) == ["A", "B", "C", "D"]     # no montage is beaten on both criteria
