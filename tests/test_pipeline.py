from unittest import mock

from metro_apu_failure import pipeline


def test_main_runs_only_the_chosen_step():
    steps = {"bronze": mock.Mock(), "silver": mock.Mock()}
    with mock.patch.dict(pipeline.STEPS, steps, clear=True), mock.patch("sys.argv", ["pipeline", "--step", "silver"]):
        pipeline.main()

    steps["silver"].assert_called_once()
    steps["bronze"].assert_not_called()


def test_main_runs_all_steps_in_order_without_step():
    calls = []
    steps = {"bronze": lambda: calls.append("bronze"), "silver": lambda: calls.append("silver")}
    with mock.patch.dict(pipeline.STEPS, steps, clear=True), mock.patch("sys.argv", ["pipeline"]):
        pipeline.main()

    assert calls == ["bronze", "silver"]
