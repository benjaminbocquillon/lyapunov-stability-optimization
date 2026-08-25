from lyapunov_stability import cli
from lyapunov_stability.experiments import ScientificValidationError


def test_cli_returns_nonzero_on_scientific_validation_failure(monkeypatch, capsys):
    def fail(seed, budget):
        raise ScientificValidationError("lambda_min(H_V)=-1")

    monkeypatch.setitem(cli.EXPERIMENTS, "method1", fail)
    code = cli.main(["method1", "--quick", "--seed", "0"])
    captured = capsys.readouterr()
    assert code != 0
    assert "scientific-validation-error" in captured.err
    assert "lambda_min" in captured.err


def test_cli_returns_nonzero_when_frozen_audit_fails(monkeypatch, capsys):
    class FakeResult:
        validation = {
            "validation_status": "audit_failed",
            "reportable": False,
            "reported_grid": {"retained_fraction": 0.2},
            "audit": {
                "sampled_sublevel_fraction": 0.2,
                "sample_count": 1000,
                "bad_union_inside": 1,
                "search_box_limited": False,
            },
        }

        def to_dict(self):
            return {"validation": self.validation}

    monkeypatch.setitem(cli.EXPERIMENTS, "method2", lambda seed, budget: (FakeResult(), None, None))
    code = cli.main(["method2", "--quick", "--seed", "0"])
    captured = capsys.readouterr()
    assert code == 3
    assert "frozen audit did not validate" in captured.err
