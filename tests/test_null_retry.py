"""Check the failed-line-search path independently of SciPy version."""
from types import SimpleNamespace
import numpy as np
from dmqtl import nullmodel as nm


def test_retry_gradient_and_reject_worse_fit(monkeypatch):
    x = np.column_stack([np.ones(8), np.linspace(-1, 1, 8)])
    y = np.arange(24).reshape(8, 3) % 7
    calls = []

    def mock(fun, start, **kw):
        calls.append(kw)
        if len(calls) == 1:
            return SimpleNamespace(success=False, message="ABNORMAL", fun=fun(start), x=start)
        t = start + np.linspace(-0.2, 0.2, len(start))
        step = np.eye(len(t))*1e-5
        numeric = [(fun(t+h)-fun(t-h))/2e-5 for h in step]
        np.testing.assert_allclose(kw["jac"](t), numeric, atol=1e-6)
        return SimpleNamespace(success=True, fun=fun(start)+1, x=t, jac=kw["jac"](t))

    monkeypatch.setattr(nm, "minimize", mock)
    assert not nm.fit_null_python(y, x).converged
    assert len(calls) == 2
