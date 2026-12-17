def test_policy_names_resolve_in_learn():
    """`--s1-policy NAME` finds the baselines under learn/policies after policies/."""
    from xsteer.serving.load import POLICY_DIRS

    assert [d.name for d in POLICY_DIRS] == ["policies", "policies"]
    assert POLICY_DIRS[1].parent.name == "learn"
    for name in ("pi05_openpi", "planexec_s1", "planexec_s2", "vpp2"):
        assert (POLICY_DIRS[1] / name / "model.py").is_file(), name
