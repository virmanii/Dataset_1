"""
Grader for workforce-assignment MILP.
Checks (each atomic; all must pass for reward = 1):
1. test_availability      - no employee exceeds their available hours in any month
2. test_participation     - no employee is assigned to more than 3 projects
3. test_eligibility       - every assignment is an eligible (employee, project) pair
4. test_staffing_mix      - completed projects satisfy senior/mid/junior fractions
5. test_completion_bounds - completed projects have required_hours <= hours <= 2.5x required_hours
6. test_zero_incomplete   - incomplete projects have exactly zero assigned hours
7. test_budget            - staffing cost never exceeds budget, regardless of completion status
8. test_staffing_mix_all  - staffing fractions hold for ANY project with non-zero assigned hours
9. test_nontrivial        - solution is not empty (nonzero hours, at least one completed project)
10. test_portfolio_value  - total portfolio value meets a data-derived minimum quality bar
"""

import ast
import functools

import numpy as np
import pandas as pd

DATA_DIR = "/app/data"
OUTPUT_DIR = "/app/output"

EMP_CSV = f"{DATA_DIR}/employees.csv"
PROJ_CSV = f"{DATA_DIR}/projects.csv"
ASSIGN_CSV = f"{OUTPUT_DIR}/assignment.csv"
PROJ_SCORES_CSV = f"{OUTPUT_DIR}/project_scores.csv"

MONTHS = [1, 2, 3]


@functools.lru_cache(maxsize=1)
def _load():
    emp_df = pd.read_csv(EMP_CSV)
    proj_df = pd.read_csv(PROJ_CSV)
    assignment_df = pd.read_csv(ASSIGN_CSV)
    project_scores_df = pd.read_csv(PROJ_SCORES_CSV)

    emp_df["skill_levels_dict"] = emp_df["skill_levels"].apply(ast.literal_eval)
    emp_df["skills_set"] = emp_df["skills"].apply(lambda s: set(s.split("|")))
    proj_df["req_skill_levels_dict"] = proj_df["required_skill_levels"].apply(ast.literal_eval)

    emp_lookup = emp_df.set_index("employee_id")
    proj_lookup = proj_df.set_index("project_id")
    seniority_map = emp_lookup["seniority"].to_dict()

    return {
        "emp_df": emp_df,
        "proj_df": proj_df,
        "assignment_df": assignment_df,
        "project_scores_df": project_scores_df,
        "emp_lookup": emp_lookup,
        "proj_lookup": proj_lookup,
        "seniority_map": seniority_map,
    }


def _emp_avail(emp_lookup, eid, m):
    return float(emp_lookup.loc[eid, f"month_{m}_hours"])


def _proj_window(proj_lookup, pid):
    row = proj_lookup.loc[pid]
    return list(range(int(row["start_month"]), int(row["end_month"]) + 1))


def _is_eligible(emp_row, proj_row):
    for skill, req_level in proj_row["req_skill_levels_dict"].items():
        if skill not in emp_row["skills_set"]:
            return False
        if emp_row["skill_levels_dict"].get(skill, 0) < req_level:
            return False
    return True


@functools.lru_cache(maxsize=1)
def _eligible_set():
    d = _load()
    pairs = set()
    for _, emp in d["emp_df"].iterrows():
        for _, proj in d["proj_df"].iterrows():
            if _is_eligible(emp, proj):
                pairs.add((emp["employee_id"], proj["project_id"]))
    return pairs


def _staffing_hours(assignment_df, seniority_map, pid):
    proj_a = assignment_df[assignment_df["project_id"] == pid]
    sr_h = md_h = jr_h = 0.0
    for _, ar in proj_a.iterrows():
        s = seniority_map.get(ar["employee_id"], "")
        if s == "Senior":
            sr_h += ar["assigned_hours"]
        elif s == "Mid":
            md_h += ar["assigned_hours"]
        elif s == "Junior":
            jr_h += ar["assigned_hours"]
    return sr_h, md_h, jr_h


# --------------------------------------------------------------------- 1
def test_availability():
    d = _load()
    assignment_df, emp_lookup = d["assignment_df"], d["emp_lookup"]
    for eid in emp_lookup.index:
        for m in MONTHS:
            used = assignment_df[
                (assignment_df["employee_id"] == eid) & (assignment_df["month"] == m)
            ]["assigned_hours"].sum()
            avail = _emp_avail(emp_lookup, eid, m)
            assert used <= avail + 1e-4, (
                f"{eid} month {m}: used={used:.2f} > available={avail:.2f}"
            )


# --------------------------------------------------------------------- 2
def test_participation():
    d = _load()
    assignment_df = d["assignment_df"]
    for eid in d["emp_lookup"].index:
        n = assignment_df[assignment_df["employee_id"] == eid]["project_id"].nunique()
        assert n <= 3, f"{eid} assigned to {n} projects (max 3)"


# --------------------------------------------------------------------- 3
def test_eligibility():
    d = _load()
    eligible = _eligible_set()
    for _, ar in d["assignment_df"].iterrows():
        pair = (ar["employee_id"], ar["project_id"])
        assert pair in eligible, f"{pair} is not an eligible (employee, project) pair"


# --------------------------------------------------------------------- 4
def test_staffing_mix():
    d = _load()
    assignment_df, proj_lookup, seniority_map = (
        d["assignment_df"], d["proj_lookup"], d["seniority_map"]
    )
    completed = d["project_scores_df"][d["project_scores_df"]["success_score"] > 0]
    for pid in completed["project_id"]:
        total_h = assignment_df[assignment_df["project_id"] == pid]["assigned_hours"].sum()
        if total_h < 1e-6:
            continue
        sr_h, md_h, jr_h = _staffing_hours(assignment_df, seniority_map, pid)
        row = proj_lookup.loc[pid]
        assert sr_h / total_h >= row["min_senior_fraction"] - 1e-4, f"{pid}: senior fraction too low"
        assert md_h / total_h >= row["min_mid_fraction"] - 1e-4, f"{pid}: mid fraction too low"
        assert jr_h / total_h <= row["max_junior_fraction"] + 1e-4, f"{pid}: junior fraction too high"


# --------------------------------------------------------------------- 5
def test_completion_bounds():
    d = _load()
    proj_lookup = d["proj_lookup"]
    for _, row in d["project_scores_df"].iterrows():
        if row["success_score"] <= 0:
            continue
        pid = row["project_id"]
        req = float(proj_lookup.loc[pid, "required_hours"])
        hrs = d["assignment_df"][d["assignment_df"]["project_id"] == pid]["assigned_hours"].sum()
        assert hrs >= req - 1e-4, f"{pid}: completed but hours={hrs:.2f} < required={req:.2f}"
        assert hrs <= 2.5 * req + 1e-4, f"{pid}: hours={hrs:.2f} exceeds cap={2.5*req:.2f}"


# --------------------------------------------------------------------- 6
def test_zero_incomplete():
    d = _load()
    completed_ids = set(
        d["project_scores_df"][d["project_scores_df"]["success_score"] > 0]["project_id"]
    )
    for pid in d["proj_lookup"].index:
        if pid in completed_ids:
            continue
        hrs = d["assignment_df"][d["assignment_df"]["project_id"] == pid]["assigned_hours"].sum()
        assert abs(hrs) <= 1e-4, f"{pid}: incomplete but has hours={hrs:.2f}"


# --------------------------------------------------------------------- 7
def test_budget():
    d = _load()
    assignment_df, emp_lookup, proj_lookup = (
        d["assignment_df"], d["emp_lookup"], d["proj_lookup"]
    )
    for pid in proj_lookup.index:
        proj_a = assignment_df[assignment_df["project_id"] == pid]
        cost = sum(
            r["assigned_hours"] * float(emp_lookup.loc[r["employee_id"], "hourly_rate"])
            for _, r in proj_a.iterrows()
        )
        budget = float(proj_lookup.loc[pid, "budget"])
        assert cost <= budget + 0.01, f"{pid}: cost={cost:.2f} exceeds budget={budget:.2f}"


# --------------------------------------------------------------------- 8
def test_staffing_mix_all():
    d = _load()
    assignment_df, proj_lookup, seniority_map = (
        d["assignment_df"], d["proj_lookup"], d["seniority_map"]
    )
    for pid in proj_lookup.index:
        total_h = assignment_df[assignment_df["project_id"] == pid]["assigned_hours"].sum()
        if total_h < 1e-4:
            continue
        sr_h, md_h, jr_h = _staffing_hours(assignment_df, seniority_map, pid)
        row = proj_lookup.loc[pid]
        assert sr_h / total_h >= row["min_senior_fraction"] - 1e-4, f"{pid}: senior fraction too low"
        assert md_h / total_h >= row["min_mid_fraction"] - 1e-4, f"{pid}: mid fraction too low"
        assert jr_h / total_h <= row["max_junior_fraction"] + 1e-4, f"{pid}: junior fraction too high"


# --------------------------------------------------------------------- 9
def test_nontrivial():
    d = _load()
    total_hours = d["assignment_df"]["assigned_hours"].sum() if len(d["assignment_df"]) else 0.0
    num_completed = (d["project_scores_df"]["project_value"] > 0).sum()
    assert total_hours > 0, "assignment.csv is empty: zero hours were assigned"
    assert num_completed > 0, "no project has positive project_value: solution completes nothing"


# -------------------------------------------------------------------- 10
def test_portfolio_value():
    d = _load()
    proj_df = d["proj_df"]
    # Theoretical upper bound: every project completed with a perfect (1.0) success score.
    upper_bound = float(proj_df["priority"].sum())
    total_value = float(d["project_scores_df"]["project_value"].sum())
    threshold = 0.5 * upper_bound
    assert total_value >= threshold, (
        f"total portfolio value={total_value:.2f} is below the minimum quality bar "
        f"{threshold:.2f} (50% of the theoretical max {upper_bound:.2f}); "
        "solution is feasible but not meaningfully optimized"
    )
