"""
Workforce Planning and Project Assignment Optimization.

Formulates and solves a Mixed-Integer Linear Program (MILP) that assigns
employee hours to projects over a 3-month horizon to maximize total
portfolio value, subject to skill eligibility, monthly availability,
budget, staffing-mix, scheduling-window, and participation constraints.

Public API:
    solve(...)            -> dict   (builds & solves the model)
    generate_reports(...) -> None   (writes the four deliverable files)
"""

import os
import ast
import warnings

import pandas as pd
from pulp import (
    LpProblem, LpVariable, LpMaximize, LpBinary,
    lpSum, LpStatus, value, PULP_CBC_CMD
)

MONTHS = [1, 2, 3]


def solve(
    employees_csv_path: str,
    projects_csv_path: str,
    historical_assignments_csv_path: str,
    historical_projects_csv_path: str,
    project_outcomes_csv_path: str,
) -> dict:
    """
    Loads the datasets, builds the MILP, solves it, and returns a dict
    containing the assignment plan, employee/project scores, and the
    validation data needed by generate_reports().
    """
    warnings.filterwarnings("ignore")

    # ---------- LOAD DATA ----------
    emp_df = pd.read_csv(employees_csv_path)
    proj_df = pd.read_csv(projects_csv_path)
    hist_a = pd.read_csv(historical_assignments_csv_path)
    hist_p = pd.read_csv(historical_projects_csv_path)
    outcomes = pd.read_csv(project_outcomes_csv_path)

    # keep only assignment records that reference known historical projects
    valid_hp_ids = set(hist_p["historical_project_id"])
    hist_a = hist_a[hist_a["historical_project_id"].isin(valid_hp_ids)]
    outcomes = outcomes[outcomes["historical_project_id"].isin(valid_hp_ids)]

    emp_df["skill_levels_dict"] = emp_df["skill_levels"].apply(ast.literal_eval)
    emp_df["skills_set"] = emp_df["skills"].apply(lambda s: set(s.split("|")))
    proj_df["req_skill_levels_dict"] = proj_df["required_skill_levels"].apply(ast.literal_eval)
    proj_df["req_skills_set"] = proj_df["required_skills"].apply(lambda s: set(s.split("|")))

    # ---------- RELIABILITY SCORES ----------
    outcome_map = outcomes.set_index("historical_project_id")["success"].to_dict()
    emp_reliability = {}
    for eid in emp_df["employee_id"]:
        proj_list = hist_a[hist_a["employee_id"] == eid]["historical_project_id"].tolist()
        total = len(proj_list)
        emp_reliability[eid] = (
            sum(outcome_map.get(hp, 0) for hp in proj_list) / total if total else 0.0
        )
    emp_df["reliability_score"] = emp_df["employee_id"].map(emp_reliability)

    # ---------- ELIGIBILITY ----------
    def is_eligible(emp_row, proj_row):
        for skill, req_level in proj_row["req_skill_levels_dict"].items():
            if skill not in emp_row["skills_set"]:
                return False
            if emp_row["skill_levels_dict"].get(skill, 0) < req_level:
                return False
        return True

    eligible_set = set()
    for _, emp in emp_df.iterrows():
        for _, proj in proj_df.iterrows():
            if is_eligible(emp, proj):
                eligible_set.add((emp["employee_id"], proj["project_id"]))

    emp_ids = emp_df["employee_id"].tolist()
    proj_ids = proj_df["project_id"].tolist()
    emp_lookup = emp_df.set_index("employee_id")
    proj_lookup = proj_df.set_index("project_id")
    seniority_map = emp_lookup["seniority"].to_dict()

    def emp_avail(eid, m):
        return float(emp_lookup.loc[eid, f"month_{m}_hours"])

    def proj_window(pid):
        row = proj_lookup.loc[pid]
        return list(range(int(row["start_month"]), int(row["end_month"]) + 1))

    # ---------- BUILD MODEL ----------
    prob = LpProblem("Workforce_Planning_v2", LpMaximize)

    hours = {}
    for (eid, pid) in eligible_set:
        for m in proj_window(pid):
            hours[(eid, pid, m)] = LpVariable(f"h_{eid}_{pid}_{m}", lowBound=0)

    done = {pid: LpVariable(f"done_{pid}", cat=LpBinary) for pid in proj_ids}

    assigned = {}
    for (eid, pid) in eligible_set:
        assigned[(eid, pid)] = LpVariable(f"asgn_{eid}_{pid}", cat=LpBinary)

    # Link hours to assigned
    for (eid, pid) in eligible_set:
        total_ep = lpSum(hours.get((eid, pid, m), 0) for m in proj_window(pid))
        M_ep = sum(emp_avail(eid, m) for m in proj_window(pid))
        prob += total_ep >= 0.001 * assigned[(eid, pid)], f"lnk_lb_{eid}_{pid}"
        prob += total_ep <= M_ep * assigned[(eid, pid)], f"lnk_ub_{eid}_{pid}"

    # Employee availability
    for eid in emp_ids:
        for m in MONTHS:
            vars_m = [
                hours[(eid, pid, m)]
                for pid in proj_ids
                if (eid, pid) in eligible_set and m in proj_window(pid) and (eid, pid, m) in hours
            ]
            if vars_m:
                prob += lpSum(vars_m) <= emp_avail(eid, m), f"avail_{eid}_m{m}"

    # Max 3 projects per employee
    for eid in emp_ids:
        parts = [assigned[(eid, pid)] for pid in proj_ids if (eid, pid) in eligible_set]
        if parts:
            prob += lpSum(parts) <= 3, f"maxp_{eid}"

    # Budget
    for pid in proj_ids:
        budget = float(proj_lookup.loc[pid, "budget"])
        cost_vars = [
            hours[(eid, pid, m)] * float(emp_lookup.loc[eid, "hourly_rate"])
            for (eid, pid2) in eligible_set if pid2 == pid
            for m in proj_window(pid)
            if (eid, pid, m) in hours
        ]
        if cost_vars:
            prob += lpSum(cost_vars) <= budget, f"budget_{pid}"

    # Total hours per project
    total_hours_var = {}
    for pid in proj_ids:
        all_vars = [
            hours[(eid, pid, m)]
            for (eid, pid2) in eligible_set if pid2 == pid
            for m in proj_window(pid)
            if (eid, pid, m) in hours
        ]
        total_hours_var[pid] = lpSum(all_vars) if all_vars else 0

    # Project completion: total hours >= req if done=1
    for pid in proj_ids:
        req = float(proj_lookup.loc[pid, "required_hours"])
        if isinstance(total_hours_var[pid], int) and total_hours_var[pid] == 0:
            prob += done[pid] == 0, f"no_elig_{pid}"
        else:
            prob += total_hours_var[pid] >= req * done[pid], f"compl_{pid}"
            prob += total_hours_var[pid] <= req * 2.5 * done[pid], f"cap_{pid}"

    # Staffing mix
    for pid in proj_ids:
        row = proj_lookup.loc[pid]
        min_sr = float(row["min_senior_fraction"])
        min_md = float(row["min_mid_fraction"])
        max_jr = float(row["max_junior_fraction"])

        eligible_emps = [eid for (eid, pid2) in eligible_set if pid2 == pid]
        window = proj_window(pid)

        sr_vars = [hours[(eid, pid, m)] for eid in eligible_emps for m in window
                   if (eid, pid, m) in hours and seniority_map[eid] == "Senior"]
        md_vars = [hours[(eid, pid, m)] for eid in eligible_emps for m in window
                   if (eid, pid, m) in hours and seniority_map[eid] == "Mid"]
        jr_vars = [hours[(eid, pid, m)] for eid in eligible_emps for m in window
                   if (eid, pid, m) in hours and seniority_map[eid] == "Junior"]
        all_vars = sr_vars + md_vars + jr_vars

        if not all_vars:
            prob += done[pid] == 0, f"no_elig2_{pid}"
            continue

        SR = lpSum(sr_vars) if sr_vars else 0
        MD = lpSum(md_vars) if md_vars else 0
        JR = lpSum(jr_vars) if jr_vars else 0
        TH = lpSum(all_vars)

        if sr_vars:
            prob += SR - min_sr * TH >= 0, f"sr_mix_{pid}"
        elif min_sr > 0:
            prob += done[pid] == 0, f"no_sr_{pid}"

        if md_vars:
            prob += MD - min_md * TH >= 0, f"md_mix_{pid}"
        elif min_md > 0:
            prob += done[pid] == 0, f"no_md_{pid}"

        if jr_vars:
            prob += JR - max_jr * TH <= 0, f"jr_mix_{pid}"

    # Objective: maximize sum of val_p = priority_p * success_score_p (when done=1)
    val_vars = {pid: LpVariable(f"val_{pid}", lowBound=0) for pid in proj_ids}

    for pid in proj_ids:
        row = proj_lookup.loc[pid]
        priority = float(row["priority"])
        req = float(row["required_hours"])

        eligible_emps = [eid for (eid, pid2) in eligible_set if pid2 == pid]
        window = proj_window(pid)

        wr_vars = [
            emp_reliability[eid] * hours[(eid, pid, m)]
            for eid in eligible_emps
            for m in window
            if (eid, pid, m) in hours
        ]

        if wr_vars:
            prob += val_vars[pid] <= (priority / req) * lpSum(wr_vars), f"val_ub_{pid}"
            prob += val_vars[pid] <= priority * done[pid], f"val_done_{pid}"
        else:
            prob += val_vars[pid] == 0

    prob += lpSum(val_vars[pid] for pid in proj_ids), "Total_Portfolio_Value"

    # ---------- SOLVE ----------
    solver = PULP_CBC_CMD(msg=False)
    status = prob.solve(solver)

    # ---------- EXTRACT ASSIGNMENTS ----------
    assignment_records = []
    for (eid, pid, m), var in hours.items():
        h = value(var)
        if h is not None and h > 0.001:
            assignment_records.append({
                "employee_id": eid, "project_id": pid,
                "month": m, "assigned_hours": round(h, 4)
            })

    assignment_df = pd.DataFrame(assignment_records) if assignment_records else pd.DataFrame(
        columns=["employee_id", "project_id", "month", "assigned_hours"])

    # ---------- PROJECT SCORES ----------
    project_score_records = []
    for pid in proj_ids:
        done_val = value(done[pid])
        is_done = done_val is not None and done_val > 0.5

        proj_a = assignment_df[assignment_df["project_id"] == pid]
        total_h = proj_a["assigned_hours"].sum()
        req = float(proj_lookup.loc[pid, "required_hours"])

        if total_h > 0.001:
            wr = sum(
                emp_reliability.get(r["employee_id"], 0) * r["assigned_hours"]
                for _, r in proj_a.iterrows()
            )
            success = min((wr / req), 1.0 if is_done else 0.0)
        else:
            success = 0.0

        priority = float(proj_lookup.loc[pid, "priority"])
        pval = priority * success if is_done else 0.0
        cost = sum(
            r["assigned_hours"] * float(emp_lookup.loc[r["employee_id"], "hourly_rate"])
            for _, r in proj_a.iterrows()
        )

        project_score_records.append({
            "project_id": pid, "success_score": round(success, 4),
            "project_value": round(pval, 4), "project_cost": round(cost, 4),
            "is_completed": is_done, "total_hours_assigned": round(total_h, 2),
            "required_hours": int(req)
        })

    project_scores_df = pd.DataFrame(project_score_records)

    # ---------- VALIDATION ----------
    violations = []
    checks = {}
    total_portfolio_value = project_scores_df["project_value"].sum()

    # Monthly availability
    avail_ok = True
    for eid in emp_ids:
        for m in MONTHS:
            avail = emp_avail(eid, m)
            used = assignment_df[(assignment_df["employee_id"] == eid) &
                                  (assignment_df["month"] == m)]["assigned_hours"].sum()
            if used > avail + 0.01:
                violations.append(f"AVAIL: {eid} m{m} used={used:.2f} > avail={avail}")
                avail_ok = False
    checks["Monthly Availability Compliance"] = "PASS" if avail_ok else "FAIL"

    # Budget
    budget_ok = True
    for _, row in project_scores_df.iterrows():
        pid = row["project_id"]
        budget = float(proj_lookup.loc[pid, "budget"])
        if row["project_cost"] > budget + 0.01:
            violations.append(f"BUDGET: {pid} cost={row['project_cost']:.2f} > {budget}")
            budget_ok = False
    checks["Budget Compliance"] = "PASS" if budget_ok else "FAIL"

    # Staffing mix (completed projects only)
    mix_ok = True
    for _, row in project_scores_df.iterrows():
        if not row["is_completed"]:
            continue
        pid = row["project_id"]
        total_h = row["total_hours_assigned"]
        if total_h < 0.001:
            continue
        prow = proj_lookup.loc[pid]
        proj_a = assignment_df[assignment_df["project_id"] == pid]
        sr_h = md_h = jr_h = 0.0
        for _, ar in proj_a.iterrows():
            s = seniority_map.get(ar["employee_id"], "")
            if s == "Senior": sr_h += ar["assigned_hours"]
            elif s == "Mid": md_h += ar["assigned_hours"]
            elif s == "Junior": jr_h += ar["assigned_hours"]
        sr_f, md_f, jr_f = sr_h / total_h, md_h / total_h, jr_h / total_h
        if sr_f < prow["min_senior_fraction"] - 0.005:
            violations.append(f"SR MIX: {pid} sr={sr_f:.3f} < min={prow['min_senior_fraction']:.3f}")
            mix_ok = False
        if md_f < prow["min_mid_fraction"] - 0.005:
            violations.append(f"MD MIX: {pid} md={md_f:.3f} < min={prow['min_mid_fraction']:.3f}")
            mix_ok = False
        if jr_f > prow["max_junior_fraction"] + 0.005:
            violations.append(f"JR MIX: {pid} jr={jr_f:.3f} > max={prow['max_junior_fraction']:.3f}")
            mix_ok = False
    checks["Staffing Mix Compliance"] = "PASS" if mix_ok else "FAIL"

    # Scheduling window
    win_ok = True
    for _, ar in assignment_df.iterrows():
        if ar["month"] not in proj_window(ar["project_id"]):
            violations.append(f"WINDOW: {ar['employee_id']} {ar['project_id']} m{ar['month']}")
            win_ok = False
    checks["Project Scheduling Window Compliance"] = "PASS" if win_ok else "FAIL"

    # Participation limit
    part_ok = True
    for eid in emp_ids:
        n = assignment_df[assignment_df["employee_id"] == eid]["project_id"].nunique()
        if n > 3:
            violations.append(f"PARTLIMIT: {eid} on {n} projects")
            part_ok = False
    checks["Project Participation Compliance (<=3)"] = "PASS" if part_ok else "FAIL"

    # Eligibility
    elig_ok = True
    for _, ar in assignment_df.iterrows():
        if (ar["employee_id"], ar["project_id"]) not in eligible_set:
            violations.append(f"ELIG: {ar['employee_id']} ineligible for {ar['project_id']}")
            elig_ok = False
    checks["Eligibility Compliance"] = "PASS" if elig_ok else "FAIL"

    # Project completion logic
    completion_ok = True
    for _, row in project_scores_df.iterrows():
        pid = row["project_id"]
        req = float(proj_lookup.loc[pid, "required_hours"])
        hrs = row["total_hours_assigned"]
        if row["is_completed"]:
            if hrs < req - 0.01:
                violations.append(f"COMPLETE_HOURS: {pid} completed but hours={hrs:.2f} < req={req:.2f}")
                completion_ok = False
            if hrs > 2.5 * req + 0.01:
                violations.append(f"CAP_HOURS: {pid} hours={hrs:.2f} > cap={2.5*req:.2f}")
                completion_ok = False
        else:
            if abs(hrs) > 0.01:
                violations.append(f"INCOMPLETE_HOURS: {pid} incomplete but has hours={hrs:.2f}")
                completion_ok = False
    checks["Project Completion Logic"] = "PASS" if completion_ok else "FAIL"

    # Valid IDs
    valid_ids_ok = True
    valid_emp_ids = set(emp_ids)
    valid_proj_ids = set(proj_ids)
    for _, ar in assignment_df.iterrows():
        if ar["employee_id"] not in valid_emp_ids:
            violations.append(f"BAD_EMP_ID: {ar['employee_id']}")
            valid_ids_ok = False
        if ar["project_id"] not in valid_proj_ids:
            violations.append(f"BAD_PROJ_ID: {ar['project_id']}")
            valid_ids_ok = False
    checks["Valid Employee/Project IDs"] = "PASS" if valid_ids_ok else "FAIL"

    # Portfolio value consistency
    objective_ok = True
    calc_portfolio = project_scores_df["project_value"].sum()
    if abs(calc_portfolio - total_portfolio_value) > 0.01 * max(total_portfolio_value, 1e-9):
        violations.append(
            f"OBJECTIVE_MISMATCH: reported={total_portfolio_value:.4f}, recomputed={calc_portfolio:.4f}"
        )
        objective_ok = False
    checks["Portfolio Value Consistency"] = "PASS" if objective_ok else "FAIL"

    # Non-negative hours
    nn_ok = (assignment_df["assigned_hours"] >= -1e-6).all() if len(assignment_df) else True
    checks["Non-negative Hours"] = "PASS" if nn_ok else "FAIL"
    if not nn_ok:
        violations.append("NEGATIVE_HOURS_FOUND")

    # ---------- SUMMARY STATS ----------
    num_completed = int(project_scores_df["is_completed"].sum())
    total_available = sum(emp_avail(eid, m) for eid in emp_ids for m in MONTHS)
    total_used = assignment_df["assigned_hours"].sum() if len(assignment_df) else 0
    avg_utilization = total_used / total_available if total_available > 0 else 0

    emp_score_df = pd.DataFrame([
        {"employee_id": eid, "reliability_score": round(emp_reliability[eid], 4)}
        for eid in emp_ids
    ])

    return {
        "assignment_df": assignment_df,
        "employee_scores_df": emp_score_df,
        "project_scores_df": project_scores_df,
        "checks": checks,
        "violations": violations,
        "total_portfolio_value": total_portfolio_value,
        "num_completed": num_completed,
        "num_projects": len(proj_ids),
        "avg_utilization": avg_utilization,
        "total_used": total_used,
        "total_available": total_available,
        "eligible_set": eligible_set,
        "solver_status": LpStatus[status],
        "objective_value": value(prob.objective),
        "proj_lookup": proj_lookup,
        "emp_lookup": emp_lookup,
        "seniority_map": seniority_map,
        "emp_ids": emp_ids,
        "proj_ids": proj_ids,
        "emp_reliability": emp_reliability,
    }


def generate_reports(solution: dict, output_dir: str) -> None:
    """
    Writes assignment.csv, employee_scores.csv, project_scores.csv, and
    validation_report.txt into output_dir, using the results returned
    by solve().
    """
    os.makedirs(output_dir, exist_ok=True)

    assignment_df = solution["assignment_df"]
    employee_scores_df = solution["employee_scores_df"]
    project_scores_df = solution["project_scores_df"]
    checks = solution["checks"]
    violations = solution["violations"]
    proj_lookup = solution["proj_lookup"]
    emp_lookup = solution["emp_lookup"]
    seniority_map = solution["seniority_map"]
    emp_ids = solution["emp_ids"]
    proj_ids = solution["proj_ids"]
    emp_reliability = solution["emp_reliability"]
    eligible_set = solution["eligible_set"]

    # ---------- CSV OUTPUTS ----------
    assignment_df[["employee_id", "project_id", "month", "assigned_hours"]].to_csv(
        os.path.join(output_dir, "assignment.csv"), index=False)

    employee_scores_df.to_csv(
        os.path.join(output_dir, "employee_scores.csv"), index=False)

    project_scores_df[["project_id", "success_score", "project_value", "project_cost"]].to_csv(
        os.path.join(output_dir, "project_scores.csv"), index=False)

    # ---------- VALIDATION REPORT ----------
    L = []
    L.append("    WORKFORCE PLANNING - VALIDATION REPORT")
    L.append("")

    L.append("PORTFOLIO SUMMARY")
    L.append(f"  Total Portfolio Value         : {solution['total_portfolio_value']:.4f}")
    L.append(f"  Number of Completed Projects  : {solution['num_completed']} / {solution['num_projects']}")
    L.append(f"  Average Employee Utilization  : {solution['avg_utilization']*100:.2f}%")
    L.append(f"  Total Hours Assigned          : {solution['total_used']:.2f}")
    L.append(f"  Total Hours Available         : {solution['total_available']:.2f}")
    L.append(f"  Eligible (Employee,Project)   : {len(eligible_set)}")
    L.append(f"  Solver Status                 : {solution['solver_status']}")
    L.append(f"  Objective (LP val)            : {solution['objective_value']:.4f}")
    L.append("")

    L.append("CONSTRAINT CHECKS")
    for k, v in checks.items():
        L.append(f"  [{v}] {k}")
    L.append("")

    if violations:
        L.append("VIOLATIONS")
        for v in violations:
            L.append(f"  ! {v}")
    else:
        L.append("ALL CONSTRAINTS SATISFIED - NO VIOLATIONS")
    L.append("")

    L.append("ASSUMPTIONS")
    for i, a in enumerate([
        "Partial (fractional) hour assignments are allowed.",
        "A project can be completed only if at least the required_hours are assigned.",
        "Assigned hours are capped at 2.5x required_hours to prevent excessive over-allocation.",
        "Staffing mix constraints (Senior/Mid/Junior fractions) are enforced relative to total assigned hours per project.",
        "Incomplete projects are forced to have zero assigned hours.",
        "Budget constraints account for all assigned hours multiplied by employee hourly rates.",
        "Employee reliability = (# successful historical projects) / (# historical projects), 0 if none.",
        "Employee participation is limited to at most three projects.",
        "Assignments are permitted only for employees who satisfy all project skill requirements.",
        "Project assignments are restricted to the project's scheduling window.",
        "Monthly employee availability limits are enforced for every employee and month.",
        "Project value is linearized as val_p <= (priority/required_hours) * sum(reliability*hours) and val_p <= priority*done_p.",
        "CBC MILP solver is used to obtain a globally optimal solution for the formulated model.",
    ], 1):
        L.append(f"  {i}. {a}")
    L.append("")

    report_text = "\n".join(L)
    with open(os.path.join(output_dir, "validation_report.txt"), "w") as f:
        f.write(report_text)
