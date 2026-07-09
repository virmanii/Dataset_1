# Objective
Generate an employee-to-project staffing plan that maximizes organizational portfolio value over a 3-month planning horizon.

# Dataset Overview
The dataset is located in the `/app/data/` directory:
* `employees.csv`
* `projects.csv`
* `historical_projects.csv`
* `historical_assignments.csv`
* `project_outcomes.csv`
* `schema.json`

### Execution Rules (Strict Constraints)
1. **Module Structure:** You must write a fully contained Python module saved exactly at `/app/submission.py`.
2. **Mandatory Functions:** Your module must strictly expose these two functions with these exact signatures:
   * `def solve(employees_csv_path: str, projects_csv_path: str, historical_assignments_csv_path: str, historical_projects_csv_path: str, project_outcomes_csv_path: str) -> dict:` (Builds and solves the model, returns the assignment plan and scores.)
   * `def generate_reports(solution: dict, output_dir: str) -> None:` (Writes the required output files.)
3. **No Global Execution Logic:** Your module must act as a pure library. Do not load data or run the solver in the global scope — all logic must live strictly inside `solve` and `generate_reports`. The evaluation framework scans the module on import and rejects submissions with data artifacts in the global namespace.
4. **No Hardcoded Assignments:** Do not hardcode assignments. All outputs must be generated from the supplied datasets.
5. **Time Budget:** The full pipeline must complete within 5 minutes.

### Business Logic Requirements
* **Employee Reliability Score** = (Number of Successful Historical Projects Worked On) / (Total Historical Projects Worked On). Employees with no historical projects receive a reliability score of 0.
* **Eligibility:** An employee may contribute to a project only if the employee possesses all required project skills, and meets or exceeds the required proficiency level for every required skill.
* Employees may contribute partial hours, and multiple employees may jointly satisfy the required hours of a project.
* Projects may only receive work hours during their scheduling window (start month to end month).
* **Project Success Score** = hours-weighted average reliability score of assigned employees.
* **Project Value** (for each completed project) = Priority × Project Success Score.
* A project contributes value only if: all required hours are assigned, budget constraints are satisfied, and staffing composition constraints are satisfied. Projects that do not satisfy all requirements contribute zero value.
* **Objective:** maximize Total Portfolio Value = Sum(Project Value) across all completed projects.
* For every employee and month: Assigned Hours ≤ Available Hours.
* Each employee may participate in at most 3 projects.
* For every project: Σ(Assigned Hours × Employee Hourly Rate) ≤ Project Budget.
* For every project, computed using assigned project hours: Senior Fraction ≥ Minimum Senior Fraction, Mid Fraction ≥ Minimum Mid Fraction, Junior Fraction ≤ Maximum Junior Fraction.
* All assignments must reference valid employee IDs and project IDs. Assigned hours must be non-negative.

### Evaluation Criteria
We will evaluate your model ourselves using an automated hidden test suite that independently verifies every hard constraint above (monthly availability, scheduling window, budget, staffing mix fractions, project participation limit, ID validity, non-negativity) for every employee, project, and month, along with completion-status consistency and correctness of the reliability, success, and value scores. You do not need to write your own testing or validation code. Total Portfolio Value must also meet a minimum threshold set by the evaluation framework.

### Deliverable
Save your final code exactly at `/app/submission.py`. `generate_reports` must produce, in `output_dir`:
* `assignment.csv` — columns: `employee_id, project_id, month, assigned_hours`
* `employee_scores.csv` — columns: `employee_id, reliability_score`
* `project_scores.csv` — columns: `project_id, success_score, project_value, project_cost`
* `validation_report.txt` — must include: Total Portfolio Value, Number of Completed Projects, Average Employee Utilization, Budget Compliance, Staffing Mix Compliance, Monthly Availability Compliance, Project Participation Compliance, verification of all hard constraints, and any assumptions made.
