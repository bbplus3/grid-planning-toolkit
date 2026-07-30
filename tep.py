"""
Transmission Expansion Planning (TEP): decide WHICH candidate lines to
build to minimize total cost (annualized investment + operating cost +
unserved-load penalty) across a set of representative snapshots.

This extends the DC-OPF in dcopf.py by adding binary build decisions for
each candidate line. A candidate line only enforces its power-flow
equation (flow = angle_diff / reactance) when built; this is modeled with
the standard "disjunctive" big-M formulation:

    -M*(1-build) <= flow - (angle_from - angle_to)*BASE_MVA/x <= M*(1-build)
    -build*capacity <= flow <= build*capacity

When build=0, the flow is free to be anything within [-M, M] but is also
forced to 0 by the capacity constraint (0 <= flow <= 0), i.e. the line
carries no power and is excluded from the network. When build=1, the flow
is pinned to the physical DC power-flow equation and bounded by capacity,
exactly like an existing line.

This is a mixed-integer linear program (MILP) - one binary variable per
candidate line, solved once across all snapshots simultaneously so the
model correctly values a line that helps in many hours vs. one that only
helps in a single peak hour.
"""
import os
import pyomo.environ as pyo

from network import load_network
from dcopf import BASE_MVA

BIG_M = 500  # MW-equivalent big-M; should exceed any plausible angle-driven flow


def build_tep_model(net, snapshots, annualization_factor=1.0, slack_bus=None):
    """
    annualization_factor: multiplies the operating-cost side so it's
    comparable to the (already annual-ish) candidate line capital costs.
    E.g. if your snapshots represent 48 sample hours standing in for a
    full year, set this to (8760 / 48) so operating costs scale up to an
    annual-equivalent figure comparable to the line cost_million_usd.
    """
    all_lines = net.lines
    existing = net.existing_lines()
    candidates = net.candidate_lines()
    buses = net.buses
    gens = net.generators

    if slack_bus is None:
        slack_bus = next(iter(buses))

    m = pyo.ConcreteModel(name="TEP")

    m.BUS = pyo.Set(initialize=list(buses.keys()))
    m.LINE = pyo.Set(initialize=list(all_lines.keys()))
    m.EXISTING = pyo.Set(initialize=list(existing.keys()))
    m.CANDIDATE = pyo.Set(initialize=list(candidates.keys()))
    m.GEN = pyo.Set(initialize=list(gens.keys()))
    m.SNAP = pyo.Set(initialize=list(snapshots))

    # Build decision: 1 candidate line -> 1 binary variable (shared across all snapshots)
    m.build = pyo.Var(m.CANDIDATE, within=pyo.Binary)

    # Per-snapshot dispatch variables
    m.gen_mw = pyo.Var(m.GEN, m.SNAP, within=pyo.NonNegativeReals)
    m.angle = pyo.Var(m.LINE, m.SNAP, within=pyo.Reals)  # placeholder, replaced below
    del m.angle
    m.angle = pyo.Var(m.BUS, m.SNAP, within=pyo.Reals, bounds=(-1.571, 1.571))
    m.flow = pyo.Var(m.LINE, m.SNAP, within=pyo.Reals)
    m.unserved_mw = pyo.Var(m.BUS, m.SNAP, within=pyo.NonNegativeReals)

    VOLL = 5000

    def gen_limit_rule(m, g, s):
        return m.gen_mw[g, s] <= gens[g].capacity_mw
    m.gen_limit = pyo.Constraint(m.GEN, m.SNAP, rule=gen_limit_rule)

    def slack_rule(m, s):
        return m.angle[slack_bus, s] == 0
    m.slack_angle = pyo.Constraint(m.SNAP, rule=slack_rule)

    # Existing lines: flow always follows the physical equation, bounded by capacity
    def exist_flow_eq_rule(m, l, s):
        ln = existing[l]
        return m.flow[l, s] == BASE_MVA * (m.angle[ln.from_bus, s] - m.angle[ln.to_bus, s]) / ln.reactance_pu
    m.exist_flow_eq = pyo.Constraint(m.EXISTING, m.SNAP, rule=exist_flow_eq_rule)

    def exist_upper_rule(m, l, s):
        return m.flow[l, s] <= existing[l].capacity_mw
    m.exist_upper = pyo.Constraint(m.EXISTING, m.SNAP, rule=exist_upper_rule)

    def exist_lower_rule(m, l, s):
        return m.flow[l, s] >= -existing[l].capacity_mw
    m.exist_lower = pyo.Constraint(m.EXISTING, m.SNAP, rule=exist_lower_rule)

    # Candidate lines: disjunctive big-M formulation gated by m.build[l]
    def cand_upper_bigM_rule(m, l, s):
        ln = candidates[l]
        phys = BASE_MVA * (m.angle[ln.from_bus, s] - m.angle[ln.to_bus, s]) / ln.reactance_pu
        return m.flow[l, s] - phys <= BIG_M * (1 - m.build[l])
    m.cand_upper_bigM = pyo.Constraint(m.CANDIDATE, m.SNAP, rule=cand_upper_bigM_rule)

    def cand_lower_bigM_rule(m, l, s):
        ln = candidates[l]
        phys = BASE_MVA * (m.angle[ln.from_bus, s] - m.angle[ln.to_bus, s]) / ln.reactance_pu
        return m.flow[l, s] - phys >= -BIG_M * (1 - m.build[l])
    m.cand_lower_bigM = pyo.Constraint(m.CANDIDATE, m.SNAP, rule=cand_lower_bigM_rule)

    def cand_cap_upper_rule(m, l, s):
        return m.flow[l, s] <= candidates[l].capacity_mw * m.build[l]
    m.cand_cap_upper = pyo.Constraint(m.CANDIDATE, m.SNAP, rule=cand_cap_upper_rule)

    def cand_cap_lower_rule(m, l, s):
        return m.flow[l, s] >= -candidates[l].capacity_mw * m.build[l]
    m.cand_cap_lower = pyo.Constraint(m.CANDIDATE, m.SNAP, rule=cand_cap_lower_rule)

    # Nodal power balance
    def balance_rule(m, b, s):
        gen_at_bus = sum(m.gen_mw[g, s] for g in gens if gens[g].bus_id == b)
        inflow = sum(m.flow[l, s] for l in all_lines if all_lines[l].to_bus == b) \
            - sum(m.flow[l, s] for l in all_lines if all_lines[l].from_bus == b)
        d = net.loads.get(s, {}).get(b, 0.0)
        return gen_at_bus + inflow + m.unserved_mw[b, s] == d
    m.balance = pyo.Constraint(m.BUS, m.SNAP, rule=balance_rule)

    # Objective: candidate line investment (one-time, in $) + annualized operating cost
    def obj_rule(m):
        invest_cost = sum(m.build[l] * candidates[l].cost_million_usd * 1e6 for l in m.CANDIDATE)
        op_cost = annualization_factor * sum(
            m.gen_mw[g, s] * gens[g].marginal_cost_per_mwh
            for g in m.GEN for s in m.SNAP
        )
        shed_cost = annualization_factor * sum(
            m.unserved_mw[b, s] * VOLL for b in m.BUS for s in m.SNAP
        )
        return invest_cost + op_cost + shed_cost
    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    return m


def solve_tep(net, snapshots=None, annualization_factor=None, solver_name="appsi_highs"):
    if snapshots is None:
        snapshots = net.snapshots
    if annualization_factor is None:
        # scale sample-hour operating costs up to a full-year-equivalent
        # so they're comparable to one-time capital costs
        annualization_factor = 8760 / len(snapshots)

    m = build_tep_model(net, snapshots, annualization_factor=annualization_factor)
    solver = pyo.SolverFactory(solver_name)
    result = solver.solve(m, tee=False)

    status = str(result.solver.termination_condition)
    built = {l: bool(round(pyo.value(m.build[l]))) for l in m.CANDIDATE}
    total_shed = sum(pyo.value(m.unserved_mw[b, s]) for b in m.BUS for s in m.SNAP)
    invest = sum(pyo.value(m.build[l]) * net.candidate_lines()[l].cost_million_usd for l in m.CANDIDATE)

    return {
        "status": status,
        "objective_usd": round(pyo.value(m.obj), 2),
        "lines_to_build": [l for l, b in built.items() if b],
        "build_decision": built,
        "total_capital_cost_million_usd": round(invest, 2),
        "total_unserved_mwh_sample": round(total_shed, 2),
        "annualization_factor": annualization_factor,
    }


if __name__ == "__main__":
    net = load_network(os.path.join(os.path.dirname(__file__), "data"))

    print("=== Baseline (no new lines allowed) reference: see dcopf.py output ===\n")

    print("=== Transmission Expansion Planning ===")
    result = solve_tep(net)
    print(f"status: {result['status']}")
    print(f"lines recommended for construction: {result['lines_to_build']}")
    print(f"total capital cost: ${result['total_capital_cost_million_usd']}M")
    print(f"remaining unserved energy (sample snapshots): {result['total_unserved_mwh_sample']} MWh")
    print(f"objective (annualized $): ${result['objective_usd']:,.0f}")
    print("\nPer-candidate build decision:")
    for l, built in result["build_decision"].items():
        cand = net.candidate_lines()[l]
        print(f"  {l} ({cand.from_bus}->{cand.to_bus}, ${cand.cost_million_usd}M, "
              f"{cand.capacity_mw}MW): {'BUILD' if built else 'do not build'}")
