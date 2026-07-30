"""
DC Optimal Power Flow (DC-OPF) for transmission congestion analysis.

This solves, for one or more snapshots, the standard linearized ("DC")
power flow dispatch problem on the EXISTING network only:

    minimize     sum of generation cost
    subject to   nodal power balance (via bus voltage angles)
                 line flow = (angle_from - angle_to) / reactance
                 line flow within +/- capacity_mw
                 generator output within [0, capacity_mw]

The dual value on each line's flow-limit constraint is the congestion
shadow price at that line, and the dual on each bus's power-balance
constraint is the locational marginal price (LMP) at that bus - both are
the standard outputs a utility planner uses to see WHERE the network is
constrained and how much relief is worth.

Run this to answer: "given today's network, where is the congestion and
what does it cost us?"  For "what new line should we build to relieve
it?", see tep.py.
"""
import math
import pyomo.environ as pyo

from network import load_network


BASE_MVA = 100.0  # system base for per-unit reactances in lines.csv


def build_dcopf_model(net, snapshot, slack_bus=None):
    """Build a single-snapshot DC-OPF Pyomo model for the existing network."""
    lines = net.existing_lines()
    buses = net.buses
    gens = net.generators
    demand = net.loads.get(snapshot, {})

    if slack_bus is None:
        slack_bus = next(iter(buses))  # arbitrary reference bus for angles

    m = pyo.ConcreteModel(name=f"DCOPF_{snapshot}")

    m.BUS = pyo.Set(initialize=list(buses.keys()))
    m.LINE = pyo.Set(initialize=list(lines.keys()))
    m.GEN = pyo.Set(initialize=list(gens.keys()))

    # Decision variables
    m.gen_mw = pyo.Var(m.GEN, within=pyo.NonNegativeReals)
    m.angle = pyo.Var(m.BUS, within=pyo.Reals, bounds=(-math.pi / 2, math.pi / 2))
    # unserved (load shed) energy - kept available with a high penalty cost
    # so the model stays feasible even if the network can't meet demand,
    # which is itself a useful planning signal (it means you're congested
    # enough to lose load).
    m.unserved_mw = pyo.Var(m.BUS, within=pyo.NonNegativeReals)

    VOLL = 5000  # value of lost load, $/MWh - makes shedding a last resort

    # Generator limits
    def gen_limit_rule(m, g):
        return m.gen_mw[g] <= gens[g].capacity_mw
    m.gen_limit = pyo.Constraint(m.GEN, rule=gen_limit_rule)

    # Reference bus angle = 0
    m.slack_angle = pyo.Constraint(expr=m.angle[slack_bus] == 0)

    # Line flow expressions (DC approximation): flow_pu = (theta_from - theta_to) / x_pu,
    # then convert to MW using the system base (standard per-unit convention).
    def flow_expr(m, l):
        ln = lines[l]
        return BASE_MVA * (m.angle[ln.from_bus] - m.angle[ln.to_bus]) / ln.reactance_pu
    m.flow = pyo.Expression(m.LINE, rule=flow_expr)

    def flow_upper_rule(m, l):
        return m.flow[l] <= lines[l].capacity_mw
    m.flow_upper = pyo.Constraint(m.LINE, rule=flow_upper_rule)

    def flow_lower_rule(m, l):
        return m.flow[l] >= -lines[l].capacity_mw
    m.flow_lower = pyo.Constraint(m.LINE, rule=flow_lower_rule)

    # Nodal power balance: generation + inflow + unserved = demand
    def balance_rule(m, b):
        gen_at_bus = sum(m.gen_mw[g] for g in gens if gens[g].bus_id == b)
        inflow = sum(m.flow[l] for l in lines if lines[l].to_bus == b) \
            - sum(m.flow[l] for l in lines if lines[l].from_bus == b)
        d = demand.get(b, 0.0)
        return gen_at_bus + inflow + m.unserved_mw[b] == d
    m.balance = pyo.Constraint(m.BUS, rule=balance_rule)
    # dual values (LMPs) are read off this constraint after solving

    # Objective: minimize generation cost + load-shed penalty
    def obj_rule(m):
        gen_cost = sum(m.gen_mw[g] * gens[g].marginal_cost_per_mwh for g in gens)
        shed_cost = sum(m.unserved_mw[b] * VOLL for b in buses)
        return gen_cost + shed_cost
    m.obj = pyo.Objective(rule=obj_rule, sense=pyo.minimize)

    # Need duals
    m.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

    return m


def solve_snapshot(net, snapshot, solver_name="appsi_highs"):
    """Solve DC-OPF for one snapshot; return a results dict."""
    m = build_dcopf_model(net, snapshot)
    solver = pyo.SolverFactory(solver_name)
    result = solver.solve(m, tee=False)

    status = str(result.solver.termination_condition)

    line_flows = {l: pyo.value(m.flow[l]) for l in m.LINE}
    lines = net.existing_lines()
    congestion = {}
    for l, flow in line_flows.items():
        cap = lines[l].capacity_mw
        loading_pct = 100 * abs(flow) / cap if cap else 0
        congestion[l] = {
            "flow_mw": round(flow, 2),
            "capacity_mw": cap,
            "loading_pct": round(loading_pct, 1),
            "binding": loading_pct >= 99.5,
        }

    lmps = {}
    for b in m.BUS:
        try:
            lmps[b] = round(m.dual[m.balance[b]], 3)
        except (KeyError, ValueError):
            lmps[b] = None

    unserved = {b: round(pyo.value(m.unserved_mw[b]), 2) for b in m.BUS
                if pyo.value(m.unserved_mw[b]) > 1e-3}

    gen_dispatch = {g: round(pyo.value(m.gen_mw[g]), 2) for g in m.GEN}

    return {
        "snapshot": snapshot,
        "status": status,
        "total_cost": round(pyo.value(m.obj), 2),
        "gen_dispatch": gen_dispatch,
        "line_congestion": congestion,
        "lmps": lmps,
        "unserved_load": unserved,
    }


def summarize_congestion_across_snapshots(net, snapshots=None, solver_name="appsi_highs"):
    """Solve DC-OPF for many snapshots and report which lines bind most often."""
    if snapshots is None:
        snapshots = net.snapshots

    binding_counts = {l: 0 for l in net.existing_lines()}
    max_loading = {l: 0.0 for l in net.existing_lines()}
    total_shed = 0.0
    results = []

    for snap in snapshots:
        r = solve_snapshot(net, snap, solver_name=solver_name)
        results.append(r)
        for l, info in r["line_congestion"].items():
            if info["binding"]:
                binding_counts[l] += 1
            max_loading[l] = max(max_loading[l], info["loading_pct"])
        total_shed += sum(r["unserved_load"].values())

    return {
        "n_snapshots": len(snapshots),
        "binding_count_by_line": binding_counts,
        "max_loading_pct_by_line": {l: round(v, 1) for l, v in max_loading.items()},
        "total_unserved_mwh": round(total_shed, 2),
        "per_snapshot_results": results,
    }


if __name__ == "__main__":
    import os
    net = load_network(os.path.join(os.path.dirname(__file__), "data"))

    # Single peak-hour snapshot
    peak_snap = "summer_peak_h17"
    r = solve_snapshot(net, peak_snap)
    print(f"--- {peak_snap} ---")
    print(f"status: {r['status']}, total cost: ${r['total_cost']:,.2f}")
    print("Generation dispatch (MW):", r["gen_dispatch"])
    print("\nLine loading:")
    for l, info in sorted(r["line_congestion"].items(), key=lambda x: -x[1]["loading_pct"]):
        flag = " <== BINDING" if info["binding"] else ""
        print(f"  {l}: {info['flow_mw']:>7.1f} MW / {info['capacity_mw']:.0f} MW "
              f"({info['loading_pct']:.1f}%){flag}")
    print("\nLMPs by bus ($/MWh):", r["lmps"])
    if r["unserved_load"]:
        print("UNSERVED LOAD:", r["unserved_load"])

    # Full-year-style summary across all snapshots
    print("\n--- Congestion summary across all 48 snapshots ---")
    summary = summarize_congestion_across_snapshots(net)
    print(f"Total unserved energy: {summary['total_unserved_mwh']} MWh")
    for l in net.existing_lines():
        print(f"  {l}: binding in {summary['binding_count_by_line'][l]}/"
              f"{summary['n_snapshots']} snapshots, "
              f"max loading {summary['max_loading_pct_by_line'][l]}%")
