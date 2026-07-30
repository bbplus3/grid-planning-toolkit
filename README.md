# Transmission Network Planning Model

A DC-power-flow-based transmission planning toolkit in Python/Pyomo. It does
two things:

1. **Congestion analysis** (`dcopf.py`) — given your existing network and a
   set of load conditions, finds where the grid is congested, what it's
   costing you (via locational marginal prices), and whether any load has to
   be shed.
2. **Expansion planning** (`tep.py`) — given a list of candidate (not-yet-built)
   lines with costs, decides which ones are worth building to relieve that
   congestion, trading off capital cost against operating/reliability
   benefit.

It ships with a synthetic 9-bus, 3-zone sample system (`generate_sample_data.py`)
so everything runs out of the box — swap in your own utility's data using the
same CSV schema and the models work unchanged.

## Quick start

```bash
pip install pyomo networkx matplotlib --break-system-packages
# solver - GLPK is free and used by default; swap in CBC/Gurobi/CPLEX if you have them
apt-get install -y glpk-utils     # or: conda install -c conda-forge glpk

python3 generate_sample_data.py   # writes data/*.csv
python3 network.py                # sanity-check the data loads
python3 dcopf.py                  # congestion analysis on the sample system
python3 tep.py                    # expansion planning recommendation
python3 visualize.py              # network + congestion + expansion plan diagrams -> outputs/
python3 interactive_visualize.py  # same diagrams, but as draggable/zoomable HTML -> outputs/
python3 gnn_powerflow.py          # trains a GNN to approximate power flow (see below)
```

## How the model works

**DC power flow approximation.** Like virtually all transmission planning
tools (PyPSA, PLEXOS, etc.), this uses the linearized "DC" power flow model
rather than full AC power flow: it ignores reactive power/voltage magnitude
and assumes flow on a line is proportional to the voltage-angle difference
across it, divided by the line's reactance. This is standard for planning
studies (it's fast, always solves to a clean optimum, and captures the
Kirchhoff's-law loop-flow effects that actually drive congestion) — it is
*not* adequate for detailed operational/voltage studies, which need full AC
power flow (e.g. via `pandapower` or `PyPSA` with AC solvers).

**Congestion model (`dcopf.py`).** For each snapshot (a specific hour/load
condition), it minimizes total generation cost subject to power balance at
every bus and flow limits on every existing line. It reports:
- line-by-line MW flow and % of thermal capacity used (which lines are binding)
- locational marginal prices (LMPs) at each bus — the dual value of the
  power-balance constraint, i.e. the cost of serving one more MW there
- unserved load, if the network genuinely cannot deliver enough power
  anywhere (a high per-MWh penalty, "value of lost load" = $5,000/MWh by
  default, keeps this a last resort rather than a free option)

**Expansion planning model (`tep.py`).** Adds a binary "build/don't build"
decision for each candidate line, solved jointly across *all* snapshots at
once (so a line that helps in 40 of 48 hours is valued properly, not judged
on one hour). It uses the standard "disjunctive" or "big-M" formulation:
a candidate line's physical power-flow equation is only enforced when its
build variable is 1; when 0, its flow is forced to zero and it's effectively
absent from the network. The objective minimizes capital cost (one-time) +
operating cost + unserved-load cost (both annualized from your sample
snapshots via `annualization_factor`, default `8760 / n_snapshots`).

This is a mixed-integer linear program (MILP) — still fast for tens of
candidate lines, but scales worse than the LP-only congestion model as the
number of candidates grows (2^n combinations in the worst case, though GLPK's
branch-and-bound is much smarter than that in practice).

## Adapting this to your real network

Replace the four CSVs in `data/` with your own data, keeping the same
columns:

| File | Columns | Notes |
|---|---|---|
| `buses.csv` | `bus_id, name, zone, base_kv` | one row per substation/bus |
| `lines.csv` | `line_id, from_bus, to_bus, reactance_pu, capacity_mw, status, length_km, cost_million_usd` | `status` is `existing` or `candidate`; `cost_million_usd` only needed for candidates |
| `generators.csv` | `gen_id, bus_id, name, capacity_mw, marginal_cost_per_mwh, fuel_type` | one row per generating unit or aggregated plant |
| `loads.csv` | `snapshot, bus_id, hour, season, demand_mw` | one row per (snapshot, bus) — a "snapshot" is any label for a specific hour/condition you want to study |

**Where to get real numbers:**
- `reactance_pu`: from your utility's transmission planning model /
  short-circuit study data, or FERC Form 715 filings for U.S. utilities;
  needs to be on a consistent MVA base (default here is 100 MVA — change
  `BASE_MVA` in `dcopf.py` and `tep.py` if yours differs)
- `capacity_mw`: line thermal ratings (summer/winter emergency ratings are
  often different — you may want two scenario runs)
- Renewable generators: since this model treats `capacity_mw` as a hard
  cap, for wind/solar you'll likely want an additional per-snapshot
  availability factor (e.g. multiply capacity by a capacity-factor column
  in a new CSV) rather than a single static number — that's a small,
  contained change to `gen_limit_rule` in `dcopf.py`/`tep.py`.

**Scaling up:** for a network with dozens of buses and hundreds of
snapshots, consider (a) reducing snapshots to a representative subset
(e.g. clustering hours into a handful of representative days), and (b)
switching from GLPK to a faster commercial solver (Gurobi/CPLEX) for the
MILP in `tep.py`, since branch-and-bound performance matters more as the
number of candidate lines grows.

## File overview

```
network.py               - CSV data loader (Bus, Line, Generator, Network classes)
generate_sample_data.py  - writes the sample 9-bus system to data/
dcopf.py                 - congestion analysis (DC-OPF, one or many snapshots)
tep.py                   - expansion planning (which candidate lines to build)
visualize.py             - network diagrams (plain, congestion-colored, expansion plan)
interactive_visualize.py - same diagrams as draggable/zoomable HTML (pyvis/vis.js)
gnn_powerflow.py         - GNN that learns to approximate DC power flow (see above)
app.py                   - Streamlit browser UI wrapping the whole toolkit (see above)
requirements.txt         - pip install -r requirements.txt to get everything at once
data/                    - buses.csv, lines.csv, generators.csv, loads.csv
outputs/                 - generated PNG diagrams land here
```

## Streamlit app (`app.py`)

A browser UI wrapping everything above — no code editing needed to explore
the sample system or try your own network data.

```bash
pip install -r requirements.txt   # or: pip install pyomo networkx matplotlib pyvis pandas streamlit torch
streamlit run app.py
```

Opens in your browser (usually `http://localhost:8501`) with four tabs:

- **Network Overview** — bus/line/generator tables plus a draggable network diagram
- **Congestion Analysis** — pick a snapshot, run DC-OPF, see line loading, LMPs,
  and a diagram colored by congestion; also a "run full summary" button that
  solves every snapshot to show which lines bind most often
- **Expansion Planning** — runs the MILP and shows which candidate lines to
  build, with a green-highlighted diagram
- **GNN Power Flow** — train the graph neural network from `gnn_powerflow.py`
  with adjustable sample count/epochs, right in the browser (needs `torch`)

The sidebar also lets you upload your own `buses.csv`, `lines.csv`,
`generators.csv`, and `loads.csv` (all four at once, matching the schema
below) to point the whole app at a different network without touching any
code.

## Learning power flow with a GNN (`gnn_powerflow.py`)

`pip install torch` (that's the only new dependency - no torch_geometric,
so nothing to fight with on Windows) then `python gnn_powerflow.py`.

**What it does:** trains a graph neural network to approximate DC power
flow - given net injections (generation minus demand) at every bus, predict
each bus's voltage angle, then derive line flows from those angles using
the same physics formula as the exact solve. The GNN's message-passing
layers use each line's susceptance (1/reactance) as the edge weight, so
the network's topology and physical characteristics are baked into the
architecture, not just learned from scratch.

**Be aware of the honest tradeoff this script prints at the end:** at this
toy 9-bus scale, an exact linear solve (`numpy.linalg.solve` on the
admittance matrix) is both exact and faster than the trained GNN's forward
pass - there's no practical reason to use the GNN here. It's included to
demonstrate the *technique*, which becomes genuinely useful at scale:
utilities run contingency screening across thousands of N-1/N-2 outage
combinations, and a trained surrogate that can evaluate many scenarios (or
generalize to topology changes) in one batched forward pass can beat
re-solving or refactorizing a large admittance matrix thousands of times.
If you want to push this further, the natural next step is training across
*varied topologies* (e.g., randomly drop a line to simulate an outage in
each training sample) rather than just varied injections on one fixed
topology - that's what would let the GNN actually generalize to
contingencies it wasn't explicitly solved for.

## Sample system results (for reference)

Running the sample data as-is: the wind-farm interconnection line (bus 3 to
bus 1) is congested in 47 of 48 sample hours, and the North-Central tie line
is congested in 13 of 48 — these are the real bottlenecks in the fictional
system. The expansion model, given the candidate lines and costs in
`lines.csv`, currently recommends **not** building any of them — the
capital cost ($27-42M) exceeds the annualized congestion cost it would
relieve (~$20M/yr) at the default $5,000/MWh value of lost load. Try
lowering candidate costs or raising VOLL in `dcopf.py`/`tep.py` to see the
recommendation flip, or add your own more attractive candidate line.
