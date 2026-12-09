# HamilToniQ — Interactive Web Demo

A Streamlit web interface for the supplied HamilToniQ QAOA project. The app preserves the original graph instances, X/XY mixer constructions, alternating QAOA circuit, negative Max-Cut objective convention, COBYLA optimization, and greedy `find_sub_group` coupling-map scheduler.

## Features

- Interactive QAOA Max-Cut lab for Standard, Three-Regular, and SK graph instances.
- X, XY Ring, XY Parity, and XY Full mixers.
- COBYLA optimization using exact Qiskit statevector expectation values.
- Approximation ratio, optimal-state probability, top solution bitstrings, and circuit metrics.
- Side-by-side mixer benchmark with CSV export.
- Coupling-map XY interaction scheduler using the original greedy grouping strategy.
- Custom coupling-map input and downloadable experiment results.

## Run locally

Python 3.10–3.12 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Deploy online with Streamlit Community Cloud

1. Create a new GitHub repository, for example `HamilToniQ-Web`.
2. Upload `app.py`, `quantum_engine.py`, `requirements.txt`, and this README to the repository root.
3. Visit https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
5. Deploy. Streamlit will install the packages from `requirements.txt` and provide a public URL.

No API key is needed for the simulator-based app.

## Google Colab and IBM Quantum

Use the original notebook for extended experiments and development. The website is a separate presentation interface that runs the same core QAOA/mixer concepts. The current web app uses exact statevector simulation; it does not submit jobs to IBM Quantum hardware. A future hardware tab can be added with IBM Runtime credentials stored in Streamlit Secrets, never hard-coded in source code.

## Scope and scientific notes

- The original Standard graph implicitly gains vertex 4 from its edge list; this is retained for compatibility.
- The original SK instance is a complete 7-node graph. The README describes the SK model as random interactions, but the notebook's actual graph constructor does not assign random edge weights; this web app preserves the notebook implementation rather than silently changing the model.
- `find_sub_group` is a greedy edge-coloring scheduler. It returns a valid conflict-free grouping but does not prove a globally minimum schedule.
- Exact statevector simulation is intended for the small graph instances in this demonstration and scales exponentially with qubit count.
- A simulator result is not a real-QPU result. Hardware runs and IBM Runtime error mitigation are optional and require separate configuration/access.
