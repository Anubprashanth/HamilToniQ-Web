from __future__ import annotations
import io
import time
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import streamlit as st
from quantum_engine import (
    QAOA_Graph_Creator, MIXERS, PROBLEMS, optimize_qaoa,
    find_sub_group, circuit_metrics, evaluate_theta,
)

st.set_page_config(page_title="Quantum Edge | Quantum Optimization Lab", page_icon="⚛️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] {font-family: 'Manrope', sans-serif;}
.stApp {background: radial-gradient(circle at 85% 0%, #172554 0, #0b1020 32%, #080d18 75%); color:#edf2ff;}
.block-container {padding-top:2rem; max-width:1400px;}
.hero {padding:1.5rem 1.7rem; border:1px solid #293755; border-radius:20px; background:linear-gradient(115deg,rgba(19,34,62,.96),rgba(14,22,39,.88)); margin-bottom:1.1rem;}
.eyebrow {font-family:'DM Mono',monospace; color:#8dd9ff; letter-spacing:.16em; font-size:.75rem;}
.hero h1 {font-size:2.6rem; margin:.35rem 0; color:#f5f8ff; font-weight:800;}
.hero p {color:#b7c5dd; max-width:850px; margin-bottom:.3rem;}
.metric {background:#111c30; border:1px solid #293755; padding:1rem; border-radius:15px; min-height:105px;}
.metric-label {color:#93a7c7; font-size:.78rem; text-transform:uppercase; letter-spacing:.08em;}
.metric-value {font-size:1.75rem; font-weight:800; color:#f2f7ff; margin-top:.2rem;}
.section-note {color:#aab9d1; font-size:.9rem;}
div[data-testid="stMetric"] {background:#111c30; padding:12px 16px; border:1px solid #293755; border-radius:14px;}
.stTabs [data-baseweb="tab-list"] {gap:8px;}
.stTabs [data-baseweb="tab"] {background:#111c30; border-radius:10px 10px 0 0; padding:10px 18px;}
.stButton>button {border-radius:10px; font-weight:700;}
code, pre {font-family:'DM Mono',monospace;}
</style>
<div class="hero">
  <div class="eyebrow">QUANTUM OPTIMIZATION • QAOA • MIXER HAMILTONIANS</div>
  <h1>HamilToniQ</h1>
  <p>Interactive research lab for comparing QAOA mixer Hamiltonians, exploring Max-Cut instances, and reducing XY-mixer circuit depth with hardware-aware scheduling.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ⚛️ Experiment setup")
    problem = st.selectbox("Optimization problem", PROBLEMS, index=0)
    mixer_label = st.selectbox("Mixer Hamiltonian", list(MIXERS.keys()), index=2)
    p = st.slider("QAOA layers (p)", 1, 3, 1)
    maxiter = st.slider("COBYLA iterations", 20, 250, 80, 10)
    seed = st.number_input("Random seed", min_value=0, max_value=99999, value=7)
    st.caption("Simulation uses an exact statevector. No IBM Quantum account or paid QPU time is required.")
    run = st.button("▶ Run QAOA optimization", type="primary", use_container_width=True)

# Session state lets judges move between tabs without rerunning the optimizer.
if "qaoa_result" not in st.session_state:
    st.session_state.qaoa_result = None
if run:
    graph_now = QAOA_Graph_Creator(problem)
    with st.spinner("Building the QAOA circuit and running COBYLA optimization..."):
        started = time.perf_counter()
        result = optimize_qaoa(graph_now, MIXERS[mixer_label], p=p, maxiter=maxiter, seed=int(seed))
        result["elapsed_seconds"] = time.perf_counter() - started
        result["problem"] = problem
        result["mixer_label"] = mixer_label
        result["p"] = p
        st.session_state.qaoa_result = result

result = st.session_state.qaoa_result

tab1, tab2, tab3, tab4 = st.tabs(["🧪 QAOA Lab", "📊 Mixer Benchmark", "🔧 Hardware-Aware XY", "📘 About & Method"])

with tab1:
    graph = QAOA_Graph_Creator(problem)
    left, right = st.columns([1.05, 1.25])
    with left:
        st.subheader("Problem graph")
        fig, ax = plt.subplots(figsize=(5, 3.7))
        pos = nx.spring_layout(graph, seed=12)
        nx.draw_networkx(graph, pos=pos, ax=ax, node_color="#72d6f5", edge_color="#8092b5", node_size=650, font_color="#0a1427", font_weight="bold", width=1.8)
        ax.set_axis_off(); fig.patch.set_alpha(0)
        st.pyplot(fig, use_container_width=True); plt.close(fig)
        st.caption(f"{graph.number_of_nodes()} vertices • {graph.number_of_edges()} interactions • adjacency variance {nx.to_numpy_array(graph).var():.3f}")
    with right:
        st.subheader("Optimization result")
        if result is None:
            st.info("Choose the experiment settings in the sidebar, then click **Run QAOA optimization**.")
            st.markdown("**What happens when you run it?** The app prepares a uniform superposition, alternates the problem unitary with your selected mixer, and uses COBYLA to tune the circuit parameters.")
        else:
            cols = st.columns(4)
            values = [("Expected cut", f"{result['expected_cut']:.3f}"),("Best possible cut", str(result['optimum_cut'])),("Approximation ratio", f"{result['approximation_ratio']:.1%}"),("Optimal-state probability", f"{result['optimal_probability']:.1%}")]
            for c,(label,value) in zip(cols,values):
                c.metric(label,value)
            st.caption(f"{result['problem']} • {result['mixer_label']} • p={result['p']} • {result['optimizer_evaluations']} objective evaluations • {result['elapsed_seconds']:.2f}s")
            st.success("Optimizer completed. The objective is the negative Max-Cut value, matching the original notebook's minimization convention.")
            st.write("**Optimized parameters** (β values followed by γ values)")
            st.code([round(x,5) for x in result["theta"]], language="python")
    if result is not None:
        st.divider(); st.subheader("Most probable measured states (exact probabilities)")
        df = pd.DataFrame(result["top_states"], columns=["Bitstring", "Probability", "Cut value"])
        st.dataframe(df.style.format({"Probability":"{:.3%}"}), use_container_width=True, hide_index=True)
        st.download_button("⬇ Download state probabilities CSV", df.to_csv(index=False), file_name="hamiltoniq_state_probabilities.csv", mime="text/csv")
        st.subheader("Circuit structure")
        cm = circuit_metrics(result["circuit"])
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Qubits",cm["qubits"]); c2.metric("Circuit depth",cm["depth"]); c3.metric("Total gates",cm["gate_count"]); c4.metric("Two-qubit gates",cm["two_qubit_gates"])
        st.json(cm["gate_breakdown"])
        with st.expander("View QAOA circuit (text drawing)"):
            st.code(str(result["circuit"]))

with tab2:
    st.subheader("Compare all four mixer Hamiltonians")
    st.markdown('<p class="section-note">Each mixer is optimized on the same graph and with the same layer count, COBYLA budget, and random seed. This makes the comparison more meaningful.</p>', unsafe_allow_html=True)
    bench_problem = st.selectbox("Benchmark graph", PROBLEMS, key="bench_problem")
    bench_p = st.selectbox("Benchmark layers", [1,2], index=0, key="bench_p")
    bench_iters = st.slider("Iterations per mixer", 20, 160, 60, 10, key="bench_iters")
    if st.button("Run four-mixer benchmark", type="primary"):
        rows=[]; g=QAOA_Graph_Creator(bench_problem)
        bar=st.progress(0)
        for idx,(label,key) in enumerate(MIXERS.items()):
            with st.spinner(f"Optimizing {label}..."):
                t0=time.perf_counter(); r=optimize_qaoa(g,key,p=bench_p,maxiter=bench_iters,seed=int(seed)); elapsed=time.perf_counter()-t0
                cm=circuit_metrics(r["circuit"])
                rows.append({"Mixer":label,"Expected cut":r["expected_cut"],"Approximation ratio":r["approximation_ratio"],"Optimal probability":r["optimal_probability"],"Circuit depth":cm["depth"],"2-qubit gates":cm["two_qubit_gates"],"Evaluations":r["optimizer_evaluations"],"Runtime (s)":elapsed})
            bar.progress((idx+1)/len(MIXERS))
        st.session_state.benchmark_rows=rows
    if st.session_state.get("benchmark_rows"):
        bdf=pd.DataFrame(st.session_state.benchmark_rows)
        st.dataframe(bdf.style.format({"Expected cut":"{:.3f}","Approximation ratio":"{:.1%}","Optimal probability":"{:.1%}","Runtime (s)":"{:.2f}"}),use_container_width=True,hide_index=True)
        metric=st.selectbox("Chart metric",["Approximation ratio","Optimal probability","Circuit depth","2-qubit gates","Runtime (s)"])
        chart=bdf.set_index("Mixer")[[metric]]
        st.bar_chart(chart)
        st.download_button("⬇ Download benchmark CSV",bdf.to_csv(index=False),file_name="hamiltoniq_mixer_benchmark.csv",mime="text/csv")
    else:
        st.info("Run the benchmark to generate a side-by-side comparison. The benchmark can take longer than a single QAOA run.")

with tab3:
    st.subheader("Hardware-aware XY-mixer scheduling")
    st.markdown('<p class="section-note">The original HamilToniQ idea groups coupling-map edges into parallel steps. Edges sharing a qubit must be placed in different steps.</p>',unsafe_allow_html=True)
    preset = st.selectbox("Coupling-map example",["HamilToniQ 13-qubit example","Small line (5 qubits)","Small grid (3×3)"])
    if preset=="HamilToniQ 13-qubit example":
        n=13; edges=[(0,1),(1,2),(1,3),(0,4),(4,5),(4,6),(3,5),(0,10),(10,11),(10,12),(6,12),(0,7),(7,9),(7,8)]
    elif preset=="Small line (5 qubits)":
        n=5; edges=[(0,1),(1,2),(2,3),(3,4)]
    else:
        n=9; gg=nx.grid_2d_graph(3,3); edges=[(a[0]*3+a[1],b[0]*3+b[1]) for a,b in gg.edges()]
    groups=find_sub_group(edges)
    a,b=st.columns([1,1])
    with a:
        st.metric("Scheduled parallel steps",len(groups)); st.metric("Coupling interactions",len(edges))
        for i,group in enumerate(groups):
            st.markdown(f"**Step {i+1}:** `"+", ".join(f"{u}–{v}" for u,v in group)+"`")
    with b:
        graph_c=nx.Graph(); graph_c.add_nodes_from(range(n)); graph_c.add_edges_from(edges)
        if preset=="HamilToniQ 13-qubit example":
            coords=[[2,2],[1,1],[0,1],[1,0],[3,1],[3,0],[4,1],[1,3],[0,3],[1,4],[3,3],[3,4],[4,3]]
            pos={i:(coords[i][1],-coords[i][0]) for i in range(n)}
        elif preset.startswith("Small line"):
            pos={i:(i,0) for i in range(n)}
        else:
            pos={i:(i%3,-(i//3)) for i in range(n)}
        fig,ax=plt.subplots(figsize=(5,3.7)); cmap=plt.get_cmap("tab10")
        for step,group in enumerate(groups):
            nx.draw_networkx_edges(graph_c,pos,edgelist=group,edge_color=[cmap(step%10)],width=3,ax=ax)
        nx.draw_networkx_nodes(graph_c,pos,node_color="#72d6f5",node_size=450,ax=ax)
        nx.draw_networkx_labels(graph_c,pos,font_color="#0a1427",font_weight="bold",ax=ax)
        ax.set_axis_off(); fig.patch.set_alpha(0); st.pyplot(fig,use_container_width=True); plt.close(fig)
    st.caption("This is a greedy edge-coloring schedule, matching the notebook's find_sub_group strategy. It produces a valid parallel schedule; it is not guaranteed to be the globally minimum number of steps.")
    custom=st.text_area("Or paste your own coupling edges (one pair per line)",placeholder="0,1\n1,2\n2,3")
    if custom.strip():
        try:
            custom_edges=[]
            for line in custom.strip().splitlines():
                u,v=[int(x.strip()) for x in line.replace("(","").replace(")","").split(",")]
                if u==v: raise ValueError("Self-coupling is not valid")
                custom_edges.append((u,v))
            custom_groups=find_sub_group(custom_edges)
            st.success(f"{len(custom_edges)} interactions scheduled in {len(custom_groups)} parallel steps.")
            st.json({f"Step {i+1}":[list(e) for e in group] for i,group in enumerate(custom_groups)})
        except Exception as exc:
            st.error(f"Could not parse coupling map: {exc}")

with tab4:
    st.subheader("What this application demonstrates")
    st.markdown("""
**HamilToniQ** is a QAOA benchmarking project focused on mixer Hamiltonians and practical circuit implementation.

1. **Problem formulation:** Standard, Three-Regular, and Sherrington–Kirkpatrick-style graph instances.
2. **Mixer formulation:** X, XY Ring, XY Parity, and XY Full mixers.
3. **Hybrid optimization:** COBYLA tunes the β and γ parameters of the parameterized QAOA circuit.
4. **Statevector evaluation:** exact probabilities and expected Max-Cut values are computed for small instances.
5. **Hardware-aware scheduling:** coupling-map interactions are grouped into parallel steps to reduce XY-mixer depth.

**Important scope note:** this public demo runs exact statevector simulation. IBM Quantum hardware execution and IBM Runtime error mitigation are optional extensions and are not silently represented as having run on real hardware.
    """)
    st.markdown("**Original project:** [Louisanity/HamilToniQ on GitHub](https://github.com/Louisanity/HamilToniQ)")
    st.markdown("**Deployment:** Streamlit Community Cloud can host this app directly from a GitHub repository.")
