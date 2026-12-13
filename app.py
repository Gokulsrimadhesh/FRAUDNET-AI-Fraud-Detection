
import streamlit as st
import pandas as pd
import networkx as nx
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest

st.set_page_config(
    page_title="FRAUDNET",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 FRAUDNET")
st.subheader("AI-Powered Financial Fraud Network Detection")

uploaded_file = st.file_uploader(
    "Upload Transaction CSV",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    required = ["sender", "receiver", "amount"]

    if not all(col in df.columns for col in required):
        st.error("CSV must contain sender, receiver and amount columns.")
        st.stop()

    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df = df.dropna(subset=required).copy()

    if df.empty:
        st.error("No valid transaction data found.")
        st.stop()

    # Build transaction network
    G = nx.DiGraph()

    for _, row in df.iterrows():
        sender = str(row["sender"])
        receiver = str(row["receiver"])
        amount = float(row["amount"])

        if G.has_edge(sender, receiver):
            G[sender][receiver]["weight"] += amount
            G[sender][receiver]["count"] += 1
        else:
            G.add_edge(
                sender, receiver,
                weight=amount,
                count=1
            )

    # Rule-based risk detection
    risk = {node: 0 for node in G.nodes()}
    reasons = {node: [] for node in G.nodes()}

    for node in G.nodes():

        outgoing = sum(
            G[node][n]["weight"]
            for n in G.successors(node)
        )

        if outgoing > 5000:
            risk[node] += 0.4
            reasons[node].append("High outgoing amount")

        degree = G.degree(node)

        if degree > 3:
            risk[node] += 0.2
            reasons[node].append("High account connections")

    cycles = list(nx.simple_cycles(G))

    for cycle in cycles:
        for node in cycle:
            risk[node] += 0.4
            reasons[node].append("Circular transaction")

    for node in risk:
        risk[node] = min(risk[node], 1.0)

    # Time-based detection
    time_suspicious = set()

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(
            df["timestamp"], errors="coerce"
        )

        for account in df["sender"].unique():
            account_df = df[df["sender"] == account].sort_values("timestamp")
            times = account_df["timestamp"].dropna()

            if len(times) >= 2:
                differences = times.diff().dt.total_seconds() / 60

                if (differences <= 5).any():
                    time_suspicious.add(account)

    # Machine learning anomaly detection
    if len(df) >= 5:
        model = IsolationForest(
            contamination=0.2,
            random_state=42
        )
        df["ML_Result"] = model.fit_predict(df[["amount"]])
    else:
        df["ML_Result"] = 1

    df["ML_Status"] = df["ML_Result"].map({
        -1: "Suspicious",
        1: "Normal"
    })

    # Dashboard metrics
    high_risk = sum(score >= 0.6 for score in risk.values())
    suspicious = (df["ML_Result"] == -1).sum()

    st.divider()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Transactions", len(df))
    c2.metric("Total Accounts", len(G.nodes()))
    c3.metric("Suspicious Transactions", int(suspicious))
    c4.metric("High Risk Accounts", high_risk)

    st.divider()

    # Account risk report
    st.header("📊 Account Risk Report")

    report = []

    for node, score in risk.items():

        level = (
            "HIGH RISK" if score >= 0.6
            else "MEDIUM RISK" if score >= 0.3
            else "LOW RISK"
        )

        report.append({
            "Account": node,
            "Risk Score": round(score, 2),
            "Risk Level": level,
            "Connected Accounts": list(G.successors(node)),
            "Reasons": ", ".join(reasons[node])
        })

    risk_df = pd.DataFrame(report)
    st.dataframe(risk_df, use_container_width=True)

    # Risk chart
    st.header("📈 Account Risk Chart")

    fig = px.bar(
        risk_df,
        x="Account",
        y="Risk Score",
        color="Risk Level",
        title="Account-wise Risk Scores",
        range_y=[0, 1]
    )

    st.plotly_chart(fig, use_container_width=True)

    # ML results
    st.header("🤖 Machine Learning Results")
    st.dataframe(
        df[["sender", "receiver", "amount", "ML_Status"]],
        use_container_width=True
    )

    # Time-based results
    st.header("⏱️ Time-Based Detection")

    if time_suspicious:
        st.warning(
            "Suspicious accounts: " +
            ", ".join(sorted(time_suspicious))
        )
    else:
        st.success("No rapid transactions detected.")

    # Network groups
    st.header("🔗 Fraud Network Groups")

    if cycles:
        for i, cycle in enumerate(cycles, start=1):
            group_score = max(risk[n] for n in cycle)

            st.write(
                f"Group {i}: {cycle} | "
                f"Risk Score: {group_score:.2f}"
            )
    else:
        st.info("No circular transaction networks found.")

    # Network visualization
    st.header("🌐 Transaction Network Visualization")

    pos = nx.spring_layout(G, seed=42)

    edge_x = []
    edge_y = []

    for source, target in G.edges():
        x0, y0 = pos[source]
        x1, y1 = pos[target]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(width=1, color="#888"),
        hoverinfo="none"
    )

    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]

    node_colors = [
        "red" if risk[n] >= 0.6
        else "orange" if risk[n] >= 0.3
        else "green"
        for n in G.nodes()
    ]

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=list(G.nodes()),
        textposition="top center",
        marker=dict(
            size=25,
            color=node_colors,
            line=dict(width=2, color="white")
        )
    )

    network_fig = go.Figure(
        data=[edge_trace, node_trace]
    )

    network_fig.update_layout(
        title="Financial Transaction Network",
        showlegend=False,
        height=550,
        plot_bgcolor="white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False)
    )

    st.plotly_chart(network_fig, use_container_width=True)

    # Download report
    st.header("📥 Download Report")

    csv_data = risk_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Account Risk Report",
        csv_data,
        "fraudnet_risk_report.csv",
        "text/csv"
    )

else:
    st.info("Upload your transactions.csv file to start fraud detection.")
