import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from ml_detection import detect_anomalies
import sklearn
print(sklearn.__version__)

def load_data(file_path):
    df = pd.read_csv(file_path)

    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df
def build_graph(df):
    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(row["sender"], row["receiver"], weight=row["amount"])
    return G


def detect_fraud(G, amount_threshold=5000):
    risk_score = {node: 0 for node in G.nodes()}
    reasons = {node: [] for node in G.nodes()}

    # Rule 1: High transaction amount
    for node in G.nodes():
        outgoing_amount = sum(
            G[node][nbr]["weight"]
            for nbr in G.successors(node)
        )

        if outgoing_amount > amount_threshold:
            risk_score[node] += 0.4
            reasons[node].append(
                f"High outgoing transaction: {outgoing_amount}"
            )

    # Rule 2: Circular transaction
    cycles = list(nx.simple_cycles(G))

    for cycle in cycles:
        for node in cycle:
            risk_score[node] += 0.4
            reasons[node].append(
                "Circular transaction detected"
            )

    # Rule 3: High network connections
    for node, degree in G.degree():
        if degree > 3:
            risk_score[node] += 0.2
            reasons[node].append(
                f"High account connections: {degree}"
            )

    return risk_score, cycles, reasons
def detect_fraud_networks(G, risk_score):

    cycles = list(nx.simple_cycles(G))

    print("\nFRAUDNET - NETWORK RISK ANALYSIS")

    for i, cycle in enumerate(cycles, start=1):

        group_score = max(risk_score[node] for node in cycle)

        if group_score >= 0.6:
            level = "HIGH RISK"
        else:
            level = "MEDIUM RISK"

        print("\nNetwork Group:", i)
        print("Accounts:", cycle)
        print("Network Risk Score:", round(group_score, 2))
        print("Network Risk Level:", level)
def detect_time_based_fraud(df):

    print("\nFRAUDNET - TIME BASED DETECTION")

    for account in df["sender"].unique():

        account_data = df[df["sender"] == account]

        account_data = account_data.sort_values("timestamp")

        for i in range(len(account_data) - 1):

            time_difference = (
                account_data.iloc[i + 1]["timestamp"]
                - account_data.iloc[i]["timestamp"]
            ).total_seconds() / 60

            if time_difference <= 5:

                print("\nSuspicious Account:", account)
                print("Reason: Multiple transactions within 5 minutes")
                print("Time Difference:", time_difference, "minutes")

def visualize_graph(G, risk_score):
    pos = nx.spring_layout(G, seed=42)
    node_colors = [
        "red" if risk_score[n] >= 0.6 else
        "orange" if risk_score[n] >= 0.3 else
        "green"
        for n in G.nodes()
    ]
    edge_widths = [G[u][v]["weight"] / 2000 for u, v in G.edges()]

    plt.figure(figsize=(10, 7))
    nx.draw(
        G,
        pos,
        with_labels=True,
        node_color=node_colors,
        node_size=1200,
        edge_color="gray",
        width=edge_widths,
        font_size=10
    )
    plt.title("Fraud Detection using Transaction Network")
    plt.show()

def main():
    df = load_data("data/transactions.csv")
    df = detect_anomalies(df)
    detect_time_based_fraud(df)
    G = build_graph(df)
    risk_score, cycles, reasons = detect_fraud(G)
    detect_fraud_networks(G, risk_score)

    print("\nFRAUDNET - ACCOUNT RISK REPORT")

    for node, score in risk_score.items():

        if score >= 0.3:

            if score >= 0.6:
                level = "HIGH RISK"
            else:
                level = "MEDIUM RISK"

            print("\n-------------------------")
            print("Account ID:", node)
            print("Risk Score:", round(score, 2))
            print("Risk Level:", level)

            print("Connected Accounts:", list(G.successors(node)))

            print("Detection Reasons:")
            for reason in reasons[node]:
                print("-", reason)
if __name__ == "__main__":
    main()
