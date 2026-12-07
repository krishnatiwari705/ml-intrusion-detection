"""Indicative mapping from CICIDS2017 labels to MITRE ATT&CK techniques.

'Indicative' because flow features show network *behaviour*, not the exact technique.
Verify against https://attack.mitre.org before publishing.
"""

MAPPING = {
    "DoS Hulk": ("T1499", "Endpoint Denial of Service"),
    "DoS GoldenEye": ("T1499", "Endpoint Denial of Service"),
    "DoS slowloris": ("T1499", "Endpoint Denial of Service"),
    "DoS Slowhttptest": ("T1499", "Endpoint Denial of Service"),
    "DDoS": ("T1498", "Network Denial of Service"),
    "PortScan": ("T1046", "Network Service Discovery"),
    "FTP-Patator": ("T1110", "Brute Force"),
    "SSH-Patator": ("T1110", "Brute Force"),
    "Web Attack - Brute Force": ("T1110", "Brute Force"),
    "Web Attack - XSS": ("T1190", "Exploit Public-Facing Application"),
    "Web Attack - Sql Injection": ("T1190", "Exploit Public-Facing Application"),
    "Heartbleed": ("T1190", "Exploit Public-Facing Application"),
    "Bot": ("T1071", "Application Layer Protocol (C2)"),
    "Infiltration": ("TA0001", "Initial Access (tactic, technique not determinable from flows)"),
}


def technique_for(label: str) -> tuple[str, str]:
    return MAPPING.get(label, ("-", "Benign / unmapped"))


def markdown_table(labels: list[str]) -> str:
    rows = ["| Label | ATT&CK ID | Technique / tactic |", "|---|---|---|"]
    for label in sorted(labels):
        tid, name = technique_for(label)
        rows.append(f"| {label} | {tid} | {name} |")
    return "\n".join(rows)
