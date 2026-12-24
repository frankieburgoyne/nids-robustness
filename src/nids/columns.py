LABEL_COL = "Label"
ATTEMPTED_COL = "Attempted Category"
IDENTIFIER_COLS = ["id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Timestamp"]
DST_PORT_COL = "Dst Port"
FLOW_DURATION_COL = "Flow Duration"          # microseconds
FWD_PKTS_COL = "Total Fwd Packet"
BWD_PKTS_COL = "Total Bwd packets"
FWD_BYTES_COL = "Total Length of Fwd Packet"
BWD_BYTES_COL = "Total Length of Bwd Packet"
FLOW_BYTES_S_COL = "Flow Bytes/s"
FLOW_PKTS_S_COL = "Flow Packets/s"
FWD_PKTS_S_COL = "Fwd Packets/s"
FWD_PKT_LEN_MEAN_COL = "Fwd Packet Length Mean"
BWD_PKT_LEN_MEAN_COL = "Bwd Packet Length Mean"
DERIVED_COLS = [FLOW_BYTES_S_COL, FLOW_PKTS_S_COL, FWD_PKTS_S_COL, FWD_PKT_LEN_MEAN_COL]
# What the attacker can change: only what they send (forward) and when they send it. They can't change
# the victim's replies (backward), and flags are left out because changing them could break the connection.
# DERIVED_COLS are left out too, because they are recalculated from these.
CONTROLLABLE_COLS = [
    FLOW_DURATION_COL,
    FWD_PKTS_COL,
    FWD_BYTES_COL,
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Std",
    "Fwd IAT Total",             # IAT = inter-arrival time, the gap between packets
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
]