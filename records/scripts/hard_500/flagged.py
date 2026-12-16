"""Were Claude's drafts right in the frames it had not flagged as unsure?

The flagged numbers are those named to the person when each batch was handed over.
"""

import pandas as pd

FLAGGED = {
    "rear-01": {1, 2, 6, 7, 9, 11, 18},
    "rear-02": {3, 6, 7, 12, 21, 29, 32, 35, 36, 38, 39, 43},
}
REAR = ["hindJointL", "hindJointR", "tailBase", "tailMid", "tailTip"]
parts = []
for name, flagged in FLAGGED.items():
    t = pd.read_csv(f"runs/checking/{name}-compared.csv")
    number = t.frame.str[:2].astype(int)
    parts.append(t.assign(batch=name, flagged=number.isin(flagged)))
t = pd.concat(parts)
group = t.point.where(~t.point.isin(REAR), "rear and tail")
group = group.where(~group.str.startswith("ear"), "ears").where(
    ~group.str.contains("LED"), "LEDs"
)
t["group"] = group.where(~group.str.startswith("spine"), "spine")
for column in ("from draft", "from model"):
    d = pd.to_numeric(t[column], errors="coerce")
    drafted = d.notna() | t[column].str.startswith("placed", na=False)
    out = t.assign(
        drafted=drafted,
        right=d <= 0.1,
        far=d > 0.25,
        deleted=t[column].eq("placed to hidden"),
        added=t[column].str.endswith("to placed", na=False),
    )
    columns = ["drafted", "right", "far", "deleted", "added"]
    print(column)
    print(out.groupby(["batch", "group", "flagged"])[columns].sum().to_string())
