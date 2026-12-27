"""Generate a standalone version with the trained HGB decision trees."""

import json, joblib
from pathlib import Path

study = json.loads(Path("study.json").read_text())
pipe = joblib.load("models.joblib")["HGB"]
(_, scale, numeric), (_, encoder, categorical) = pipe[0].transformers_
model = pipe[-1]
trees = []
for (tree,) in model._predictors:
    trees.append(
        [
            (
                [float(n["value"])]
                if n["is_leaf"]
                else [
                    int(n["feature_idx"]),
                    float(n["num_threshold"]),
                    int(n["left"]),
                    int(n["right"]),
                ]
            )
            for n in tree.nodes
        ]
    )
config = dict(
    schema=study["schema"],
    samples=[study["rows"][i] for i in (436, 1858, 74)],
    numeric=list(numeric),
    means=scale.mean_.tolist(),
    scales=scale.scale_.tolist(),
    categories={k: v.tolist() for k, v in zip(categorical, encoder.categories_)},
    base=model._baseline_prediction.item(),
    trees=trees,
)
Path("Retain.html").write_text(
    Path("index.html")
    .read_text(encoding="utf8")
    .replace(
        "const bundle=null", "const bundle=" + json.dumps(config, separators=(",", ":"))
    ),
    encoding="utf8",
)
