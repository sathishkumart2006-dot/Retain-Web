"""Private single-workspace customer risk dashboard."""

import os, secrets, sqlite3, json, re

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, request, jsonify, session, redirect, send_from_directory, abort
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

root = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=None)
password = os.getenv("RETAIN_PASSWORD")
local = __name__ == "__main__" and not password
if not local and (
    not password or len(password) < 14 or len(os.getenv("SECRET_KEY", "")) < 32
):
    raise RuntimeError(
        "Set RETAIN_PASSWORD (14+ characters) and SECRET_KEY (32+ random characters)."
    )
app.config.update(
    SECRET_KEY=os.getenv("SECRET_KEY") or secrets.token_hex(32),
    SESSION_COOKIE_SECURE=not local,
    SESSION_COOKIE_SAMESITE="Strict",
    MAX_CONTENT_LENGTH=16384,
)
limiter = Limiter(get_remote_address, app=app, storage_uri="memory://")
db = Path(os.getenv("DATABASE_PATH", root / "customers.sqlite3"))
db.parent.mkdir(parents=True, exist_ok=True)
with sqlite3.connect(db) as conn:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS profiles (id TEXT PRIMARY KEY, data TEXT NOT NULL)"
    )
study = json.loads((root / "study.json").read_text())
schema = study["schema"]
model = joblib.load(root / "models.joblib")["HGB"]


@app.before_request
def guard():
    if local and request.host.split(":")[0] not in ("localhost", "127.0.0.1"):
        abort(403)
    if request.method != "GET" and request.headers.get("Sec-Fetch-Site") not in (
        None,
        "same-origin",
    ):
        abort(403)
    if not local and request.path != "/login" and not session.get("ok"):
        return redirect("/login") if request.path == "/" else ("Unauthorized", 401)
    if (
        request.path.startswith("/api/")
        and request.method != "GET"
        and not request.is_json
    ):
        abort(415)


@app.after_request
def protect(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.route("/login", methods=["GET", "POST"])
@limiter.limit("10 per minute", methods=["POST"])
def login():
    if local:
        return redirect("/")
    if request.method == "POST" and secrets.compare_digest(
        request.form.get("password", "").encode(), password.encode()
    ):
        session.clear()
        session["ok"] = True
        return redirect("/")
    if request.method == "POST":
        return redirect("/login?retry")
    return send_from_directory(root, "login.html")


@app.post("/logout")
def logout():
    session.clear()
    return redirect("/login")


@app.get("/")
def home():
    return send_from_directory(root, "index.html")


@app.get("/api/data")
def data():
    with sqlite3.connect(db) as conn:
        rows = [
            json.loads(r[0])
            for r in conn.execute("SELECT data FROM profiles ORDER BY rowid DESC")
        ]
    return jsonify(
        rows=rows,
        schema=schema,
        samples=[study["rows"][i] for i in (436, 1858, 74)],
        local=local,
    )


@app.post("/api/<action>")
def submit(action):
    body = request.get_json()
    if not isinstance(body, dict):
        abort(400)
    key = body.get("id", "")
    if not isinstance(key, str) or not re.fullmatch("[A-Z0-9_-]{1,30}", key):
        abort(400)
    if action == "delete":
        with sqlite3.connect(db) as conn:
            conn.execute("DELETE FROM profiles WHERE id=?", (key,))
        return jsonify(ok=True)
    if action not in ("save", "score"):
        abort(404)
    values = body.get("values")
    status = body.get("status")
    if (
        status not in ("Pending", "Retained", "Churned")
        or not isinstance(values, dict)
        or set(values) != set(schema)
    ):
        abort(400)
    for k, a in schema.items():
        v = values[k]
        valid = (
            v in a
            if isinstance(a[0], str)
            else type(v) in (int, float)
            and a[0] <= v <= a[1]
            and (a[2] != "int64" or int(v) == v)
        )
        if not valid:
            return jsonify(error="Invalid value for " + k), 400
    if values["Total_Revolving_Bal"] > values["Credit_Limit"]:
        return jsonify(error="Balance exceeds the credit limit."), 400
    risk = float(
        model.predict_proba(pd.DataFrame([values], columns=list(schema)))[0, 1]
    )
    row = dict(id=key, values=values, status=status, risk=risk)
    if action == "save":
        with sqlite3.connect(db) as conn:
            if body.get("edit") is True:
                if not conn.execute(
                    "UPDATE profiles SET data=? WHERE id=?", (json.dumps(row), key)
                ).rowcount:
                    abort(404)
            else:
                try:
                    conn.execute(
                        "INSERT INTO profiles VALUES (?,?)", (key, json.dumps(row))
                    )
                except sqlite3.IntegrityError:
                    return jsonify(error="This customer ID already exists."), 409
    return jsonify(row)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
