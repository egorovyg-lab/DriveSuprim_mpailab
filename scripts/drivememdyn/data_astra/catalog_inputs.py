"""Host-side A7 input checks. Never pass historical manifests to the model."""
import json
import re
from pathlib import Path

from audit_groups import NAVTEST, ROOT, check, prefix, read
from freeze_groups import AUDIT_SHA, STRIDE_SHA, verify


ROLE_SHA = "48effb5d5c702f6de2a266d8490a5a2b72611540ec9c420923e0c886c63516cb"
A3_SHA = "71a49a8883ad0d8088e9eaf73e63b86f1d64ecca85f57a982107628064d6603d"
INVENTORY_SHA = "fbd8d3d64c707b01beb02346da8e1dd25ccabc2a04d99adb7d4401564cb61827"


def unique(pairs):
    row = dict(pairs)
    check(len(row) == len(pairs), "Duplicate JSON key")
    return row


def authorized_points(roles, audit, stride):
    check(roles["schema"] == "dataastra-group-roles-v1" and roles["scope"] == "A7_inventory_only"
          and roles["query_authorized"] is False and roles["active_rule"] == "bank AND keep"
          and roles["warnings"] == [], "Unexpected A6 permissions or warnings")
    check(stride["source_sha256"] == A3_SHA and stride["history_s"] == 5
          and stride["step_us"] == 2_500_000, "Changed A4 selection protocol")
    rows = stride["inventory_only"]
    points = {p["token"]: p for p in rows}
    check(len(points) == len(rows) == 8511, "Duplicate or missing A4 token")
    for p in rows:
        check(prefix(p["log"]) == p["prefix"] and type(p["keep"]) is bool, "Invalid A4 point")
    groups = roles["groups"]
    check(verify(groups, audit, points) == roles["summary"], "A6 totals changed")
    donors = frozenset(t for t, p in points.items()
                       if p["keep"] and groups[p["prefix"]]["role"] == "bank")
    check(len(donors) == 1182, "Unexpected donor count")
    return points, donors


def load_inputs():
    """Verify pinned reports and all transitive A6 paths before starting Docker."""
    home, hashes = Path.home(), {}
    historical_hashes = {}

    def historical_pins(obj):
        pins = obj.get("log_sha256", {})
        check(isinstance(pins, dict), "Unexpected historical log hash format")
        for log, digest in pins.items():
            check(isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest),
                  "Invalid historical log hash")
            historical_hashes.setdefault(log, set()).add(digest)

    def report(name, digest):
        return json.loads(read(home / name, hashes, digest), object_pairs_hook=unique)

    roles = report("dataastra-a6-final.8wekjcv3/roles.json", ROLE_SHA)
    audit = report("dataastra-a6.Mp0vtHU6/groups.json", AUDIT_SHA)
    stride = report("dataastra-a4.VOzKJbp7/stride.json", STRIDE_SHA)
    archives = report("dataastra-a3.IbqeN1J2/archives.json", A3_SHA)
    metadata = report("dataastra-a2.uEC036gv/metadata.json",
                      "949340f98bccccd59f78b8ab6469e557ead9dbfbbc38cb893dafd0fc462e4567")
    decode = report("dataastra-a54.MQvHhm4l/decode.json",
                    "a018818824bb924acb680383495b8593a9c22c100b4ccacadd6678f5175180ac")["summary"]
    check(decode["passed"] is True and decode["A3_sha256"] == A3_SHA
          and decode["inventory_sha256"] == INVENTORY_SHA, "A5.4 archive identity mismatch")
    check(audit["inputs"].items() <= roles["inputs"].items(), "Broken A6 source bindings")
    for name, digest in roles["inputs"].items():
        if name in hashes:
            check(hashes[name] == digest, f"Conflicting source digest: {name}")
        else:
            path = Path(name)
            check(path == NAVTEST or ROOT.resolve() in path.resolve(strict=True).parents,
                  f"Unexpected A6 path: {name}")
            raw = read(path, hashes, digest)
            if path.suffix == ".json":
                historical_pins(json.loads(raw, object_pairs_hook=unique))
    config = read(NAVTEST.with_name("navtrain.yaml"), hashes, archives["navtrain_sha256"])
    nav_raw = read(NAVTEST, hashes).decode("utf-8")
    names, tokens = nav_raw.split("\nlog_names:\n")[1].split("\ntokens:\n")

    def literals(text):
        lines = [line for line in text.splitlines() if line.strip()]
        check(all(re.fullmatch("  - '[^']+'", line) for line in lines), "Unexpected NAVTEST syntax")
        return {line[5:-1] for line in lines}

    nav_prefixes, nav_tokens = {prefix(n) for n in literals(names)}, literals(tokens)
    check(len(nav_prefixes) == 44 and len(nav_tokens) == 12146, "Changed NAVTEST coverage")
    points, donors = authorized_points(roles, audit, stride)
    return dict(hashes=hashes, metadata=metadata, archives=archives, navtrain=config.decode("utf-8"),
                groups=roles["groups"], points=points, donors=sorted(donors),
                inventory_sha256=INVENTORY_SHA,
                historical_log_hashes={k: sorted(v) for k, v in sorted(historical_hashes.items())},
                navtest=dict(prefixes=sorted(nav_prefixes), tokens=sorted(nav_tokens)))
