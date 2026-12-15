"""Find the fastest PolyStrata settings for this PC.

Each setting is tried on a fresh server with a copy of your run config, measured on the same prompts, and kept only
if it beats your current settings by MIN_GAIN. Only settings that keep the model's precision are tried.
Your own config file is never changed; the winner is written beside it as tuned-<name>.json.

    python tuner.py                 tune, then write the winner and start-tuned.bat
    python tuner.py --only baseline,threads-6
    python tuner.py --list

Stop any running PolyStrata server first: two cannot share the graphics card.
"""
import argparse
import csv
import json
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = 8095
MIN_GAIN = 0.03          # smaller differences are run-to-run noise
TYPICAL_PROMPT = 8000    # score = seconds to read this many tokens ...
TYPICAL_ANSWER = 1000    # ... and write this many

# name -> (engine flags to set, environment variables to set)
CANDIDATES = {
    "baseline": ({}, {}),
    "threads-6": ({"--threads": "6"}, {}),
    "threads-10": ({"--threads": "10"}, {}),
    "threads-12": ({"--threads": "12"}, {}),
    "vram-reserve-768": ({"--vram-reserve-mib": "768"}, {}),
    "vram-pool": ({"--vram-pool": True}, {}),
    "window-6": ({"--window": "6"}, {}),
    "window-12": ({"--window": "12"}, {}),
    "lookup-2": ({"--lookup": "2"}, {}),
    "draft-head-q4": ({"--draft-head-q4": True}, {}),
    "draft-screen": ({"--draft-screen": True}, {}),
    "draft-vocab-131k": ({"--draft-vocab": "131072"}, {}),
}


def find_config(polystrata: Path, name: str) -> Path:
    found = sorted((polystrata / "terminal").glob(f"strata-*{name}*.json"))
    if len(found) != 1:
        sys.exit(f"expected one config matching '{name}', found: {[p.name for p in found]}")
    return found[0]


def with_flags(args: list, flags: dict) -> list:
    args = list(args)
    for flag, value in flags.items():
        if flag in args:
            i = args.index(flag)
            del args[i:i + (1 if value is True else 2)]
        args += [flag] if value is True else [flag, value]
    return args


def build_config(base: dict, flags: dict, env: dict, work: Path) -> dict:
    cfg = json.loads(json.dumps(base))
    args = with_flags(cfg["args"], flags)
    # every trial starts from the same expert statistics, so earlier trials do not help later ones
    if "--expert-profile" in args:
        i = args.index("--expert-profile") + 1
        source, copy = Path(args[i]), work / "expert-profile.txt"
        copy.unlink(missing_ok=True)
        if source.exists():
            shutil.copy2(source, copy)
        args[i] = str(copy)
    cfg["args"] = args
    cfg.pop("args_written", None)
    cfg["log"] = str(work / "engine.log")
    cfg["port"] = PORT
    if env:
        cfg["env"] = {**cfg.get("env", {}), **env}
    return cfg


def request(body: dict, timeout: int = 600) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def ask(text: str, max_tokens: int) -> dict:
    return request({"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": 0})


def port_busy(port: int) -> bool:
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3)
        return True
    except OSError:
        return False


class Server:
    def __init__(self, polystrata: Path, config: Path, work: Path):
        python = polystrata / "terminal" / ".venv" / "Scripts" / "python.exe"
        self.out = open(work / "server.out", "w", encoding="utf-8", errors="replace")
        self.proc = subprocess.Popen(
            [str(python), str(polystrata / "terminal" / "serve" / "server.py"), "--engine", "strata",
             "--config", str(config), "--port", str(PORT)],
            cwd=polystrata / "terminal", stdout=self.out, stderr=subprocess.STDOUT)

    def wait_ready(self, seconds: int = 420):
        end = time.time() + seconds
        while time.time() < end:
            if self.proc.poll() is not None:
                raise RuntimeError("the server exited while loading")
            if port_busy(PORT):
                try:
                    ask("Say OK.", 8)
                    return
                except OSError:
                    pass
            time.sleep(3)
        raise RuntimeError("the server did not become ready in time")

    def stop(self):
        # the tree of the process this tuner started, and nothing else
        subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"], capture_output=True)
        self.proc.wait(timeout=60)
        self.out.close()
        time.sleep(5)    # let the driver release the card's memory


def measure(document: str, repeats: int) -> dict:
    reads, writes, answers = [], [], []
    for n in range(repeats):
        # a different first line each time, so the conversation cache cannot skip the reading
        long = ask(f"Run {n}. Summarize this document in three sentences.\n\n{document}", 300)["timings"]
        code = ask(f"Run {n}. Write a Python class for an LRU cache with get and put, with comments.", 600)["timings"]
        prose = ask(f"Run {n}. Explain how a hash table handles collisions, with a worked example.", 600)["timings"]
        reads.append(long["prompt_per_second"])
        tokens = sum(t["predicted_n"] for t in (long, code, prose))
        millis = sum(t["predicted_ms"] for t in (long, code, prose))
        writes.append(tokens / millis * 1000)
    answers.append(ask("What is 17 * 23? Reply with the number.", 1500)["choices"][0]["message"]["content"])
    if "391" not in answers[0]:
        raise RuntimeError(f"wrong answer to the sanity question: {answers[0][:100]!r}")
    read, write = statistics.median(reads), statistics.median(writes)
    return {"read_tok_s": round(read, 1), "write_tok_s": round(write, 1),
            "typical_s": round(TYPICAL_PROMPT / read + TYPICAL_ANSWER / write, 2)}


def trial(name: str, polystrata: Path, base: dict, flags: dict, env: dict, document: str, repeats: int) -> dict:
    work = HERE / "runs" / name
    work.mkdir(parents=True, exist_ok=True)
    config = work / "config.json"
    config.write_text(json.dumps(build_config(base, flags, env, work), indent=1), encoding="utf-8")
    server = Server(polystrata, config, work)
    try:
        server.wait_ready()
        result = measure(document, repeats)
    except Exception as e:                      # one bad setting must not end the run
        result = {"error": str(e)[:200]}
    finally:
        server.stop()
    row = {"name": name, **result}
    print(json.dumps(row), flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--polystrata", type=Path, default=Path(r"E:\AI\PolyStrata"))
    p.add_argument("--model", default="swift", help="part of the installed model's config name")
    p.add_argument("--only", help="comma-separated candidate names")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--context", type=int, default=65536, help="context to tune for; Hermes Agent needs 64000 or more")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    if a.list:
        for name, (flags, env) in CANDIDATES.items():
            print(name, flags, env or "")
        return
    for port in (8080, PORT):
        if port_busy(port):
            sys.exit(f"a server is already answering on port {port}; stop it first")

    source = find_config(a.polystrata, a.model)
    base = json.loads(source.read_text(encoding="utf-8"))
    base["args"] = with_flags(base["args"], {"--max-context": str(a.context)})
    readme = (a.polystrata / "README.md").read_text(encoding="utf-8")[:24000]
    names = a.only.split(",") if a.only else list(CANDIDATES)
    if "baseline" not in names:
        names.insert(0, "baseline")

    rows = [trial(n, a.polystrata, base, *CANDIDATES[n], readme, a.repeats) for n in names]
    baseline = rows[0]
    if "error" in baseline:
        sys.exit("the current settings failed to run, so there is nothing to compare with")
    limit = baseline["typical_s"] * (1 - MIN_GAIN)
    winners = sorted((r for r in rows[1:] if "error" not in r and r["typical_s"] <= limit), key=lambda r: r["typical_s"])

    best_name, best_flags, best_env, best = "baseline", {}, {}, baseline
    # add the winners one at a time, keeping each only if it still helps on top of the others
    for row in winners:
        flags, env = CANDIDATES[row["name"]]
        if set(flags) & set(best_flags):
            continue
        if not best_flags and not best_env:
            best_name, best_flags, best_env, best = row["name"], flags, env, row
            continue
        combined = trial(f"{best_name}+{row['name']}", a.polystrata, base, {**best_flags, **flags},
                         {**best_env, **env}, readme, a.repeats)
        rows.append(combined)
        if "error" not in combined and combined["typical_s"] <= best["typical_s"] * (1 - MIN_GAIN):
            best_name, best = combined["name"], combined
            best_flags, best_env = {**best_flags, **flags}, {**best_env, **env}

    # measure the current settings once more: if they moved, the PC was busy and the ranking is less sure
    again = trial("baseline-again", a.polystrata, base, {}, {}, readme, a.repeats)
    rows.append(again)

    with open(HERE / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", "read_tok_s", "write_tok_s", "typical_s", "error"])
        w.writeheader()
        w.writerows(rows)

    tuned = json.loads(json.dumps(base))
    tuned["args"] = with_flags(tuned["args"], best_flags)
    tuned.pop("args_written", None)
    if best_env:
        tuned["env"] = {**tuned.get("env", {}), **best_env}
    out = source.with_name("tuned-" + source.name.removeprefix("strata-"))
    out.write_text(json.dumps(tuned, indent=1), encoding="utf-8")
    python = a.polystrata / "terminal" / ".venv" / "Scripts" / "python.exe"
    server = a.polystrata / "terminal" / "serve" / "server.py"
    (HERE / "start-tuned.bat").write_text(
        "@echo off\r\ntitle PolyStrata (tuned)\r\n"
        f'cd /d "{a.polystrata / "terminal"}"\r\n'
        f'"{python}" "{server}" --engine strata --config "{out}" --port 8080\r\n'
        "if errorlevel 1 pause\r\n", encoding="utf-8", newline="")

    print(f"\nbest: {best_name}  {best_flags or '(your current settings)'} {best_env or ''}")
    print(f"typical task {baseline['typical_s']} s -> {best['typical_s']} s")
    if "error" not in again:
        drift = again["typical_s"] / baseline["typical_s"] - 1
        print(f"current settings measured again: {again['typical_s']} s ({drift:+.1%})")


if __name__ == "__main__":
    main()
