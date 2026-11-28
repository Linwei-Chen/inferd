"""用真实 GLM 权重和隔离的 Metal 引擎验证分页、流式结果和 SSD 重启恢复。"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time


def checked(condition, detail):
    if not condition:
        raise RuntimeError(detail)


def exchange(path, requests):
    pending = {request["id"] for request in requests}
    tokens = {request_id: [] for request_id in pending}
    finished = {}
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(120)
        client.connect(str(path))
        client.sendall(b"".join((json.dumps(request) + "\n").encode() for request in requests))
        with client.makefile("rb") as reads:
            while pending:
                line = reads.readline()
                checked(line, "engine closed the connection before all requests completed")
                event = json.loads(line)
                request_id = event["id"]
                checked(request_id in pending, f"unexpected event {event}")
                if "done" in event:
                    pending.remove(request_id)
                    finished[request_id] = event
                else:
                    tokens[request_id].extend(event["t"])
    return finished, tokens


@contextmanager
def engine(args, directory, phase, prefill_step=0):
    home = args.engine.parent.parent
    path = directory / "eng.sock"
    path.unlink(missing_ok=True)
    log = directory / f"{phase}.log"
    env = dict(os.environ, INFERD_HOME=str(home), DRAFT=args.draft, MTP="0", WARMUP="0",
               PREFILL_STEP=str(prefill_step), SPILL_DIR=str(directory / "cache"), SPILL_PERSIST="1",
               KV8="1" if args.kv8 else "0", QA8="1" if args.qa8 else "0",
               SPILL_GIB="1", INFERD_NOCACHE="1", ADMIT_RESERVE="8")
    with log.open("wb") as out:
        proc = subprocess.Popen(
            [str(args.engine), str(args.model), str(path), "4", "32", "0.3", "8", "512"],
            env=env, stdout=out, stderr=out,
        )
    try:
        deadline = time.monotonic() + 180
        while not path.exists():
            checked(proc.poll() is None, f"engine exited during startup ({proc.returncode})")
            checked(time.monotonic() < deadline, "engine startup timed out")
            time.sleep(0.25)
        yield path
    except Exception:
        print(log.read_text(errors="replace")[-6000:], flush=True)
        raise
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


def gen(request_id, prompt, temperature):
    return dict(id=request_id, tokens=prompt, max_tokens=8, temperature=temperature, seed=4242)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", default="", help="mtp 或 DFlash2 草稿模型目录，留空关闭")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--kv8", action="store_true")
    parser.add_argument("--qa8", action="store_true")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--save-reference", type=Path)
    reference.add_argument("--reference", type=Path)
    args = parser.parse_args()
    args.engine = args.engine.resolve()
    args.model = args.model.resolve()
    prompt = [1600 + (i * 113) % 20000 for i in range(64)]
    # 第 95 个输入 token 后生成八个，跨过三个 32-token 页。
    prompts = [prompt + [22000 + i * 31 + j for j in range(31)] for i in range(4)]
    requests = [gen(i + 1, row, args.temperature) for i, row in enumerate(prompts)]
    with tempfile.TemporaryDirectory(prefix="inferd-glm-", dir="/tmp") as tmp:
        directory = Path(tmp)
        with engine(args, directory, "cold") as path:
            cold, cold_tokens = exchange(path, [dict(req, no_cache=1) for req in requests])
            checked(all(e["done"] == "length" and e["cached"] == 0 for e in cold.values()), cold)
            checked(all(len(t) == 8 for t in cold_tokens.values()), cold_tokens)
            result, _ = exchange(path, [{"id": 11, "tokens": prompt, "ctx": "glm-test-prefix", "pin": 1, "ssd": 1}])
            checked(result[11]["done"] == "stop", result)
            warm, warm_tokens = exchange(path, requests)
            checked(all(e["done"] == "length" and e["cached"] == 64 for e in warm.values()), warm)
            checked(cold_tokens == warm_tokens, (cold_tokens, warm_tokens))
            cancel, _ = exchange(path, [dict(requests[0], id=12), {"id": 12, "op": "cancel"}])
            checked(cancel[12]["done"] == "cancelled", cancel)
            rejected, _ = exchange(path, [dict(requests[0], id=13, embeds="AAA=")])
            checked(rejected[13]["done"].startswith("error: bad request: embeds hold"), rejected)
            print("cold and warm: four streams; 64 cached tokens each; identical output", flush=True)
            session_prompt = [3500 + (i * 97) % 15000 for i in range(95)]
            cold_seed, cold_seed_tokens = exchange(path, [dict(gen(23, session_prompt, args.temperature), no_cache=1)])
            checked(cold_seed[23]["done"] == "length" and cold_seed[23]["cached"] == 0, cold_seed)
            continuation = session_prompt + cold_seed_tokens[23] + [23972, 4052]
            cold_continued, expected = exchange(path, [dict(gen(18, continuation, args.temperature), no_cache=1)])
            checked(cold_continued[18]["cached"] == 0, cold_continued)
            seed, seed_tokens = exchange(path, [dict(gen(14, session_prompt, args.temperature),
                                                    session="glm-park-test", gen_snap=1)])
            checked(seed[14]["done"] == "length" and seed_tokens[14] == cold_seed_tokens[23], seed)
            warm_continued, ram = exchange(path, [dict(gen(24, continuation, args.temperature), no_cache=1)])
            checked(warm_continued[24]["cached"] > 64, warm_continued)
            before, _ = exchange(path, [{"id": 15, "op": "stats"}])
            parked, _ = exchange(path, [{"id": 16, "op": "session_offload", "session": "glm-park-test"}])
            checked(parked[16]["done"] == "ok", parked)
            continued, actual = exchange(path, [dict(gen(17, continuation, args.temperature), session="glm-park-test")])
            after, _ = exchange(path, [{"id": 19, "op": "stats"}])
            checked(continued[17]["cached"] > 64, continued)
            checked(after[19]["stats"]["ssd"]["restored"] > before[15]["stats"]["ssd"]["restored"], after)
            checked(actual[17] == ram[24], (actual, ram))
            checked(actual[17] == expected[18], (actual, expected))
            print(f"session offload: restored {continued[17]['cached']} tokens; output matches RAM; "
                  "cold token equality: True", flush=True)

        with engine(args, directory, "restored") as path:
            restored, restored_tokens = exchange(path, requests)
            checked(all(e["done"] == "length" and e["cached"] == 64 for e in restored.values()), restored)
            checked(restored_tokens == cold_tokens, (restored_tokens, cold_tokens))
            metrics, _ = exchange(path, [{"id": 20, "op": "stats"}])
            stats = metrics[20]["stats"]
            checked(stats["ssd"]["restored"] > 0, stats)
            checked(stats["glm"]["latent_bits"] == (8 if args.kv8 else 16), stats)
            spec = stats["speculation"]
            checked(bool(spec["cycles"]) == bool(args.draft), spec)
            print("restart: SSD restored 64 tokens per request; all outputs identical", flush=True)
            print("speculation:", json.dumps(spec), flush=True)

        if args.qa8:
            with engine(args, directory, "qa8", prefill_step=256) as path:
                long = [5500 + (i * 97) % 11000 for i in range(384)]
                done, output = exchange(path, [dict(gen(21, long, args.temperature), no_cache=1)])
                checked(done[21]["done"] == "length" and len(output[21]) == 8, done)
                qa8_stats, _ = exchange(path, [{"id": 22, "op": "stats"}])
                checked(qa8_stats[22]["stats"]["glm"]["qa8_calls"] > 0, qa8_stats)
                print("QA8 dispatches counted:", qa8_stats[22]["stats"]["glm"]["qa8_calls"], flush=True)

    results = [cold_tokens[row["id"]] for row in requests]
    if args.save_reference:
        args.save_reference.write_text(json.dumps(results) + "\n")
    if args.reference:
        expected = json.loads(args.reference.read_text())
        checked(results == expected, (results, expected))
        print("speculative output matches the plain target", flush=True)


if __name__ == "__main__":
    main()
