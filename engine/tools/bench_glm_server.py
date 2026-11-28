"""通过隔离引擎的 Unix socket 测量同一批输入的冷请求、续聊和混跑。"""
import argparse
from bisect import bisect_right
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import time

from tokenizers import Tokenizer


def requests_for(tokenizer, lanes, length, output):
    requests = []
    for lane in range(lanes):
        source = "\n".join(
            f"def check_{lane}_{index}(payload: dict) -> bool:\n"
            f"    sequence = payload.get('sequence', {index})\n"
            "    return isinstance(sequence, int) and sequence >= 0\n"
            for index in range(length // 24 + 10)
        )
        prompt = tokenizer.encode(source, add_special_tokens=False).ids[:length]
        if len(prompt) != length:
            raise ValueError(f"只生成了 {len(prompt)} 个输入 token，要求 {length}")
        requests.append(dict(id=lane + 1, tokens=prompt, max_tokens=output, temperature=0))
    return requests


def run_batch(path, requests, timeout, late_request=None):
    pending, stats = {}, []
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(timeout)
        client.connect(str(path))
        batch_start = time.perf_counter()

        def send(batch):
            sent = time.perf_counter()
            for request in batch:
                pending[request["id"]] = dict(sent=sent, times=[], input=len(request.get("tokens", [])))
            client.sendall(b"".join((json.dumps(request) + "\n").encode() for request in batch))

        send(requests)
        with client.makefile("rb") as events:
            while pending:
                line = events.readline()
                now = time.perf_counter()
                if not line:
                    raise RuntimeError("引擎提前结束了流")
                event = json.loads(line)
                entry = pending[event["id"]]
                if "done" in event:
                    if event["done"].startswith("error"):
                        raise RuntimeError(event["done"])
                    del pending[event["id"]]
                    entry.update(id=event["id"], finished=now, reason=event["done"], cached=event["cached"],
                                 speculation=bool(event.get("spec", 0)))
                    stats.append(entry)
                else:
                    entry["times"].extend([now] * len(event["t"]))
                    if late_request and entry["times"]:
                        send([late_request])
                        late_request = None
    return stats, max(row["finished"] for row in stats) - batch_start


def summarize(rows, elapsed):
    first_decode = min(row["times"][0] for row in rows)
    last_decode = max(row["times"][-1] for row in rows)
    overlap_start = max(row["times"][0] for row in rows)
    overlap_end = min(row["times"][-1] for row in rows)
    overlap = max(0.0, overlap_end - overlap_start)
    output = sum(len(row["times"]) for row in rows)
    fresh_input = sum(row["input"] - row["cached"] for row in rows)
    prefill_wall = max(row["times"][0] for row in rows) - min(row["sent"] for row in rows)
    series = []
    for row in sorted(rows, key=lambda item: item["id"]):
        times = row["times"]
        decode = times[-1] - times[0]
        ttft = times[0] - row["sent"]
        series.append(dict(id=row["id"], input=row["input"], cached=row["cached"], output=len(times),
                           reason=row["reason"], speculation=row["speculation"], ttft_s=ttft,
                           total_s=row["finished"] - row["sent"],
                           effective_prefill_tps=(row["input"] - row["cached"]) / ttft,
                           decode_s=decode, decode_tps=(len(times) - 1) / decode if decode else None,
                           max_output_gap_s=max((b - a for a, b in zip(times, times[1:])), default=0),
                           overlap_decode_tokens=(bisect_right(times, overlap_end) - bisect_right(times, overlap_start))
                           if overlap else 0))
    return dict(elapsed_s=elapsed, effective_prefill_total_tps=fresh_input / prefill_wall,
                decode_total_tps=(output - len(rows)) / (last_decode - first_decode)
                if last_decode > first_decode else None, simultaneous_decode_s=overlap,
                simultaneous_decode_tps=sum(row["overlap_decode_tokens"] for row in series) / overlap
                if overlap else None, lanes=series)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    prompt_source = parser.add_mutually_exclusive_group(required=True)
    prompt_source.add_argument("--tokenizer", type=Path)
    prompt_source.add_argument("--prompt-ids", type=Path, help="JSON 数组，每一项是一条定长 token ID 数组")
    parser.add_argument("--lanes", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--input", type=int, default=32768)
    parser.add_argument("--output", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--modes", nargs="+", choices=["cold", "warm", "mixed"], default=["cold", "warm"])
    args = parser.parse_args()
    if min(args.lanes) < 1 or args.input < 33 or args.output < 2:
        parser.error("至少需要 1 路、33 个输入 token 和 2 个输出 token")
    if args.prompt_ids:
        prompts = json.loads(args.prompt_ids.read_text())
        if (not isinstance(prompts, list) or len(prompts) < max(args.lanes) or
                any(not isinstance(row, list) or len(row) != args.input or
                    any(type(token) is not int or token < 0 for token in row)
                    for row in prompts)):
            parser.error("--prompt-ids 必须提供至少 max(--lanes) 条、每路恰好 --input 个 token ID")
    else:
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    for lanes in args.lanes:
        if args.prompt_ids:
            batch = [dict(id=i + 1, tokens=row, max_tokens=args.output, temperature=0)
                     for i, row in enumerate(prompts[:lanes])]
        else:
            batch = requests_for(tokenizer, lanes, args.input, args.output)
        signature = hashlib.sha256(json.dumps([req["tokens"] for req in batch]).encode()).hexdigest()
        for mode in args.modes:
            if mode == "mixed" and lanes < 2:
                continue
            late_request = None
            workload = [dict(req, no_cache=1) for req in batch]
            warm_count = lanes if mode == "warm" else lanes - 1 if mode == "mixed" else 0
            prefix_length = (args.input - 1) // 32 * 32
            primed = []
            try:
                for request in workload[:warm_count]:
                    name = f"bench-glm-{signature[:12]}-{request['id']}"
                    prime = dict(id=request["id"], tokens=request["tokens"][:prefix_length], ctx=name)
                    run_batch(args.socket, [prime], args.timeout)
                    primed.append(name)
                if mode == "mixed":
                    late_request = workload.pop()
                stats, elapsed = run_batch(args.socket, workload, args.timeout, late_request)
                if any(len(row["times"]) != args.output for row in stats):
                    raise RuntimeError("至少一条请求未生成指定数量的 token")
                for row in stats:
                    expected = prefix_length if row["id"] <= warm_count else 0
                    if row["cached"] != expected:
                        raise RuntimeError(f"{mode} 请求 {row['id']} 缓存 {row['cached']}，预期 {expected}")
                result = summarize(stats, elapsed)
            finally:
                for name in primed:
                    run_batch(args.socket, [{"id": 1, "op": "ctx_drop", "ctx": name}], args.timeout)
            result.update(mode=mode, prompt_sha256=signature, measured_at=datetime.now(timezone.utc).isoformat())
            print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
