"""A stand-in completions server for tests of the plumbing only.

It reads the right answer out of the prompt, then gets some wrong on purpose.
"""

import argparse
import json
import random
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--error-rate", type=float, default=0.0)
parser.add_argument("--truncate", type=int)
parser.add_argument("--max-facts", type=int, default=10**9)
parser.add_argument("--max-tokens", type=int, default=10**9)
args = parser.parse_args()


class Handler(BaseHTTPRequestHandler):
    def reply(self, body):
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({"data": [{"id": "stub"}], "version": "0"})

    def do_POST(self):
        print("decode_backend=STUB, kv_cache_dtype=none", flush=True)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["prompt"]
        facts = dict(re.findall(r"number for (\S+) is (\d+)\.", prompt))
        asked = re.search(r"Question: What (?:is|are) the magic numbers? for (.*)\?", prompt)
        keys = asked.group(1).split(", ")
        rng = random.Random(prompt)
        # Like a small model: fine up to some difficulty or length, lost beyond it.
        lost = len(facts) > args.max_facts or len(prompt) // 4 > args.max_tokens
        rate = 0.9 if lost else args.error_rate
        answers = [facts[k] if rng.random() >= rate else "1" for k in keys]
        text = f" {answers[0]}." + "".join(
            f"\nThe magic number for {k} is {v}." for k, v in zip(keys[1:], answers[1:]))
        tokens = len(prompt) // 4
        self.reply({
            "choices": [{"text": text, "logprobs": {
                "tokens": [" ", answers[0][:3]],
                "top_logprobs": [{" ": 0.0}, {answers[0][:3]: -0.1}]}}],
            "usage": {"prompt_tokens": min(tokens, args.truncate or tokens)}})

    def log_message(self, *_):
        pass


print("attention backend: STUB", flush=True)
ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
