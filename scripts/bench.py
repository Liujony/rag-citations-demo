#!/usr/bin/env python3
"""End-to-end latency for the answer path.

Starts the app on a spare port, uploads the sample PDF, then times N questions
over real HTTP. Reports p50 / p95 and the answers' citation counts.

Run: python scripts/bench.py [--runs 40]
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_PDF = ROOT / "samples" / "citations-field-guide.pdf"
QUESTIONS = [
    "What BM25 parameters does the retriever use?",
    "How many sentences are in each chunk?",
    "What is the most common failure mode?",
    "Why do citations matter?",
    "What is the default top-k?",
]


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def post_json(url: str, payload: dict) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def wait_ready(base: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("server did not become ready")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()

    port = args.port or free_port()
    base = f"http://127.0.0.1:{port}"
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port)],
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_ready(base)

        boundary = "----benchboundary"
        pdf = SAMPLE_PDF.read_bytes()
        body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{SAMPLE_PDF.name}"\r\n'
            "Content-Type: application/pdf\r\n\r\n"
        ).encode() + pdf + f"\r\n--{boundary}--\r\n".encode()
        request = urllib.request.Request(
            base + "/api/documents",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            document = json.loads(response.read().decode("utf-8"))

        # Warm-up, then timed runs.
        for question in QUESTIONS[:2]:
            post_json(base + "/api/ask", {"document_id": document["document_id"], "question": question})

        samples = []
        for index in range(args.runs):
            question = QUESTIONS[index % len(QUESTIONS)]
            started = time.perf_counter()
            result = post_json(
                base + "/api/ask",
                {"document_id": document["document_id"], "question": question},
            )
            samples.append((time.perf_counter() - started) * 1000.0)
            if result["supported"] and not result["citations"]:
                raise RuntimeError("supported answer without a citation")

        samples.sort()
        p50 = statistics.median(samples)
        p95 = samples[min(len(samples) - 1, int(round(0.95 * len(samples))) - 1)]
        report = {
            "runs": len(samples),
            "document_pages": document["pages"],
            "chunks": document["chunks"],
            "p50_ms": round(p50, 2),
            "p95_ms": round(p95, 2),
            "min_ms": round(min(samples), 2),
            "max_ms": round(max(samples), 2),
            "mode": "extractive",
        }
        (ROOT / "bench-results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return 0
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


if __name__ == "__main__":
    raise SystemExit(main())
