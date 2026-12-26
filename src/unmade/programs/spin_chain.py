"""Ground-state energy of the spin-1/2 Heisenberg ring by Lanczos iteration on the full 2^n state vector, on one or several accelerators.

A self-contained program for rented or borrowed machines: it needs only PyTorch. The vector is cut by its highest bits into one equal part per
device, and only the bonds that cross the cut exchange data. Two vectors are held, 8 * 2^n bytes in single precision over all devices together.

    python spin_chain.py '{"sites": [12, 20], "parts": 1, "budget_s": 60}'      # writes and prints result.json
"""

import json
import math
import os
import platform
import sys
import time


def lowest(alpha, beta):
    """The smallest eigenvalue of the symmetric tridiagonal matrix, by bisection."""
    reach = max(abs(a) for a in alpha) + 2 * max([0, *map(abs, beta)]) + 1
    lo, hi = -reach, reach
    for _ in range(100):
        mid = (lo + hi) / 2
        d, below = 1.0, 0
        for i, a in enumerate(alpha):
            d = a - mid - (beta[i - 1] ** 2 / d if i else 0)
            d = d or 1e-300
            below += d < 0
        lo, hi = (lo, mid) if below else (mid, hi)
    return (lo + hi) / 2


def dimers(sites):
    """The start vector: neighbouring spins paired into singlets, as (index, sign) of its non-zero entries. It has the total spin of the
    ground state: zero, or one half when an odd ring leaves the last spin, bit value 0, unpaired."""
    entries = [(0, 1)]
    for pair in range(sites // 2):
        entries = [(i | bit << 2 * pair, s * sign) for i, s in entries for bit, sign in ((1, 1), (2, -1))]
    return entries


class Ring:
    def __init__(self, torch, sites, devices):
        self.t, self.n, self.dev = torch, sites, devices
        self.cut = len(devices).bit_length() - 1
        if 1 << self.cut != len(devices) or sites - self.cut < 4:
            raise ValueError("needs a power of two of parts, and at least four sites in each")
        self.low = sites - self.cut  # bits inside one part
        self.moved = 0
        self.width = 8 if any(d.type == "cuda" for d in devices) else 5  # neighbouring spins whose bonds are applied together as one matrix

    def block(self, bits, like):
        """The bonds among `bits` neighbouring spins, as a matrix, without the +1/4 that every bond also has."""
        rows = [[0.0] * (1 << bits) for _ in range(1 << bits)]
        for state in range(1 << bits):
            for i in range(bits - 1):
                if (state >> i ^ state >> i + 1) & 1:
                    rows[state][state] -= 0.5
                    rows[state][state ^ 3 << i] += 0.5
        return self.t.tensor(rows, dtype=like.dtype, device=like.device)

    def inside(self, a, b):
        """a += (the bonds between two bits inside a part) b, a few spins at a time."""
        for i in range(0, self.low - 1, self.width - 1):
            bits = min(self.width, self.low - i)
            h, side, run = self.block(bits, b), 1 << bits, 1 << i
            if not i:
                a.view(-1, side).addmm_(b.view(-1, side), h)
            elif run >= 1 << 10:
                x, y = a.view(-1, side, run), b.view(-1, side, run)
                for k in range(len(y)):
                    x[k].addmm_(h, y[k])
            else:  # too many small matrices for one call each: turn a piece so that they become one
                size = max(1 << 26, side * run) if len(b) >= 1 << 26 else len(b)
                for k in range(0, len(b), size):
                    y = b[k : k + size].view(-1, side, run).transpose(1, 2).reshape(-1, side) @ h
                    a[k : k + size].view(-1, side, run).add_(y.view(-1, run, side).transpose(1, 2))

    def zeros(self):
        return [self.t.zeros(1 << self.low, dtype=self.t.float32, device=d) for d in self.dev]

    def start(self):
        v = self.zeros()
        entries, norm = dimers(self.n), 2 ** (-(self.n // 2) / 2)
        for k, part in enumerate(v):
            mine = [(i & (1 << self.low) - 1, s * norm) for i, s in entries if i >> self.low == k]
            if mine:
                part[self.t.tensor([i for i, _ in mine], device=part.device)] = self.t.tensor(
                    [s for _, s in mine], dtype=part.dtype, device=part.device
                )
        return v

    def dot(self, a, b):
        """In double precision, a piece at a time, so that billions of terms do not lose accuracy."""
        size = 1 << 26
        sums = [(x[i : i + size].double() @ y[i : i + size].double()) for x, y in zip(a, b) for i in range(0, len(x), size)]
        return math.fsum(s.item() for s in sums)

    def exchange(self, out, mine, theirs):
        """out += (theirs - mine) / 2, where theirs may be on another device; copied in pieces to keep the extra memory small."""
        out.add_(mine, alpha=-0.5)
        size = 1 << 26
        for i in range(0, len(out), size):
            piece = theirs[i : i + size]
            if piece.device != out.device:
                self.moved += piece.numel() * 4
                piece = piece.contiguous().to(out.device)
            out[i : i + size].add_(piece, alpha=0.5)

    def add_h(self, u, v):
        """u += H v with H the sum of S_i . S_i+1. A bond leaves equal spins alone (+1/4) and mixes opposite ones."""
        for k in range(len(v)):
            a, b, low = u[k], v[k], self.low
            a.add_(b, alpha=self.n / 4)
            self.inside(a, b)
            if not self.cut:
                x, y = a.view(2, -1, 2), b.view(2, -1, 2)
                for p, q in ((0, 1), (1, 0)):
                    x[p, :, q].add_(y[q, :, p], alpha=0.5).add_(y[p, :, q], alpha=-0.5)
                continue
            half, bit = 1 << low - 1, k & 1  # the bond between the highest bit inside and the lowest bit of the part number
            here = slice(0, half) if bit else slice(half, None)
            there = slice(half, None) if bit else slice(0, half)
            self.exchange(a[here], b[here], v[k ^ 1][there])
            for i in range(self.cut - 1):  # bonds between two bits of the part number: whole parts change places
                if (k >> i ^ k >> i + 1) & 1:
                    self.exchange(a, b, v[k ^ 3 << i])
            top = k >> self.cut - 1 & 1  # the bond that closes the ring
            self.exchange(a[1 - top :: 2], b[1 - top :: 2], v[k ^ 1 << self.cut - 1][top::2])

    def solve(self, tolerance, deadline, most=200):
        v, u, alpha, beta, last = self.start(), self.zeros(), [], [], None
        while True:
            self.add_h(u, v)
            alpha.append(self.dot(u, v))
            for x, y in zip(u, v):
                x.add_(y, alpha=-alpha[-1])
            energy = lowest(alpha, beta)
            done = last is not None and abs(energy - last) < tolerance
            if done or len(alpha) >= most or time.monotonic() > deadline:
                return energy, len(alpha), done
            last = energy
            beta.append(math.sqrt(self.dot(u, u)))
            for x, y in zip(u, v):
                x.div_(beta[-1])
                y.mul_(-beta[-1])
            u, v = v, u


def machine(torch):
    gpus = (
        [
            {"name": torch.cuda.get_device_name(i), "memory_mb": torch.cuda.mem_get_info(i)[1] >> 20, "free_mb": torch.cuda.mem_get_info(i)[0] >> 20}
            for i in range(torch.cuda.device_count())
        ]
        if torch.cuda.is_available()
        else []
    )
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >> 20
    return {
        "system": platform.platform(),
        "machine": platform.machine(),
        "cores": os.cpu_count(),
        "memory_mb": ram,
        "accelerators": gpus,
        "torch": torch.__version__,
        "backend": "rocm" if getattr(torch.version, "hip", None) else "cuda" if gpus else "cpu",
    }


def run(job):
    import torch

    begun, about = time.monotonic(), machine(torch)
    real = [torch.device("cuda", i) for i in range(len(about["accelerators"]))] or [torch.device("cpu")]
    parts, runs = job.get("parts", 1), []
    devices = [real[i * len(real) // parts] if parts >= len(real) else real[i] for i in range(parts)]
    for sites in job["sites"]:
        for i in range(len(about["accelerators"])):
            torch.cuda.reset_peak_memory_stats(i)
        t0 = time.monotonic()
        entry = {"sites": sites, "parts": parts, "devices": sorted({str(d) for d in devices}), "vector_mb": (4 << sites) >> 20}
        try:
            ring = Ring(torch, sites, devices)
            energy, steps, done = ring.solve(job.get("tolerance", 1e-6), begun + job.get("budget_s", 600))
            entry |= {"energy": energy, "iterations": steps, "converged": done, "moved_mb": ring.moved >> 20}
        except (RuntimeError, MemoryError, ValueError) as e:
            entry["error"] = f"{type(e).__name__}: {e}"[:300]
        entry["seconds"] = round(time.monotonic() - t0, 3)
        entry["peak_mb"] = [torch.cuda.max_memory_allocated(i) >> 20 for i in range(len(about["accelerators"]))]
        ring = None
        if about["accelerators"]:
            torch.cuda.empty_cache()
        runs.append(entry)
        if time.monotonic() - begun > job.get("budget_s", 600):
            break
    return {"program": "spin_chain", "job": job, "machine": about, "runs": runs, "seconds": round(time.monotonic() - begun, 3)}


if __name__ == "__main__":
    result = json.dumps(run(json.loads(sys.argv[1])), indent=1)
    with open("result.json", "w") as f:
        f.write(result)
    print(result)
