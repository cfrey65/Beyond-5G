import numpy as np
import heapq
import itertools
import math

class ConvolutionalCode:
    def __init__(self, m, generators):
        """
        m = memory (number of shift registers)
        generators = list of generator polynomials (e.g. [[1,1,1], [1,0,1]])
        """
        self.m = m
        self.generators = generators  # list of lists
        self.state = [0] * m

    def reset(self):
        self.state = [0] * self.m

    def step(self, inp):
        """
        One encoder step
        """
        full_state = [inp] + self.state
        outputs = []

        for g in self.generators:
            val = 0
            for i in range(len(g)):
                if g[i] == 1:
                    val ^= full_state[i]
            outputs.append(val)

        # shift register update
        self.state = [inp] + self.state[:-1]

        return tuple(outputs)

    def encode(self, bits):
        self.reset()
        return [self.step(b) for b in bits]


def build_trellis(m, generators, T):
    """
    Build time-expanded trellis graph
    Nodes: (state, time)
    Edges: ((state, t) -> (next_state, t+1), label=output, input bit)
    """
    states = list(itertools.product([0,1], repeat=m))
    graph = {}

    for t in range(T):
        for s in states:
            for inp in [0, 1]:
                encoder = ConvolutionalCode(m, generators)
                encoder.state = list(s)

                out = encoder.step(inp)
                next_state = tuple(encoder.state)

                graph.setdefault((s, t), []).append(
                    ((next_state, t+1), out, inp)
                )

    return graph

def bpsk_map(encoded):
    return [
        tuple(1 - 2*b for b in symbol)
        for symbol in encoded
    ]

import numpy as np

def add_awgn(signal, sigma=0.5):
    noisy = []
    for symbol in signal:
        noisy_symbol = tuple(
            s + np.random.normal(0, sigma)
            for s in symbol
        )
        noisy.append(noisy_symbol)
    return noisy

def soft_metric(expected_bits, received_signal):
    """
    expected_bits: (0,1) tuple
    received_signal: real-valued tuple
    """
    expected_signal = [1 - 2*b for b in expected_bits]

    return sum(
        (r - s)**2
        for r, s in zip(received_signal, expected_signal)
    )

def hamming(a, b):
    return sum(x != y for x, y in zip(a, b))


def dijkstra_decode(graph, received, m):
    """
    received = list of tuples (same size as encoder output)
    """
    start_state=(tuple(np.zeros(m)), 0)
    pq = []
    heapq.heappush(pq, (0, start_state))

    dist = {start_state: 0}
    prev = {}

    while pq:
        cost, node = heapq.heappop(pq)

        if node not in graph:
            continue

        for (nbr, out, inp) in graph[node]:
            t = node[1]
            if t >= len(received):
                continue

            w = hamming(out, received[t])
            new_cost = cost + w

            if nbr not in dist or new_cost < dist[nbr]:
                dist[nbr] = new_cost
                prev[nbr] = (node, inp)
                heapq.heappush(pq, (new_cost, nbr))

    # find best end node
    end_nodes = [n for n in dist if n[1] == len(received)]
    best = min(end_nodes, key=lambda n: dist[n])

    # backtrack
    decoded = []
    cur = best
    while cur != start_state:
        cur, bit = prev[cur]
        decoded.append(bit)

    return decoded[::-1]


def viterbi_decode(m, received):
    states = list(itertools.product([0,1], repeat=m))

    # path metric
    metrics = {s: math.inf for s in states}
    metrics[(0,)*m] = 0

    # backpointers: state -> (prev_state, input_bit)
    backptr = {s: None for s in states}

    for t in range(len(received)):
        new_metrics = {s: math.inf for s in states}
        new_backptr = {s: None for s in states}

        for state in states:
            if metrics[state] == math.inf:
                continue

            for inp in [0, 1]:
                # MUST use same transition logic as your encoder
                encoder = ConvolutionalCode(m, generators)
                encoder.state = list(state)

                out = encoder.step(inp)
                next_state = tuple(encoder.state)

                cost = metrics[state] + hamming(out, received[t])

                if cost < new_metrics[next_state]:
                    new_metrics[next_state] = cost
                    new_backptr[next_state] = (state, inp)

        metrics = new_metrics
        backptr = new_backptr

    # choose best final state
    best_state = min(metrics, key=metrics.get)

    # backtrack
    decoded = []
    cur = best_state

    while backptr[cur] is not None:
        prev, inp = backptr[cur]
        decoded.append(inp)
        cur = prev

    return decoded[::-1]

def add_noise(encoded, p=0.05):
    """
    Flip each bit independently with probability p
    """
    noisy = []
    for symbol in encoded:
        noisy_symbol = tuple(
            (b ^ 1) if np.random.rand() < p else b
            for b in symbol
        )
        noisy.append(noisy_symbol)
    return noisy


# ===== Example =====
if __name__ == "__main__":
    m = 3
    generators = [
        [1,1,1,1],
        [1,0,1,1],
        [1,0,1, 0]
    ]

    msg = [1,0,1,1,0]

    enc = ConvolutionalCode(m, generators)
    encoded = enc.encode(msg)

    # add noise (flip one bit)
    received = add_noise(encoded, p=0.0) 
    #received = encoded.copy()
    
    trellis = build_trellis(m, generators, len(received))

    decoded = viterbi_decode(m, received)

    print("Message:  ", msg)
    print("Encoded:  ", encoded)
    print("Received: ", received)
    print("Decoded:  ", decoded)