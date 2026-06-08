#!/usr/bin/env python3
"""
sentence_deck.py — encode English sentences as a shuffled deck of cards.

A deck of 52 cards has 52! ≈ 2^225.58 permutations → 225-bit budget.
Uses an LLM + arithmetic coding to approach the Shannon entropy limit for English.

Usage:
    uv run sentence_deck.py encode "The quick brown fox jumps over the lazy dog."
    uv run sentence_deck.py decode "A♠ 3♥ 7♦ ..."
    uv run sentence_deck.py bench "Your sentence."
    uv run sentence_deck.py bench "Your sentence." --model meta-llama/Llama-3.1-8B
"""

import bisect
import math
import sys
import argparse

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── Constants ─────────────────────────────────────────────────────────────────

DECK_SIZE   = 52
FACTORIAL   = math.factorial(DECK_SIZE)
BIT_BUDGET  = FACTORIAL.bit_length() - 1  # 225
PRECISION   = 1 << 24

SUITS = ['♠', '♥', '♦', '♣']
RANKS = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K']

# ── Deck ↔ integer ────────────────────────────────────────────────────────────

def int_to_deck(n: int) -> list[int]:
    cards = list(range(DECK_SIZE))
    deck = []
    for k in range(DECK_SIZE, 0, -1):
        i, n = divmod(n, math.factorial(k - 1))
        deck.append(cards.pop(i))
    return deck


def deck_to_int(deck: list[int]) -> int:
    cards = list(range(DECK_SIZE))
    n = 0
    for pos, card in enumerate(deck):
        k = DECK_SIZE - pos
        i = cards.index(card)
        n += i * math.factorial(k - 1)
        cards.pop(i)
    return n


def fmt_deck(deck: list[int]) -> str:
    return ' '.join(f"{RANKS[c % 13]}{SUITS[c // 13]}" for c in deck)


def parse_deck(s: str) -> list[int]:
    cards = []
    for token in s.strip().split():
        for si, suit in enumerate(SUITS):
            if token.endswith(suit):
                rank_str = token[: -len(suit)]
                ri = RANKS.index(rank_str)
                cards.append(ri + si * 13)
                break
    return cards


# ── Language model ────────────────────────────────────────────────────────────

_tokenizer = None
_model     = None
_device    = None

MODEL_NAME = "gpt2-xl"
MODEL_DIR  = "./models"


def best_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_model():
    global _tokenizer, _model, _device
    if _model is None:
        _device = best_device()
        print(f"Loading {MODEL_NAME} on {_device}…", file=sys.stderr)
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, cache_dir=MODEL_DIR)
        if _tokenizer.pad_token_id is None:
            _tokenizer.pad_token_id = _tokenizer.eos_token_id
        _model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, cache_dir=MODEL_DIR, torch_dtype="auto",
        ).to(_device)
        _model.eval()
        print("Ready.", file=sys.stderr)
    return _tokenizer, _model


def get_cdf(context_ids: list[int]) -> list[int]:
    tokenizer, model = load_model()
    ctx = context_ids if context_ids else [tokenizer.bos_token_id or tokenizer.eos_token_id]

    with torch.no_grad():
        ids    = torch.tensor([ctx], device=_device)
        logits = model(ids).logits[0, -1, :]
        probs  = torch.softmax(logits, dim=-1).cpu().numpy()

    scaled = [max(1, int(float(p) * PRECISION)) for p in probs]
    diff   = PRECISION - sum(scaled)
    scaled[int(probs.argmax())] += diff

    cdf = [0] * (len(scaled) + 1)
    for i, s in enumerate(scaled):
        cdf[i + 1] = cdf[i] + s
    return cdf


# ── Arithmetic coding ─────────────────────────────────────────────────────────

def encode(text: str, verbose: bool = False) -> int:
    tokenizer, _ = load_model()
    eos    = tokenizer.eos_token_id
    tokens = tokenizer.encode(text) + [eos]

    lo, hi    = 0, FACTORIAL
    context   = []
    bits_used = 0.0

    for tok_id in tokens:
        cdf = get_cdf(context)
        r   = hi - lo

        new_lo = lo + r * cdf[tok_id]     // PRECISION
        new_hi = lo + r * cdf[tok_id + 1] // PRECISION
        if new_hi <= new_lo:
            new_hi = new_lo + 1

        token_bits = math.log2(PRECISION / max(1, cdf[tok_id + 1] - cdf[tok_id]))
        bits_used += token_bits

        if verbose:
            tok_str   = tokenizer.decode([tok_id])
            print(f"  {tok_str!r:20} +{token_bits:5.2f} bits  "
                  f"({BIT_BUDGET - bits_used:.1f} remaining)", file=sys.stderr)

        if bits_used > BIT_BUDGET:
            print(f"\n✗ Text too long — used {bits_used:.1f} bits, "
                  f"budget is {BIT_BUDGET}.", file=sys.stderr)
            sys.exit(1)

        lo, hi  = new_lo, new_hi
        context.append(tok_id)

    total = (lo + hi) // 2
    if verbose:
        print(f"\nTotal: {bits_used:.1f} / {BIT_BUDGET} bits used "
              f"({bits_used / BIT_BUDGET * 100:.1f}%)", file=sys.stderr)
    return total


def decode(n: int, max_tokens: int = 300) -> str:
    tokenizer, _ = load_model()
    eos = tokenizer.eos_token_id

    lo, hi  = 0, FACTORIAL
    value   = n
    context = []
    output  = []

    for _ in range(max_tokens):
        r = hi - lo
        if r <= 1:
            break

        cdf    = get_cdf(context)
        target = (value - lo) * PRECISION // r

        tok_id = bisect.bisect_right(cdf, target) - 1
        tok_id = max(0, min(tok_id, len(cdf) - 2))

        if tok_id == eos:
            break

        new_lo = lo + r * cdf[tok_id]     // PRECISION
        new_hi = lo + r * cdf[tok_id + 1] // PRECISION
        if new_hi <= new_lo:
            new_hi = new_lo + 1

        lo, hi  = new_lo, new_hi
        context.append(tok_id)
        output.append(tok_id)

    return tokenizer.decode(output)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("cmd",   nargs="?")
    parser.add_argument("arg",   nargs="?")
    parser.add_argument("--model", default=None)
    ns, _ = parser.parse_known_args()

    if ns.model:
        global MODEL_NAME
        MODEL_NAME = ns.model

    cmd = ns.cmd
    arg = ns.arg

    if not cmd or not arg:
        print(__doc__)
        sys.exit(0)

    if cmd == "encode":
        n    = encode(arg, verbose=True)
        deck = int_to_deck(n)
        print(fmt_deck(deck))

    elif cmd == "decode":
        deck = parse_deck(arg)
        if len(deck) != DECK_SIZE:
            print(f"Error: need exactly 52 cards, got {len(deck)}.", file=sys.stderr)
            sys.exit(1)
        n    = deck_to_int(deck)
        text = decode(n)
        print(text)

    elif cmd == "bench":
        tokenizer, _ = load_model()
        eos     = tokenizer.eos_token_id
        tokens  = tokenizer.encode(arg) + [eos]
        context = []
        total   = 0.0
        print(f"{'Token':<22} {'bits':>6}  {'cumulative':>10}  {'remaining':>10}")
        print("-" * 56)
        for tok_id in tokens:
            cdf  = get_cdf(context)
            prob = (cdf[tok_id + 1] - cdf[tok_id]) / PRECISION
            b    = -math.log2(max(prob, 1 / PRECISION))
            total += b
            tok_str = tokenizer.decode([tok_id])
            print(f"  {tok_str!r:<20} {b:6.2f}  {total:10.2f}  "
                  f"{BIT_BUDGET - total:10.2f}")
            context.append(tok_id)
        print("-" * 56)
        fits = total <= BIT_BUDGET
        print(f"  Total: {total:.2f} / {BIT_BUDGET} bits  "
              f"({'FITS ✓' if fits else 'TOO LONG ✗'})")

    else:
        print(f"Unknown command: {cmd!r}. Use encode / decode / bench.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
