#!/usr/bin/env python3
"""Timed engine-vs-engine UCI matches with paired openings (each played with both colours).

python3 match.py --a "<1st engine>" --b "<2nd engine>" --tc 60+0.6 --pairs 100 --book openings.pgn
Reports Elo +/- one standard error, computed over opening pairs.
"""

import argparse
import datetime
import math
import random
import shlex
import time

import chess
import chess.engine
import chess.pgn


def parse_tc(tc):
    base, _, inc = tc.partition("+")
    return float(base), float(inc or 0)


def load_openings(path, plies, count, seed):
    rng = random.Random(seed)
    if not path:
        openings = []
        while len(openings) < count:
            board = chess.Board()
            moves = []
            for _ in range(plies):
                move = rng.choice(list(board.legal_moves))
                board.push(move)
                moves.append(move)
            if not board.is_game_over():
                openings.append(moves)
        return openings
    openings = []
    with open(path) as book:
        while True:
            game = chess.pgn.read_game(book)
            if game is None:
                break
            moves = list(game.mainline_moves())[:plies]
            if len(moves) == plies:
                openings.append(moves)
    rng.shuffle(openings)
    if len(openings) < count:
        raise SystemExit(f"book has only {len(openings)} usable openings, need {count}")
    return openings[:count]


def open_engine(cmd, options):
    engine = chess.engine.SimpleEngine.popen_uci(shlex.split(cmd), timeout=None)
    for name, value in (options or {}).items():
        try:
            engine.configure({name: value})
        except chess.engine.EngineError:
            pass
    return engine


def play_game(white, black, names, opening, tc_white, tc_black, max_plies=500):
    board = chess.Board()
    for move in opening:
        board.push(move)
    increment = {chess.WHITE: tc_white[1], chess.BLACK: tc_black[1]}
    clock = {chess.WHITE: tc_white[0], chess.BLACK: tc_black[0]}
    engines = {chess.WHITE: white, chess.BLACK: black}
    game_id = object()  # a new game key makes python-chess send ucinewgame
    termination = None
    while not (board.is_game_over() or board.is_repetition(3) or board.halfmove_clock >= 100) and board.ply() < max_plies:
        side = board.turn
        limit = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK], white_inc=increment[chess.WHITE], black_inc=increment[chess.BLACK])
        start = time.perf_counter()
        reply = engines[side].play(board, limit, game=game_id)
        clock[side] -= time.perf_counter() - start
        if clock[side] < 0:
            termination = "time forfeit"
            result = "0-1" if side == chess.WHITE else "1-0"
            break
        clock[side] += increment[side]
        board.push(reply.move)
    else:
        result = board.result() if board.is_game_over() else "1/2-1/2"
        if result == "*":
            result = "1/2-1/2"
        if board.ply() >= max_plies and not board.is_game_over():
            termination = "max plies"
    game = chess.pgn.Game.from_board(board)
    time_control = f"{tc_white[0]:g}+{tc_white[1]:g}" + ("" if tc_white == tc_black else f" vs {tc_black[0]:g}+{tc_black[1]:g}")
    game.headers.update({"White": names[0], "Black": names[1], "Result": result, "TimeControl": time_control, "Date": datetime.date.today().strftime("%Y.%m.%d")})
    if termination:
        game.headers["Termination"] = termination
    return result, game


def elo_se(points, pairs):
    score = points / (2 * pairs)
    clipped = min(max(score, 1e-3), 1 - 1e-3)
    elo = -400 * math.log10(1 / clipped - 1)
    elo_error = 400 / (math.log(10) * clipped * (1 - clipped)) * math.sqrt(clipped * (1 - clipped) / pairs)
    return score, elo, elo_error


def parse_options(pairs):
    options = {}
    for pair in pairs:
        name, value = pair.split("=", 1)
        options[name] = int(value) if value.lstrip("-").isdigit() else value
    return options


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True)
    parser.add_argument("--a-name", default="A")
    parser.add_argument("--b", required=True)
    parser.add_argument("--b-name", default="B")
    parser.add_argument("--a-opt", action="append", default=[], help="UCI option for A, e.g. Sims=64")
    parser.add_argument("--b-opt", action="append", default=[], help="UCI option for B, e.g. Threads=1")
    parser.add_argument("--tc", default="60+0.6", help="base+increment in seconds (both engines)")
    parser.add_argument("--tc-b", default=None, help="engine B's own base+increment, e.g. a CPU-speed-scaled CCRL time control")
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--book", default=None)
    parser.add_argument("--book-plies", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pgn", default="match.pgn")
    args = parser.parse_args()

    tc_a = parse_tc(args.tc)
    tc_b = parse_tc(args.tc_b) if args.tc_b else tc_a
    openings = load_openings(args.book, args.book_plies, args.pairs, args.seed)
    engine_a, engine_b = open_engine(args.a, parse_options(args.a_opt)), open_engine(args.b, parse_options(args.b_opt))
    start = time.time()
    engine_a.ping()
    engine_b.ping()  # isready/readyok: engines finish start up work first
    print(f"engines ready after {time.time() - start:.1f}s: {engine_a.id.get('name')} | {engine_b.id.get('name')}", flush=True)
    points, wins, draws, losses, flags = 0.0, 0, 0, 0, 0
    t_start = time.time()
    try:
        with open(args.pgn, "a") as pgn_out:
            for pair_idx, opening in enumerate(openings):
                for a_white in (True, False):
                    white, black = (engine_a, engine_b) if a_white else (engine_b, engine_a)
                    names = (args.a_name, args.b_name) if a_white else (args.b_name, args.a_name)
                    tc_white, tc_black = (tc_a, tc_b) if a_white else (tc_b, tc_a)
                    result, game = play_game(white, black, names, opening, tc_white, tc_black)
                    print(game, file=pgn_out, end="\n\n")
                    pgn_out.flush()
                    score = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
                    score = score if a_white else 1.0 - score
                    points += score
                    wins += score == 1.0
                    draws += score == 0.5
                    losses += score == 0.0
                    flags += game.headers.get("Termination") == "time forfeit"
                score, elo, elo_error = elo_se(points, pair_idx + 1)
                estimate = f"Elo {elo:+.0f} +/- {elo_error:.0f}" if 0 < score < 1 else "Elo n/a (score at 0 or 1)"
                print(f"pair {pair_idx + 1:4d}/{len(openings)} | {args.a_name} W{wins} D{draws} L{losses} | score {score:.3f} | {estimate} | flags {flags} | {(time.time() - t_start) / 60:.1f} min", flush=True)
    finally:
        engine_a.quit()
        engine_b.quit()


if __name__ == "__main__":
    main()
