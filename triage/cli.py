"""CLI: triage de tickets con DSPy. Ver README."""
import argparse
import json
import os
import sys
from pathlib import Path

import dspy
from dspy.utils import DummyLM

from .program import Triage, metric

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "examples" / "tickets.jsonl"
CANNED = ROOT / "examples" / "canned.json"


def load_jsonl(path) -> list[dict]:
    src = sys.stdin if str(path) == "-" else open(path, encoding="utf-8")
    with src:
        return [json.loads(l) for l in src if l.strip()]


def setup_lm(args) -> None:
    if args.offline:
        # LM simulado: devuelve respuestas pregrabadas, solo valido para examples/tickets.jsonl
        dspy.configure(lm=DummyLM(json.loads(CANNED.read_text(encoding="utf-8"))))
        return
    model = args.model or os.environ.get("DSPY_MODEL")
    if not model:
        sys.exit("Falta el modelo: usa --model openai/gpt-4o-mini (o DSPY_MODEL) + la API key del proveedor, o --offline.")
    dspy.configure(lm=dspy.LM(model, cache=False))


def cmd_triage(args):
    text = args.text or sys.stdin.read()
    print(json.dumps(Triage()(ticket=text.strip()).toDict(), ensure_ascii=False, indent=2))


def cmd_batch(args):
    prog = Triage()
    for row in load_jsonl(args.input):
        pred = prog(ticket=row["ticket"], with_reply=not args.no_reply)
        print(json.dumps({**row, "triage": pred.toDict()}, ensure_ascii=False))


def cmd_eval(args):
    prog = Triage()
    rows = load_jsonl(args.input)
    scores = []
    for row in rows:
        ex = dspy.Example(**row).with_inputs("ticket")
        pred = prog(ticket=ex.ticket, with_reply=args.offline)  # offline: las respuestas pregrabadas vienen de a pares
        s = metric(ex, pred)
        scores.append(s)
        print(f"{s:.1f}  esperado={ex.category}/{ex.priority}  obtenido={pred.category}/{pred.priority}")
    print(f"\nScore promedio: {sum(scores) / len(scores):.2f} sobre {len(scores)} tickets")


def build_parser():
    p = argparse.ArgumentParser(prog="triage", description="Triage de tickets de soporte con DSPy")
    p.add_argument("--model", help="ej. openai/gpt-4o-mini (o variable DSPY_MODEL)")
    p.add_argument("--offline", action="store_true", help="LM simulado con las muestras de examples/")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("triage", help="un ticket (argumento o stdin)")
    s.add_argument("text", nargs="?")
    s.set_defaults(fn=cmd_triage)
    s = sub.add_parser("batch", help="JSONL de tickets -> JSONL con triage")
    s.add_argument("input")
    s.add_argument("--no-reply", action="store_true")
    s.set_defaults(fn=cmd_batch)
    s = sub.add_parser("eval", help="mide accuracy contra un JSONL etiquetado")
    s.add_argument("input")
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("demo", help="corre las muestras incluidas con el LM simulado")
    s.set_defaults(fn=lambda a: cmd_batch(argparse.Namespace(input=SAMPLES, no_reply=False)), offline=True)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    setup_lm(args)
    args.fn(args)


if __name__ == "__main__":
    main()
