# dspy-triage

Triage de tickets de soporte con [DSPy](https://dspy.ai). **Proyecto de práctica** para explorar signatures y módulos de DSPy; no es un producto.

## Qué hace

Dado el texto de un ticket, un módulo DSPy (`Triage`) hace dos pasos con `dspy.Predict`:

1. **Clasifica**: categoría (`billing`, `bug`, `account`, `feature_request`, `other`), prioridad, resumen de una frase e identificadores citados (facturas, emails).
2. **Redacta** una respuesta borrador para el cliente.

Comandos del CLI:

| Comando | Qué hace |
|---|---|
| `triage "texto"` | Triage de un ticket (argumento o stdin) |
| `batch archivo.jsonl` | Triage de un JSONL (`{"ticket": ...}` por línea); `--no-reply` omite la respuesta |
| `eval archivo.jsonl` | Mide la accuracy (categoría + prioridad) contra tickets etiquetados |
| `demo` | Corre las 4 muestras de `examples/` sin red ni API key |

## Cómo correrlo

```bash
python3 -m venv .venv && .venv/bin/pip install dspy pytest
.venv/bin/python -m triage.cli demo
```

Con un modelo real (cualquiera que soporte LiteLLM, con su API key en el entorno):

```bash
export OPENAI_API_KEY=...
.venv/bin/python -m triage.cli --model openai/gpt-4o-mini triage "No me llega el mail de recuperación de contraseña"
.venv/bin/python -m triage.cli --model openai/gpt-4o-mini eval examples/tickets.jsonl
```

## Aclaración honesta sobre `--offline` / `demo`

El modo offline usa `dspy.utils.DummyLM` con respuestas **pregrabadas** (`examples/canned.json`) para las 4 muestras: sirve para ver el flujo y para los tests, pero **no es un modelo** y no clasifica tickets nuevos. La calidad real depende del modelo que le conectes; yo verifiqué el flujo offline, no con un LLM real.

## Tests

```bash
.venv/bin/python -m pytest -q
```
