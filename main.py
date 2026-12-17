"""Single entry point for the demo runners and the trend detection models.

Usage:
    python main.py {single|trend|verify|deid}
    python main.py model <step> [options]     e.g. python main.py model train --head gru

``model`` forwards its options unchanged to ``src/trend_model/<step>.py``, so
``python main.py model train --help`` equals ``python -m src.trend_model.train --help``.
"""
import importlib
import sys

LABELING = {
    "single": "label_single",
    "trend": "label_trend",
    "verify": "verify_patients",
    "deid": "deidentify",
}

# Steps of the trend detection models (modules of src/trend_model with a main()).
MODEL_STEPS = ("synthetic", "train", "finetune", "sft", "zeroshot", "two_stage", "stack", "report", "evaluate",
               "learning_curve")


def _labeling_runner(module: str):
    def run():
        # Imported on use so that the model steps do not need the annotation dependencies.
        from dotenv import load_dotenv
        load_dotenv()
        importlib.import_module(f"src.labeling.{module}").main()
    return run


TASKS = {task: _labeling_runner(module) for task, module in LABELING.items()}


def dispatch(task: str):
    if task not in TASKS:
        print(f"Unknown task '{task}'. Choose one of: {', '.join(TASKS)}, model")
        raise SystemExit(2)
    TASKS[task]()


def dispatch_model(argv: list[str]):
    """Run one step of the trend detection models with the remaining command-line options."""
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in MODEL_STEPS:
        if argv and argv[0] not in ("-h", "--help"):
            print(f"Unknown step '{argv[0]}'.")
        print(f"Usage: python main.py model {{{'|'.join(MODEL_STEPS)}}} [options]")
        raise SystemExit(0 if argv and argv[0] in ("-h", "--help") else 2)
    step = argv[0]
    module = importlib.import_module(f"src.trend_model.{step}")
    sys.argv = [f"main.py model {step}", *argv[1:]]
    module.main()


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "model":
        dispatch_model(sys.argv[2:])
    elif len(sys.argv) != 2:
        print(f"Usage: python main.py {{{'|'.join(TASKS)}}}\n       python main.py model <step> [options]")
        raise SystemExit(2)
    else:
        dispatch(sys.argv[1])
