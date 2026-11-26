"""Run the published XStoryCloze stages with the executed compatibility adapter."""
import argparse
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
XSC = HERE.parent / 'xstorycloze_end_to_end'


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model-root', type=Path, required=True)
    args, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    # Help must work without importing GPU libraries.
    path = XSC / 'execution/scripts/run_reproduction.py'
    spec = importlib.util.spec_from_file_location('public_xsc_entry', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if '--help' not in remaining and '-h' not in remaining:
        from runtime_compat import install
        install(XSC / 'execution', args.model_root)
    return module.main()


if __name__ == '__main__':
    raise SystemExit(main())

