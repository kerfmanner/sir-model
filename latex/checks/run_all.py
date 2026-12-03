"""Run every SymPy check script in this directory; exit 1 if any fails."""
import pathlib
import runpy
import sys
import traceback

here = pathlib.Path(__file__).parent
failed = 0
for f in sorted(here.glob('check_*.py')):
    try:
        runpy.run_path(str(f), run_name='__main__')
    except Exception:  # noqa: BLE001 - report every failing script
        failed += 1
        print(f'FAILED: {f.name}')
        traceback.print_exc()
print(f'{failed} check script(s) failed' if failed else 'all SymPy checks passed')
sys.exit(1 if failed else 0)
