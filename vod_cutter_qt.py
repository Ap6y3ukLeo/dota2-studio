"""Точка входа нового интерфейса Dota 2 Studio (PySide6 / Qt 6).

Работает и при запуске через `python vod_cutter_qt.py`, и через `.venv\\Scripts\\python.exe vod_cutter_qt.py`:
если в текущем Python нет PySide6, но рядом есть `.venv`, скрипт прозрачно перезапускает себя в `.venv`.
"""
import os
import subprocess
import sys


def _ensure_pyside6_env() -> None:
    try:
        import PySide6  # noqa: F401
        return
    except ImportError:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    venv_py = os.path.join(here, ".venv", "Scripts", "python.exe")
    if os.path.exists(venv_py) and os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(os.path.abspath(venv_py)):
        sys.exit(subprocess.call([venv_py, os.path.abspath(__file__), *sys.argv[1:]]))
    print(
        "PySide6 не установлен. Выполните в папке проекта:\n"
        "  python -m venv --system-site-packages .venv\n"
        "  .venv\\Scripts\\pip.exe install PySide6-Essentials",
        file=sys.stderr,
    )
    sys.exit(1)


if __name__ == "__main__":
    _ensure_pyside6_env()
    from studio_qt.app import main
    sys.exit(main())
