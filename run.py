"""Start ChainBot:  .venv\\Scripts\\python run.py"""
import multiprocessing
import sys


def main():
    from chainbot.ui.app import main as ui_main
    return ui_main()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
