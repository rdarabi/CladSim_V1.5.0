"""Launcher for the CladSim desktop application."""
import multiprocessing
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    multiprocessing.freeze_support()
    if len(sys.argv) > 1 and sys.argv[1] == "--cli":
        from cladsim.cli import main
        sys.exit(main(sys.argv[2:]))
    from cladsim.gui import main
    main()
