#!/usr/bin/env python3
"""Launcher for the SuANN GUI (kept for backward compatibility).

    python microrobot_simulator.py [--model path/to/model_ANN_3.ckpt] [--policy policy.zip]

Equivalent to ``python -m suann.gui`` or the ``suann-gui`` command.
"""
import sys

from suann.gui import main

if __name__ == "__main__":
    sys.exit(main())
