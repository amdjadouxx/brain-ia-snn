#!/usr/bin/env python3
"""Post-create setup: verifies the environment after container creation."""

import subprocess
import sys


def check(pkg: str) -> bool:
    try:
        __import__(pkg)
        return True
    except ImportError:
        return False


packages = {
    "torch": "PyTorch",
    "torchvision": "torchvision",
    "snntorch": "snnTorch",
    "streamlit": "Streamlit",
    "matplotlib": "matplotlib",
}

print("=== Brain IA Proj — environment check ===\n")
all_ok = True
for mod, name in packages.items():
    
    ok = check(mod)
    status = "✓" if ok else "✗"
    print(f"  {status} {name}")
    if not ok:
        all_ok = False

print()
if all_ok:
    print("All packages OK. Run: streamlit run app.py")
else:
    print("Some packages missing. Run: pip install -r requirements.txt")
    sys.exit(1)
