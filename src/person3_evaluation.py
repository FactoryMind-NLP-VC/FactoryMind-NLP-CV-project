"""
NLP Task 2 - PERSON 3: Evaluation, Comparison & Unseen-Text Inference
Covers Task 8 (evaluate every model), Task 9 (compare five models), Task 10 (predict unseen text).

Reads Person 1 + Person 2 artifacts from artifacts/ and writes everything to outputs_p3/
"""
import os
import sys
from pathlib import Path

# Delegate directly to root person3_evaluation.py or run standalone
root_script = Path(__file__).resolve().parent.parent / "person3_evaluation.py"
if root_script.exists():
    with open(root_script, "r", encoding="utf-8") as f:
        code = f.read()
    exec(compile(code, str(root_script), 'exec'))
