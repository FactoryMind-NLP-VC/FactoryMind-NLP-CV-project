# -*- coding: utf-8 -*-
"""
FactoryMind v2 - NLP Maintenance Ticket Classification
Person 1: Data & Classical ML Lead
Defect Root Cause Categories:
  C0: Cap misalignment
  C1: Torque drift
  C2: Label-feed jam
  C3: Fill-level variation
  C4: Inspection calibration drift
  C5: Other/Undeterminable
"""

LABEL_MAP = {
    "C0": 0,
    "C1": 1,
    "C2": 2,
    "C3": 3,
    "C4": 4,
    "C5": 5,
}

DEFECT_NAMES = {
    "C0": "Cap misalignment",
    "C1": "Torque drift",
    "C2": "Label-feed jam",
    "C3": "Fill-level variation",
    "C4": "Inspection calibration drift",
    "C5": "Other/Undeterminable",
}
