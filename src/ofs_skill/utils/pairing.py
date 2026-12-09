"""
Pairing constants shared across subpackages.

Lives outside ``skill_assessment`` so that ``model_processing`` can use
these values without importing the ``skill_assessment`` package, which
itself imports ``model_processing``.
"""

#: Hours before the run start that the 1D pairing keeps
#: (``paired_scalar`` / ``paired_vector`` in
#: ``skill_assessment.format_paired_one_d``). Model data valid in this
#: window reaches the skill statistics.
PAIRING_LOOKBACK_HOURS = 6
