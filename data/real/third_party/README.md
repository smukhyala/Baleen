# Third-party real observations of Krillion's autocorrect

`observations_v1.csv` holds typed strings and what the real game did with them, as reported by
other people. None of it was collected by this project, and none of it is test data for the
frozen real-game test (`docs/realgame_frozen_v1.md`).

It is used only to check matcher hypotheses (`scripts/third_party_consistency.py`).

## Columns

- `target_surface`: a list member that the typed string was aimed at. It decides whether a
  hypothesis would have accepted the string.
- `target_basis`: how sure we are that the target is on the prompt's list.
  - `shown`: the game showed it for this guess.
  - `observed_same_prompt`: the game showed it for another guess on the same prompt.
  - `stated`: the source says it is on the list.
  - `assumed`: the obvious answer, for example Ottawa for "capital city". The source's probe was
    clearly aimed at it.
  - `alias_inferred`: an alias the source inferred.
- `use`:
  - `rejection_test`: the game rejected the string while the target is on the list. Any
    hypothesis that would accept the string against the target alone is contradicted.
  - `acceptance_check`: the game showed the target. A hypothesis that cannot reach it is
    contradicted unless an unknown alias closes the gap.
  - `context`: no usable target.

The prompts are worded as the sources reported them, not as the game shows them. The sources are
third parties, and the game may have changed since their dates. The creator said on the FAQ page
that they "try to catch and prevent these weird matches".
