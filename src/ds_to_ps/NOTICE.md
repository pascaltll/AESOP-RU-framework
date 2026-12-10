# Third-party code

The contents of this directory (`constituency_tree_builder/`, `dependency_parsing.py`,
`morph_analyzer.py`, `main.py`, `test_algorithm.py`, `resources/`) are taken from
**constituency-from-dependency** by Anatoliy Poletaev, Ilya Paramonov and Elena Boychuk:
https://github.com/yarfruct/constituency-from-dependency

That project is published under the **GNU GPL v3.0**. See its repository for the license text.
Source files keep their original copyright headers.

## Changes made in this repository

- `constituency_tree_builder/lists.py`: `resources/verbal-nouns.txt` is now resolved relative to
  the module instead of the current working directory, so the converter can be imported from
  any folder.
- `morph_analyzer.py`: imports `pymorphy3` instead of `pymorphy2` (pymorphy2 does not run on Python 3.11+).
