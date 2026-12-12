"""Copy the figures cited by aux/note.tex into aux/figures/.

Every \\includegraphics{figures/<path>} in the note is a copy of ../figures/<path>
(the analysis output folder of the code).  Missing copies are always created;
existing copies are overwritten only with --update, so the note keeps the
figures its text was written for until it is deliberately refreshed.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

NOTE_DIR = Path(__file__).resolve().parent
AUX = NOTE_DIR / 'aux'
SOURCE = NOTE_DIR.parent / 'figures'


def cited_figures(tex):
    pattern = re.compile(r'\\includegraphics(?:\[[^\]]*\])?\{(figures/[^}]+)\}')
    return sorted(set(pattern.findall(tex.read_text())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', action='store_true', help='overwrite existing copies')
    args = parser.parse_args()

    missing = []
    copied = 0
    for relative in cited_figures(AUX / 'note.tex'):
        target = AUX / relative
        source = SOURCE / Path(relative).relative_to('figures')
        if target.exists() and not args.update:
            continue
        if not source.exists():
            if not target.exists():
                missing.append(relative)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1
    print('collect_figures: copied %d figure(s) into aux/figures' % copied)
    if missing:
        print('collect_figures: missing sources for\n  ' + '\n  '.join(missing), file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
