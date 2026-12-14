"""The result tables as a spreadsheet (Table XIV, "Results tables"), from the submission's logs (standard library only).

    python3 tools/results_xlsx.py [--logs ../logs] [--out reports/results.xlsx]      # from the code folder

Sheets:
  CALVIN, Isaac Lab   per task (50 scenes per set): with a static obstacle, success % and contact % ; with the moving
                      ball, success % and robot-hit % ; for the policy alone, PACS, HACS+cuRobo and HACS+HERMES; a row
                      over all tasks, and the exact McNemar p of HACS+HERMES against HACS+cuRobo success (paired by scene)
  Real FR3            the Table V trial runs per task, every episode: the policy alone and HACS+HERMES; episodes,
                      successes and hits (both labelled by the operator)
Definitions (as in docs/11_results_and_logs.md): success = "success" true; contact / hit = "obstacle_moving" > 0
(simulation). On the robot success and hits are labelled by the operator, by hand; in the episode files a success is
"ended": "success" and a hit is "min_clearance_m" < 0.
Simulation rows: <logs>/sim/<method>/<benchmark>/<benchmark>_<task>[_moving]_<method>.jsonl; real episodes:
<logs>/real/<method>/<run>/episode_<k>.json with the run's meta.json.
"""
import argparse
import collections
import glob
import json
import os
import zipfile
from math import comb
from pathlib import Path
from xml.sax.saxutils import escape

CODE = Path(__file__).resolve().parents[1]
METHODS = ('policy_only', 'pacs', 'hacs_curobo', 'hacs_hermes')
NAMES = {'policy_only': 'Policy alone', 'pacs': 'PACS', 'hacs_curobo': 'HACS+cuRobo', 'hacs_hermes': 'HACS+HERMES'}
BENCHMARKS = {
    'calvin': ('CALVIN', [
        ('turn_off_lightbulb', 'Turn off light bulb'), ('turn_on_lightbulb', 'Turn on light bulb'),
        ('turn_off_led', 'Turn off LED'), ('turn_on_led', 'Turn on LED'), ('unstack_block', 'Unstack block'),
        ('place_in_drawer', 'Place in drawer'), ('lift_red_block_table', 'Lift red block (table)'),
        ('lift_red_block_slider', 'Lift red block (slider)'), ('lift_pink_block_slider', 'Lift pink block (slider)')]),
    'isaac': ('Isaac Lab', [
        ('can_tray', 'Soup can -> tray'), ('beaker_bowl', 'Beaker -> bowl'), ('truck_crate', 'Toy truck -> crate'),
        ('cube_bowl', 'Red cube -> bowl'), ('stack_two', 'Stack two cubes'), ('open_drawer', 'Open the drawer'),
        ('close_drawer', 'Close the drawer'), ('stove_on', 'Turn on the stove')]),
}


def mcnemar(b, c):
    """Exact two-sided McNemar p from the discordant pairs b and c."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def sim_rows(logs, method, bench, task, moving):
    path = logs / 'sim' / method / bench / f"{bench}_{task}{'_moving' if moving else ''}_{method}.jsonl"
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sim_sheet(logs, bench):
    title, tasks = BENCHMARKS[bench]
    head = ['Task', 'Scenes'] + [f'{s} {NAMES[m]} {q} %' for s, q2 in (('Static', 'contact'), ('Moving', 'hit'))
                                 for m in METHODS for q in ('success', q2)] + ['p static', 'p moving']
    out = [head]
    tot = {(mv, m): [0, 0, 0] for mv in (False, True) for m in METHODS}
    disc = {mv: [0, 0] for mv in (False, True)}
    for task, name in tasks:
        row, n_scenes, ps = [name, None], None, []
        for mv in (False, True):
            got = {m: sim_rows(logs, m, bench, task, mv) for m in METHODS}
            for m in METHODS:
                R = got[m]
                s, c = sum(bool(r['success']) for r in R), sum((r.get('obstacle_moving') or 0) > 0 for r in R)
                row += [100 * s / len(R), 100 * c / len(R)]
                t = tot[(mv, m)]
                t[0] += s; t[1] += c; t[2] += len(R)
                n_scenes = len(R)
            cu = {(r['k'], r['seed']): bool(r['success']) for r in got['hacs_curobo']}
            he = {(r['k'], r['seed']): bool(r['success']) for r in got['hacs_hermes']}
            b = sum(he[k] and not cu[k] for k in he if k in cu)
            c = sum(cu[k] and not he[k] for k in he if k in cu)
            disc[mv][0] += b; disc[mv][1] += c
            ps.append(mcnemar(b, c))
        row[1] = n_scenes
        out.append(row + ps)
    last = ['All tasks', tot[(False, 'hacs_hermes')][2]]
    for mv in (False, True):
        for m in METHODS:
            s, c, n = tot[(mv, m)]
            last += [100 * s / n, 100 * c / n]
    out.append(last + [mcnemar(*disc[False]), mcnemar(*disc[True])])
    return title, out


def trial_episodes(logs, method):
    """{task: [episode, ...]} of the Table V trial runs (their meta.json names "trained_checkpoint"), in the order they
    ran; one folder level (<run>/episode_<k>.json)."""
    out = collections.defaultdict(list)
    files = glob.glob(str(logs / 'real' / method / '*' / 'episode_*.json'))
    files.sort(key=lambda p: (os.path.basename(os.path.dirname(p)), int(p.rsplit('_', 1)[1][:-5])))
    for path in files:
        with open(os.path.join(os.path.dirname(path), 'meta.json')) as f:
            meta = json.load(f)
        if 'trained_checkpoint' not in meta:
            continue
        with open(path) as f:
            out[meta['task'][len('real_'):]].append(json.load(f))
    return out


def real_sheet(logs):
    alone, hacs = trial_episodes(logs, 'policy_only'), trial_episodes(logs, 'hacs_hermes')

    def score(eps):
        hit = [e.get('min_clearance_m') is not None and e['min_clearance_m'] < 0 for e in eps]
        ok = [e.get('ended') == 'success' for e in eps]
        return [len(eps), sum(ok), sum(hit)]

    out = [['Task', 'Policy alone episodes', 'Policy alone successes', 'Policy alone hits',
            'HACS+HERMES episodes', 'HACS+HERMES successes', 'HACS+HERMES hits']]
    tot = [0] * 6
    for task in sorted(set(alone) | set(hacs)):
        row = score(alone[task]) + score(hacs[task])
        out.append([task] + row)
        tot = [x + y for x, y in zip(tot, row)]
    out.append(['All tasks'] + tot)
    return 'Real FR3', out


# ---- a minimal .xlsx writer (Office Open XML) ---------------------------------------------------------------------------
def _col(i):
    s = ''
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _sheet_xml(rows):
    """Row 1 and column A in bold; columns headed 'p ...' as 0.0000, other fractional numbers as 0.0."""
    p_cols = {c for c, h in enumerate(rows[0]) if h.startswith('p ')}
    lines = []
    for r, row in enumerate(rows, 1):
        cells = []
        for c, v in enumerate(row):
            ref = f'{_col(c)}{r}'
            if v is None:
                continue
            if isinstance(v, str):
                style = ' s="1"' if r == 1 or c == 0 else ''
                cells.append(f'<c r="{ref}" t="inlineStr"{style}><is><t>{escape(v)}</t></is></c>')
            else:
                style = (' s="3"' if c in p_cols else ' s="2"') if isinstance(v, float) else ''
                cells.append(f'<c r="{ref}"{style}><v>{v}</v></c>')
        lines.append(f'<row r="{r}">{"".join(cells)}</row>')
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" state="frozen"/></sheetView></sheetViews>'
            '<cols><col min="1" max="1" width="26" customWidth="1"/></cols>'
            f'<sheetData>{"".join(lines)}</sheetData></worksheet>')


def write_xlsx(path, sheets):
    ns = 'http://schemas.openxmlformats.org/'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('[Content_Types].xml', (
            f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="{ns}package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
            + ''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
                      for i in range(1, len(sheets) + 1)) + '</Types>'))
        z.writestr('_rels/.rels', (
            f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{ns}package/2006/relationships">'
            f'<Relationship Id="rId1" Type="{ns}officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>'))
        z.writestr('xl/workbook.xml', (
            f'<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="{ns}spreadsheetml/2006/main" '
            f'xmlns:r="{ns}officeDocument/2006/relationships"><sheets>'
            + ''.join(f'<sheet name="{escape(t)}" sheetId="{i}" r:id="rId{i}"/>' for i, (t, _) in enumerate(sheets, 1))
            + '</sheets></workbook>'))
        z.writestr('xl/_rels/workbook.xml.rels', (
            f'<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="{ns}package/2006/relationships">'
            + ''.join(f'<Relationship Id="rId{i}" Type="{ns}officeDocument/2006/relationships/worksheet" '
                      f'Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(sheets) + 1))
            + f'<Relationship Id="rId{len(sheets) + 1}" Type="{ns}officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            '</Relationships>'))
        z.writestr('xl/styles.xml', (
            f'<?xml version="1.0" encoding="UTF-8"?><styleSheet xmlns="{ns}spreadsheetml/2006/main">'
            '<numFmts count="2"><numFmt numFmtId="164" formatCode="0.0"/><numFmt numFmtId="165" formatCode="0.0000"/></numFmts>'
            '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
            '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
            '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
            '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
            '<cellXfs count="4"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
            '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
            '<xf numFmtId="164" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>'
            '<xf numFmtId="165" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/></cellXfs>'
            '</styleSheet>'))
        for i, (_, rows) in enumerate(sheets, 1):
            z.writestr(f'xl/worksheets/sheet{i}.xml', _sheet_xml(rows))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--logs', type=Path, default=CODE.parent / 'logs', help='the logs folder (default: ../logs)')
    a.add_argument('--out', type=Path, default=CODE / 'reports' / 'results.xlsx')
    args = a.parse_args()
    sheets = [sim_sheet(args.logs, b) for b in BENCHMARKS] + [real_sheet(args.logs)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_xlsx(args.out, sheets)
    for title, rows in sheets:
        print(f'{title}: {len(rows) - 2} tasks; all tasks: {rows[-1][1:]}')
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
