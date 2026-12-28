"""Validated, bounded adapters for the shared history and context readers."""
from castmind import context_tools
from castmind import history_tools
from castmind.schema_codec import canonical, require, validate
from castmind.contract import frozen_tool_schemas, MAX_READ_POINTS, MAX_CONTEXT_IDS
from castmind.report_cards import is_report, report_card, validate_report

PAGE_CHAR_LIMIT = history_tools.PAGE_CHAR_LIMIT


def make_read_history_tool(task):
    schema = frozen_tool_schemas(['read_history'])[0]['function']['parameters']

    def read_history(args):
        validate(args, schema)
        page = history_tools.read_history(task, args, max_points=MAX_READ_POINTS)
        # The shared reader formats labels; v7 retains the delivered timestamps exactly.
        for point in page['points']:
            point['timestamp'] = task['axis']['history'][point['index']]
        while len(canonical(page)) > PAGE_CHAR_LIMIT and len(page['points']) > 1:
            page['next_start'] = page['points'].pop()['index']
        require(len(canonical(page)) <= PAGE_CHAR_LIMIT, 'history point exceeds page limit')
        return page

    return read_history


def make_read_context_tool(task, workbench, *, report_cards=True):
    schema = frozen_tool_schemas(['read_context'])[0]['function']['parameters']

    def compact(value, limit=160):
        if value is None:
            return '—'
        if isinstance(value, float):
            return format(value, '.4g')
        if isinstance(value, list):
            value = '[' + ','.join(compact(v, limit) for v in value) + ']'
        elif isinstance(value, dict):
            value = ', '.join(f'{k}={compact(v, limit)}' for k, v in value.items())
        text = str(value).replace('\n', ' ').replace('\r', ' ').replace('|', '\u00a6')
        return text if len(text) <= limit else text[:limit - 1] + '…'

    def bounded_markdown(build, count):
        snippet = 160
        while True:
            md = build(count, snippet)
            if len(md) <= PAGE_CHAR_LIMIT:
                return md
            if count > 1:
                count = max(1, count // 2)
            else:
                require(snippet > 8, 'context_headers_exceed_page_limit')
                snippet = max(8, snippet // 2)

    def read_context(args):
        validate(args, schema)
        ids = args['ids']
        valid_ids = list(range(len(task['contexts'])))
        require(len(set(ids)) == len(ids) and all(0 <= i < len(task['contexts']) for i in ids),
                f'choose 1 to {MAX_CONTEXT_IDS} distinct catalog IDs (valid ids: {valid_ids})')
        maximum = args.get('count', 32)
        reports = {cid for cid in ids if report_cards and is_report(task['contexts'][cid])}
        descriptions = {cid for cid in ids if report_cards
                        and task['contexts'][cid]['kind'] == 'text'
                        and task['contexts'][cid]['visibility'] == 'static'
                        and isinstance(task['contexts'][cid]['value'], dict)
                        and set(task['contexts'][cid]['value']) == {'target_description'}}
        for cid in reports:
            validate_report(task, task['contexts'][cid])
        if 'align_with_candidate' not in args:
            def build(count, snippet):
                sections = []
                options = {k: v for k, v in args.items() if k != 'ids'}
                for cid in ids:
                    item = task['contexts'][cid]
                    if cid in reports:
                        # An axis offset must never cut characters from a dated report.
                        offset = args.get('start', 0) if 'window' not in args else 0
                        sections.append(report_card(item, cid, offset,
                                                    snippet * count, aligned=False))
                        continue
                    page = context_tools.read_context(task, dict(options, id=cid, count=count),
                                                      max_points=MAX_READ_POINTS)
                    offset = page.get('start', 0)
                    if isinstance(page.get('value'), str):
                        body = page['value'][:count * snippet]
                        end = offset + len(body)
                        shown = len(body)
                        total = page.get('total', end)
                    elif 'records' in page or 'values' in page:
                        records = page.get('records', page.get('values', []))[:count]
                        times = page.get('timestamps', [])
                        lines = []
                        for i, record in enumerate(records):
                            ts = times[i] if i < len(times) else offset + i
                            if isinstance(record, dict):
                                ts = record.get('timestamp', ts)
                                record = {k: v for k, v in record.items() if k != 'timestamp'}
                            lines.append(f'- [{compact(ts, snippet)}] {compact(record, snippet)}')
                        body = '\n'.join(lines)
                        shown = len(records)
                        end = offset + shown
                        total = page.get('total', end)
                    else:
                        raw_val = page.get('value', page)
                        body = compact(raw_val, max(snippet * 4, count * snippet))
                        shown = 1
                        end = offset + 1
                        total = page.get('total', end)
                    next_start = end if end < total else None
                    header = (f"### Context [{cid}] {compact(item['name'], 80)} "
                              f"({compact(item['kind'], 40)}, {compact(item['visibility'], 40)}, "
                              f"unit={compact(item['unit'], 40)})")
                    sections.append(f"{header}\nwindow={page.get('window', args.get('window', 'forecast'))} | "
                                    f"shown={shown} | next_start={next_start}\n\n{body}")
                return '\n\n'.join(sections)
            return bounded_markdown(build, maximum)

        cand = workbench.get(args['align_with_candidate'])
        c0 = workbench.get('C0')
        window = args.get('window', 'forecast')
        cycle = history_tools.same_cycle_baseline(task)
        nh = len(task['axis']['history'])
        axis = (task['axis']['history'] + task['axis']['forecast'] if window == 'all'
                else task['axis'][window])
        start = args.get('start', max(0, len(axis) - 32) if window == 'history' else 0)
        require(0 <= start < len(axis), 'start outside selected context window')
        maximum = min(maximum, len(axis) - start)
        if window == 'all':
            # Align each segment separately to preserve future visibility restrictions.
            columns, data = [], []
            for cid in ids:
                item = task['contexts'][cid]
                past, future = [context_tools.align_context_to_window(task, item, w)
                                for w in ('history', 'forecast')]
                columns.append(dict(id=cid, name=item['name'], kind=item['kind'],
                                    visibility=item['visibility'], unit=item['unit']))
                data.append(past['values'] + future['values'])

        def build(count, snippet):
            if window == 'all':
                end = start + count
                page = dict(window=window, start=start, total=len(axis),
                            next_start=end if end < len(axis) else None,
                            timestamps=axis[start:end], columns=columns,
                            values=[[col[i] for col in data] for i in range(start, end)])
            else:
                page = context_tools.inspect_context_support(
                    task, dict(ids=ids, window=window, start=start, count=count), cand.values,
                    max_points=MAX_READ_POINTS, max_ids=MAX_CONTEXT_IDS)
                page.pop('y0', None)
            end = page['next_start'] if page['next_start'] is not None else page['total']
            page['timestamps'] = axis[start:end]
            page['candidate_id'] = args['align_with_candidate']
            if window in ('forecast', 'all'):
                indices = [i if window == 'forecast' else i - nh for i in range(start, end)]
                def sliced(values):
                    return [values[i] if i >= 0 else None for i in indices]
                page['candidate_values'] = sliced(cand.values)
                if c0.quantiles is not None:
                    page['c0_q10'] = sliced(c0.quantiles['q10'])
                    page['c0_q90'] = sliced(c0.quantiles['q90'])
                weekly = cycle.get('weekly_slot_per_step')
                if weekly is None and cycle['mode'] == 'same_weekday':
                    weekly = cycle['per_forecast_step']
                if weekly:
                    counts = [slot['count'] for slot in weekly if slot is not None]
                    baseline = page.setdefault('hist_same_cycle_baseline', {})
                    baseline.update(weekly_slot_medians=sliced([s['median'] if s else None for s in weekly]),
                                    min_bucket_count=min(counts) if counts else 0,
                                    single_day_snapshot=bool(counts) and min(counts) == 1)
            baseline = page.get('hist_same_cycle_baseline', {})
            header = (f"### Context Alignment vs {cand.candidate_id} "
                      f"(window={window}, steps {start}..{end - 1}/{page['total']})")
            note = ('\nWeekly baseline reliability: single_day_snapshot=True; '
                    'weekly medians have only one observation per slot.'
                    if baseline.get('single_day_snapshot') else '')
            headings = ['step', 'timestamp', cand.candidate_id]
            if window != 'history':
                headings += ['C0[q10,q90]', 'weekly_med']
            visible = [j for j, col in enumerate(page['columns'])
                       if col['id'] not in reports and col['id'] not in descriptions]
            headings += [f"[{ids[j]}] {compact(page['columns'][j]['name'], 40)}" for j in visible]
            lines = [header + note,
                     f"next_start={page['next_start']}",
                     '| ' + ' | '.join(headings) + ' |',
                     '| ' + ' | '.join(['---'] * len(headings)) + ' |']
            for j, i in enumerate(range(start, end)):
                value = None if window == 'history' else page['candidate_values'][j]
                row = [i, page['timestamps'][j], value]
                if window != 'history':
                    row += [[page.get('c0_q10', [None] * (end - start))[j],
                             page.get('c0_q90', [None] * (end - start))[j]],
                            baseline.get('weekly_slot_medians', [None] * (end - start))[j]]
                row += [page['values'][j][k] for k in visible]
                lines.append('| ' + ' | '.join(compact(v, snippet) for v in row) + ' |')
            for cid in ids:
                if cid in descriptions:
                    description = task['contexts'][cid]['value']['target_description']
                    lines.append(f'\n[{cid}] Target description (static): {compact(description, snippet * 4)}')
            if reports:
                lines.append('\nReports available at origin (background only, not future observations).')
                for cid in ids:
                    if cid in reports:
                        lines.append(report_card(task['contexts'][cid], cid, 0,
                                                 snippet * (16 if snippet > 8 else 2), aligned=True))
            return '\n'.join(lines)

        return bounded_markdown(build, maximum)

    return read_context
