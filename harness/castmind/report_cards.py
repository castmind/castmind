"""Non-point context. Keep the report's own dates separate from the forecast grid."""
from datetime import timezone
from castmind.context_tools import axis_epoch
from castmind.history_tools import parse_instant
from castmind.schema_codec import require


def is_report(item):
    raw = item['value']
    return (item['kind'] == 'text' and item['visibility'] == 'history_only'
            and isinstance(raw, dict) and isinstance(raw.get('fact'), str))


def validate_report(task, item):
    def instant(t):
        if task['axis']['kind'] == 'index':
            return axis_epoch(t, 'index')
        date = parse_instant(t)
        if date is None:
            return None
        if date.tzinfo is None:
            date = date.replace(tzinfo=timezone.utc)
        return date.timestamp()

    raw = item['value']
    origin = task.get('origin_time')
    if origin is None:
        origin = task['axis'].get('origin_time', task['axis']['forecast'][0])
    cutoff = instant(origin)
    available = instant(item.get('available_at'))
    require(cutoff is not None and available is not None and available <= cutoff,
            'missing_or_future_report_availability')
    if 'start' in raw or 'end' in raw:
        start, end = instant(raw.get('start')), instant(raw.get('end'))
        require(start is not None and end is not None and start <= end <= cutoff,
                'invalid_or_future_report_interval')


def report_card(item, cid, start, size, *, aligned):
    raw = item['value']
    text = raw['fact']
    require(0 <= start < len(text) or start == len(text) == 0, 'invalid_report_offset')
    chunk = text[start:start+size]
    end = start + len(chunk)
    label = '### Historical report' if aligned else '### Context'
    # Indent the original text so that even Markdown rows or headings stay inside the quote.
    quoted = '    ' + chunk.replace('\n', '\n    ')
    more = (f'Continue read_context ids=[{cid}] start={end} without window or align_with_candidate.'
            if end < len(text) else '')
    source_row = str(raw.get('source_row'))[:48].replace('\n', ' ').replace('\r', ' ')
    name = item['name'][:64].replace('\n', ' ').replace('\r', ' ')
    return (f"{label} [{cid}] {name} (history_only)\n"
            f"period={raw.get('start')}..{raw.get('end')} | available_at={item['available_at']} | "
            f"source_row={source_row} | chars={start}..{end} | "
            f"next_start={end if more else None} {more}\n\n{quoted}")
