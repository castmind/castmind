"""Read-only recovery hints for three known argument mistakes; never repair or execute calls."""
import copy

from castmind.schema_codec import from_native, from_xml
from .contract import MAX_READ_POINTS, MAX_CONTEXT_IDS


def argument_error_hint(error, message, specs, *, wire_mode, max_calls, valid_context_ids):
    if not isinstance(message, dict) or not (
        error in ('schema_numeric_range', 'schema_length')
        or error.startswith('valid context id required')
    ):
        return None

    # Decode only for diagnosis AFTER the original strict parser/dispatcher rejected
    # the turn. These temporary schemas are never sent to the model or executed.
    diagnostic_specs = copy.deepcopy(specs)
    for spec in diagnostic_specs:
        fn = spec['function']
        if fn['name'] in ('read_history', 'read_context'):
            fn['parameters']['properties']['count'].pop('maximum', None)
        if fn['name'] == 'read_context':
            fn['parameters']['properties']['ids'].pop('maxItems', None)
    try:
        if wire_mode == 'native':
            calls = from_native(message.get('tool_calls'), diagnostic_specs,
                                max_calls=max_calls, exclusive=('commit_forecast',))
        elif wire_mode == 'xml':
            _, calls = from_xml(message.get('content'), diagnostic_specs,
                                max_calls=max_calls, exclusive=('commit_forecast',))
        else:
            return None
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return None

    for call in calls:
        name, args = call['name'], call['arguments']
        count = args.get('count')
        if error == 'schema_numeric_range' and name in ('read_history', 'read_context'):
            if type(count) is int and count > MAX_READ_POINTS:
                return (f'{name}.count={count} exceeds the maximum {MAX_READ_POINTS} per call. '
                        f'Retry with count<={MAX_READ_POINTS}; read further pages using the returned cursor '
                        '(read_history: window="range", start=next_start). Do not guess the next offset. '
                        'The whole turn was rejected; resend needed calls.')
        if error == 'schema_length' and name == 'read_context' and len(args['ids']) > MAX_CONTEXT_IDS:
            return (f'read_context.ids contains {len(args["ids"])} IDs; at most {MAX_CONTEXT_IDS} are allowed per call. '
                    'This limits the number of IDs, not their values. Split the list into '
                    f'groups of at most {MAX_CONTEXT_IDS}, keeping the other arguments; respect calls/turn. '
                    'The whole turn was rejected; resend needed calls.')
        if error.startswith('valid context id required') and name == 'analyze_context':
            if args['mode'] != 'screen' and 'id' not in args and 'ids' in args:
                ids = args['ids']
                if all(cid in valid_context_ids for cid in ids):
                    return (f'analyze_context mode="{args["mode"]}" requires singular id, not ids. '
                            f'These IDs exist. Example: {{"mode":"{args["mode"]}","id":{ids[0]}}}; '
                            'keep other arguments. For multiple IDs use separate calls. '
                            'Plural ids is for mode="screen". '
                            'The whole turn was rejected; resend needed calls.')
    return None
