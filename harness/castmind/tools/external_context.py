"""Optional, injected external context providers; no built-in network access."""
from castmind.history_tools import PAGE_CHAR_LIMIT
from castmind.schema_codec import canonical, require, validate
from castmind.contract import frozen_tool_schemas

SOURCES = ('news', 'weather', 'policy', 'operations', 'all')


class ExternalContextRegistry:
    def __init__(self):
        self._providers = {}

    def register(self, source, provider_fn):
        require(source in SOURCES, 'unknown external context source')
        require(callable(provider_fn), 'external context provider must be callable')
        self._providers[source] = provider_fn

    def query(self, source, query, time_range=None, location_or_entity=None):
        require(source in SOURCES, 'unknown external context source')
        provider = self._providers.get(source)
        if provider is None:
            return dict(status='empty', source=source, query=query, items=[],
                        note='No external context provider configured for this source.')
        items = provider(query, time_range=time_range, location_or_entity=location_or_entity)
        require(isinstance(items, list) and all(isinstance(item, dict) for item in items),
                'external context provider must return a list of dictionaries')
        return dict(status='ok' if items else 'empty', source=source, query=query,
                    items=items, note='Provider results.' if items else 'No matching external context.')


def make_fetch_external_context_tool(registry=None):
    schema = frozen_tool_schemas(['fetch_external_context'])[0]['function']['parameters']
    registry = registry or ExternalContextRegistry()

    def fetch_external_context(args):
        validate(args, schema)
        result = registry.query(**args)
        items = []
        out = dict(result, items=items)
        for item in result['items'][:48]:
            # Keep complete JSON records; omit oversized records rather than corrupting them.
            items.append(item)
            if len(canonical(out)) > PAGE_CHAR_LIMIT:
                items.pop()
        if len(items) < len(result['items']):
            out['note'] = 'Provider results truncated to the page limit.'
            while items and len(canonical(out)) > PAGE_CHAR_LIMIT:
                items.pop()
        out['status'] = 'ok' if items else 'empty'
        require(len(canonical(out)) <= PAGE_CHAR_LIMIT, 'external context metadata exceeds page limit')
        return out

    return fetch_external_context
