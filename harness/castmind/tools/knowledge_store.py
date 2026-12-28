"""Externally imported knowledge, independent of SI case distillation."""
import copy
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from castmind.history_tools import PAGE_CHAR_LIMIT
from castmind.schema_codec import canonical, require, validate
from castmind.contract import frozen_tool_schemas


@dataclass
class KnowledgeDocument:
    doc_id: str
    title: str
    content: str
    domain: str = 'general'
    tags: list[str] = field(default_factory=list)
    source: str = 'imported'
    metadata: dict = field(default_factory=dict)
    dataset: str = ''
    scope: str = 'domain'


def _tokens(text):
    return re.findall(r'\w+', text.casefold())


class ExternalKnowledgeStore:
    def __init__(self, scorer_fn=None):
        require(scorer_fn is None or callable(scorer_fn), 'scorer must be callable')
        self._docs = {}
        self._scorer_fn = scorer_fn

    @property
    def documents(self):
        return copy.deepcopy(list(self._docs.values()))

    def add_document(self, doc):
        if isinstance(doc, dict):
            doc = KnowledgeDocument(**doc)
        require(isinstance(doc, KnowledgeDocument), 'expected knowledge document')
        for name in ('doc_id', 'title', 'content'):
            value = getattr(doc, name)
            require(isinstance(value, str) and bool(value.strip()), f'non-empty {name} required')
        require(isinstance(doc.domain, str) and isinstance(doc.source, str), 'invalid document provenance')
        require(isinstance(doc.tags, list) and all(isinstance(tag, str) for tag in doc.tags),
                'tags must be strings')
        require(doc.scope in ('universal', 'domain', 'dataset'), 'invalid document scope')
        require(isinstance(doc.dataset, str), 'dataset must be a string')
        require(isinstance(doc.metadata, dict), 'metadata must be a dictionary')
        self._docs[doc.doc_id] = copy.deepcopy(doc)

    def export_slice(self, *, scopes=None, domains=None, datasets=None):
        store = ExternalKnowledgeStore(self._scorer_fn)
        for doc in self._docs.values():
            if ((scopes is None or doc.scope in scopes)
                    and (domains is None or doc.domain in domains)
                    and (datasets is None or doc.dataset in datasets)):
                store.add_document(doc)
        return store

    def mount(self, other_store):
        docs = other_store.documents
        for doc in docs:
            self.add_document(doc)
        return len(docs)

    def import_jsonl(self, path):
        with Path(path).open(encoding='utf-8') as stream:
            for line in stream:
                if line.strip():
                    self.add_document(json.loads(line))

    def import_markdown_dir(self, dir_path, domain='general'):
        root = Path(dir_path)
        require(root.is_dir(), 'markdown directory does not exist')
        for path in sorted(root.rglob('*.md')):
            title, parent = path.stem, ''
            lines, section, fence = [], 0, None

            def flush():
                nonlocal section
                content = '\n'.join(lines).strip()
                if content:
                    section += 1
                    self.add_document(KnowledgeDocument(
                        doc_id=f'{path.relative_to(root).as_posix()}#{section}',
                        title=title, content=content, domain=domain,
                        source=str(path), metadata={'section': section}))
                lines.clear()

            for line in path.read_text(encoding='utf-8').splitlines():
                marker = re.match(r'^\s{0,3}(`{3,}|~{3,})', line)
                if marker:
                    run = marker.group(1)
                    if fence is None:
                        fence = run
                    elif run[0] == fence[0] and len(run) >= len(fence) and not line[marker.end():].strip():
                        fence = None
                    lines.append(line)
                    continue
                heading = None if fence else re.match(r'^\s{0,3}(#{1,2})(?:\s+|$)(.*)$', line)
                if heading:
                    flush()
                    label = re.sub(r'\s+#+\s*$', '', heading.group(2)).strip() or path.stem
                    if len(heading.group(1)) == 1:
                        parent = label
                        title = label
                    else:
                        title = f'{parent} / {label}' if parent else label
                else:
                    lines.append(line)
            flush()

    def query(self, query, *, domain_hint=None, dataset_hint=None, top_k=3):
        require(isinstance(query, str), 'query must be a string')
        require(domain_hint is None or isinstance(domain_hint, str), 'domain_hint must be a string')
        require(dataset_hint is None or isinstance(dataset_hint, str), 'dataset_hint must be a string')
        require(type(top_k) is int and top_k > 0, 'top_k must be positive')
        empty = dict(status='empty', passages=[], total_docs=len(self._docs),
                     note='No relevant externally imported knowledge found.')
        terms = set(_tokens(query))
        if not terms or not self._docs:
            return empty
        docs = list(self._docs.values())
        counts = [Counter(_tokens(' '.join([doc.title, *doc.tags, doc.content]))) for doc in docs]
        average = sum(sum(count.values()) for count in counts) / len(docs)
        frequencies = {term: sum(term in count for count in counts) for term in terms}
        ranked = []
        for doc, count in zip(docs, counts):
            if doc.scope == 'dataset' and dataset_hint is not None and doc.dataset != dataset_hint:
                continue
            if self._scorer_fn is not None:
                score = float(self._scorer_fn(query, copy.deepcopy(doc), domain_hint))
            else:
                score = 0.0
                length = sum(count.values())
                for term in terms:
                    tf = count[term]
                    if tf:
                        idf = math.log(1 + (len(docs) - frequencies[term] + .5) / (frequencies[term] + .5))
                        score += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * length / average))
                if domain_hint and domain_hint.casefold() in {doc.domain.casefold(), *(tag.casefold() for tag in doc.tags)}:
                    score *= 1.15
            if dataset_hint and doc.dataset == dataset_hint:
                score *= 1.25
            if math.isfinite(score) and score > 0:
                ranked.append((score, doc))
        if not ranked:
            return empty
        ranked.sort(key=lambda pair: pair[0], reverse=True)
        result = dict(status='ok', passages=[], total_docs=len(self._docs))
        for score, doc in ranked[:top_k]:
            passage = dict(doc_id=doc.doc_id, title=doc.title, domain=doc.domain,
                           source=doc.source, relevance=score, snippet='')
            result['passages'].append(passage)
            if len(canonical(result)) > PAGE_CHAR_LIMIT:
                result['passages'].pop()
                continue
            # Binary search measures escaped JSON characters, including Unicode and quotes.
            low, high = 0, len(doc.content)
            while low < high:
                mid = (low + high + 1) // 2
                passage['snippet'] = doc.content[:mid]
                if len(canonical(result)) <= PAGE_CHAR_LIMIT:
                    low = mid
                else:
                    high = mid - 1
            passage['snippet'] = doc.content[:low]
        return result if result['passages'] else empty


def make_query_knowledge_tool(store=None):
    schema = frozen_tool_schemas(['query_knowledge'])[0]['function']['parameters']
    store = store or ExternalKnowledgeStore()

    def query_knowledge(args):
        validate(args, schema)
        return store.query(args['query'], domain_hint=args.get('domain_hint'),
                           top_k=args.get('top_k', 3))

    return query_knowledge
