"""Offline A-Mem reasoning cards, empirical prior profiles, and citation feedback."""
import hashlib
import json
from statistics import fmean, median
from typing import Sequence

from castmind.si.amem_case_memory import TriViewCaseMemory, _event
from castmind.si.living_wiki import BlindSpotEntry, LivingWikiStore
from castmind.si.quality_ledger import QualityLedger
from castmind.tools.si_experience import ExperienceCard, SIExperienceStore, TemporalCaseStore, _finite


_GENERIC = {'general', 'has_background_text', 'unmodeled_event', 'covariate_only'}
_STRUCTURAL = {'known_context', 'context_summary', 'previews', 'true', 'false', 'null',
               'name', 'kind', 'brief', 'summary', 'preview', 'value', 'static', 'text',
               'c0', 'context', 'dataset', 'domain', 'entity', 'regime', 'slope', 'width',
               'trend', 'volatility', 'flatness', 'tags', 'unknown', 'covariate', 'event',
               'background', 'series', 'window', 'values', 'timestamps', 'available',
               'visibility', 'known', 'future', 'history', 'forecast',
               'has_unmodeled_context', 'the', 'a', 'an', 'and', 'of', 'in', 'is'}


def _independent(notes):
    events = {}
    for note in sorted(notes, key=lambda n: (n.target_end_epoch, n.case_id)):
        events.setdefault(_event(note), note)
    return list(events.values())


def _terms(note, cutoff):
    return {term for term in note.base_keywords + note.active_semantic_state(cutoff)[1]
            if term not in _GENERIC | _STRUCTURAL and any(c.isalpha() for c in term)}


def _card_id(aspect, *parts):
    digest = hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()[:16]
    return f'amem:{aspect}:{digest}'


def _direction(value):
    return 'underpredict' if value >= .02 else 'overpredict' if value <= -.02 else 'neutral'


def distill_amem_reasoning_experience(
        amem_memory: TriViewCaseMemory, case_store: TemporalCaseStore,
        experience_store: SIExperienceStore, quality_ledger: QualityLedger, *,
        batch_mature_epoch: float | None = None, text_embed_fn=None, llm_tagger_fn=None,
        min_cluster_events: int = 3, min_consistency_rate: float = .72,
        min_unmodeled_fraction: float = 0.25) -> dict:
    """Publish dataset-scoped evidence from independent, non-retired mature events.

    Without a batch epoch, all attached notes are assumed already mature. Generic
    context labels alone never become context-effect triggers.
    """
    if (not isinstance(min_cluster_events, int) or isinstance(min_cluster_events, bool)
            or min_cluster_events < 1 or not _finite(min_consistency_rate)
            or not 0 <= min_consistency_rate <= 1
            or not _finite(min_unmodeled_fraction) or not 0 <= min_unmodeled_fraction <= 1):
        raise ValueError('invalid distillation thresholds')
    model = amem_memory.anchor_model
    if case_store.anchor_model != model or experience_store.anchor_model != model:
        raise ValueError('anchor models must match')
    evolved = []
    if batch_mature_epoch is not None:
        record = amem_memory.evolve_from_matured_batch(
            list(amem_memory.notes), batch_mature_epoch, text_embed_fn=text_embed_fn,
            llm_tagger_fn=llm_tagger_fn, min_cluster_events=min_cluster_events)
        evolved = record['updated_case_ids']
    cutoff = batch_mature_epoch if batch_mature_epoch is not None else float('inf')
    notes = {cid: n for cid, n in amem_memory.notes.items()
             if n.anchor_model == model and n.target_end_epoch <= cutoff
             and cid not in case_store._retired_ids and not quality_ledger.is_retired(cid, model)}
    groups, datasets = {}, {}
    for note in notes.values():
        datasets.setdefault((note.domain, note.dataset), []).append(note)
        if note.mechanism_value['direction'] != 'neutral':
            key = (note.domain, note.dataset, note.mechanism_value['mechanism_signature'])
            groups.setdefault(key, []).append(note)
    def unmodeled(note):
        case = case_store._cases.get(note.case_id)
        return ('unmodeled_event' in note.base_tags or
                bool(case and case.known_context.get('has_unmodeled_context')))

    unmodeled_fractions = {key: fmean(unmodeled(n) for n in _independent(members))
                          for key, members in datasets.items()}
    context_cards = {}
    stats = dict(evolved_clusters=len({amem_memory.notes[cid].mechanism_value['mechanism_signature']
                                      for cid in evolved}),
                 context_effects_cards=0, prior_profile_cards=0, wikis_updated=0)
    for (domain, dataset, signature), members in sorted(groups.items()):
        if unmodeled_fractions[(domain, dataset)] < min_unmodeled_fraction:
            continue
        independent = _independent(members)
        if len(independent) < min_cluster_events:
            continue
        tags = sorted(set.intersection(*(_terms(n, cutoff) for n in members)))
        if not tags:
            continue
        # Opposite outcomes with the same observable triggers count against transfer.
        matched = _independent(n for n in datasets[(domain, dataset)]
                               if set(tags) <= _terms(n, cutoff))
        direction = members[0].mechanism_value['direction']
        consistency = sum(n.mechanism_value['direction'] == direction for n in matched) / len(matched)
        if consistency < .60:
            continue
        values = [n.mechanism_value for n in independent]
        early = median(v['early_bias_rel'] for v in values)
        late = median(v['late_bias_rel'] for v in values)
        magnitude = median(abs(v['full_bias_rel']) for v in values)
        ids = {n.case_id for n in members}
        contrasts = set()
        for link in amem_memory.links:
            if (link.edge_type != 'contrast_counterexample' or link.valid_from_epoch > cutoff
                    or link.src_id not in notes or link.dst_id not in notes
                    or link.valid_from_epoch < max(notes[link.src_id].target_end_epoch,
                                                  notes[link.dst_id].target_end_epoch)):
                continue
            if link.src_id in ids:
                contrasts.add(link.dst_id)
            if link.dst_id in ids:
                contrasts.add(link.src_id)
        caveat = ('Failure boundary: contrast counterexample(s) ' + ', '.join(sorted(contrasts))
                  + ' realized the opposite residual; resolve their contextual difference before transfer.'
                  if contrasts else 'Failure boundary: do not transfer outside these observable triggers or dataset; '
                  'no observed counterexample establishes universal validity.')
        hint = None
        if len(independent) >= min_cluster_events and consistency >= min_consistency_rate:
            hint = dict(independent_events=len(independent), consistency_rate=consistency,
                        early_bias_rel=early, late_bias_rel=late,
                        median_relative_residual=median(v['full_bias_rel'] for v in values),
                        units='relative_to_mean_absolute_C0')
        cid = _card_id('context_effects', model, domain, dataset, signature)
        card = ExperienceCard(
            cid, model, 'context_effects', tags, [cid] + sorted(ids | contrasts),
            f'{dataset}: early {_direction(early)} ({early:.4f}), late {_direction(late)} ({late:.4f}); '
            f'median relative magnitude {magnitude:.4f}; independent_events={len(independent)}; '
            f'consistency_rate={consistency:.4f}.',
            'Check shared observable context before scaling a relative correction by live C0. ' + caveat,
            quant_hint=hint, independent_events=len(independent), consistency_rate=consistency,
            scope='dataset', domain=domain, dataset=dataset,
            status='retired' if quality_ledger.is_retired(cid, model) else 'active')
        if card.status == 'active':
            context_cards.setdefault((domain, dataset), []).append(card)

    for cards in context_cards.values():
        cards.sort(key=lambda c: (-int(c.quant_hint is not None), -c.consistency_rate,
                                  -c.independent_events, c.card_id))
        for card in cards[:2]:
            experience_store.add_card(card)
            stats['context_effects_cards'] += 1

    updated_domains = set()
    for (domain, dataset), members in sorted(datasets.items()):
        independent = _independent(members)
        values = [n.mechanism_value for n in independent]
        profile = {key: median(v[key] for v in values) for key in (
            'early_bias_rel', 'late_bias_rel', 'full_bias_rel', 'realized_vs_c0_amp_ratio')}
        profile['median_abs_rel_err'] = median(fmean(abs(r) for r in v['residual_profile_rel']) for v in values)
        coverage = [v['c0_step_cov80'] for v in values if v['c0_step_cov80'] is not None]
        profile['c0_step_cov80'] = fmean(coverage) if coverage else None
        profile['unmodeled_case_fraction'] = unmodeled_fractions[(domain, dataset)]
        amp, cov = profile['realized_vs_c0_amp_ratio'], profile['c0_step_cov80']
        bias = max(abs(profile[k]) for k in ('early_bias_rel', 'late_bias_rel', 'full_bias_rel'))
        blind = bias >= .08 or (cov is not None and cov < .70) or not .75 <= amp <= 1.35
        calibrated = not blind and cov is not None and profile['median_abs_rel_err'] < .08
        strengths = []
        if bias < .08:
            strengths.append('low systematic early/late bias')
        if cov is not None and cov >= .70:
            strengths.append(f'80% interval coverage {cov:.3f}')
        if .75 <= amp <= 1.35:
            strengths.append(f'amplitude calibration {amp:.3f}')
        hold = ('Hold C0 in well-calibrated regimes, especially covariate-only inputs with no '
                'specific unmodeled event; avoid unsupported editing.' if calibrated else
                'Hold C0 unless origin-visible context and independent evidence resolve the listed blind spots; '
                'covariate-only inputs alone do not justify a correction.')
        wiki = experience_store.get_living_wiki(domain) or LivingWikiStore(domain, anchor_model=model)
        if wiki.anchor_model != model:
            raise ValueError('wiki anchor model must match')
        page = wiki.domain_wiki
        prefix = f'A-Mem [{dataset}]: '
        page.anchor_strengths = [s for s in page.anchor_strengths if not s.startswith(prefix)]
        page.abstain_regimes = [s for s in page.abstain_regimes if not s.startswith(prefix)]
        page.blind_spots = [b for b in page.blind_spots if b.regime != f'amem:{dataset}']
        summary = json.dumps(profile, sort_keys=True)
        page.anchor_strengths.append(prefix + ('; '.join(strengths) or 'No demonstrated calibration strength.'))
        page.abstain_regimes.append(prefix + hold)
        if blind:
            page.blind_spots.append(BlindSpotEntry(
                f'amem:{dataset}', {'domain': domain, 'dataset': dataset},
                _direction(profile['full_bias_rel']), summary,
                caveat='Empirical dataset profile is not a causal correction. ' + hold))
        experience_store.set_living_wiki(wiki)
        case_store.living_wikis[domain] = wiki
        updated_domains.add(domain)
        cid = _card_id('prior_profile', model, domain, dataset)
        card = ExperienceCard(
            cid, model, 'prior_profile', [], [cid] + sorted(n.case_id for n in members),
            f'{dataset} {model} C0 empirical profile: {summary}. Strengths: '
            + ('; '.join(strengths) or 'none demonstrated')
            + f'. Blind spots: {"systematic bias, interval or amplitude calibration requires review" if blind else "none detected"}.',
            hold, independent_events=len(independent), scope='dataset', domain=domain, dataset=dataset,
            status='retired' if quality_ledger.is_retired(cid, model) else 'active')
        experience_store.add_card(card)
        stats['prior_profile_cards'] += card.status == 'active'
    stats['wikis_updated'] = len(updated_domains)
    return stats


def _cited_sources(citations):
    """Normalize both evaluation citations and the harness's tool-to-ID mapping."""
    if isinstance(citations, str):
        yield citations, None
    elif isinstance(citations, (list, tuple)):
        for citation in citations:
            yield from _cited_sources(citation)
    elif isinstance(citations, dict):
        for key in ('case_id', 'card_id', 'source_ids'):
            if key in citations:
                kind = 'case' if key == 'case_id' else 'reasoning_card' if key == 'card_id' else None
                for cid, nested_kind in _cited_sources(citations[key]):
                    yield cid, kind or nested_kind
        for key in ('retrieve_cases', 'query_reasoning_experience', 'query_agentic_experience'):
            if key in citations:
                yield from _cited_sources(citations[key])


def record_castmind_outcomes(result_rows: Sequence[dict], quality_ledger: QualityLedger, *,
                             anchor_model: str = 'chronos3_base', rel_margin: float = .01) -> dict:
    """Attribute each completed task's utility once per cited ID; skip invalid rows."""
    if not _finite(rel_margin) or not 0 <= rel_margin < 1:
        raise ValueError('rel_margin must be finite and in [0, 1)')
    counts = dict(tasks_processed=0, citations_helped=0, citations_misled=0)
    for row in result_rows:
        c0, final = row.get('c0_nmae'), row.get('final_nmae')
        if not all(_finite(v) and v >= 0 for v in (c0, final)):
            continue
        sources = {}
        for cid, kind in _cited_sources(row.get('si_citations', [])):
            if cid.strip():
                sources[cid] = kind or sources.get(cid)
        if not sources:
            continue
        counts['tasks_processed'] += 1
        helped, misled = final < c0 * (1 - rel_margin), final > c0 * (1 + rel_margin)
        if not helped and not misled:
            continue
        for cid, kind in sources.items():
            existing = quality_ledger.get(cid, anchor_model)
            kind = existing.item_kind if existing else kind or (
                'reasoning_card' if cid.startswith(('amem:', 'wiki:')) else 'case')
            quality_ledger.record_outcome(cid, kind, anchor_model, c0 - final, threshold=0)
            counts['citations_helped' if helped else 'citations_misled'] += 1
    return counts
