"""Open iterative candidate workbench loop with deterministic final delivery."""
import asyncio
import copy
import inspect
import json
from dataclasses import dataclass, field
from typing import Callable

from castmind.history_tools import history_overview, y0_overview
from castmind.schema_codec import digest, from_native, from_xml, require, validate
from .model_selection import select_forecaster
from .qwen import ReplyFormatError
from .contract import (CONTRACT_VERSION, EXCLUSIVE_TOOLS, FROZEN_TOOL_NAMES, build_turn0_context_brief,
                       contract_digest, frozen_tool_schemas, PROTOCOL_VERSION, LEAN_TOOL_NAMES, protocol_digest,
                       MAX_READ_POINTS, MAX_CONTEXT_IDS)
from .task_schema import normalize_task
from .report_cards import is_report, validate_report
from .tool_error_hints import argument_error_hint
from .prior_anchor import AnchorConfig, PriorAnchorRunner
from .workbench import ForecastWorkbench
from .tools.data_tools import make_read_history_tool, make_read_context_tool
from .tools.analysis_tools import make_analyze_series_tool, make_analyze_context_tool
from .tools.external_context import ExternalContextRegistry, make_fetch_external_context_tool
from .tools.knowledge_store import ExternalKnowledgeStore
from .tools.reference_models import make_run_reference_forecaster_tool
from .tools.si_experience import (TemporalCaseStore, SIExperienceStore, make_retrieve_cases_tool,
                                 make_query_reasoning_experience_tool,
                                 make_query_agentic_experience_tool)
from .si.quality_ledger import QualityLedger
from .tools.iteration_tools import (make_simulate_forecast_tool, make_verify_forecast_tool,
                                   make_commit_forecast_tool)


@dataclass
class HarnessConfig:
    anchor_config: AnchorConfig = field(default_factory=AnchorConfig)
    max_turns: int = 8
    max_calls_per_turn: int = 5
    max_simulations: int = 4
    max_reference_calls: int = 2
    max_invalid_retries: int = 2
    turn0_context_char_budget: int = 2600
    wire_mode: str = 'native'
    enable_thinking: bool = True
    max_tokens: int = 8192
    tool_profile: str = 'lean'
    allow_optional_plugins: bool = False
    edit_style: str = "balanced"
    enable_model_selection: bool = False

    def __post_init__(self):
        require(type(self.enable_model_selection) is bool, 'invalid_model_selection_flag')
        require(self.edit_style in ('conservative', 'balanced', 'aggressive'), 'invalid_edit_style')
        require(self.tool_profile in ('full', 'lean'), 'invalid_tool_profile')
        require(self.wire_mode in ('native', 'xml'), 'invalid_wire_mode')
        for name in ('max_turns', 'max_simulations', 'max_reference_calls', 'max_invalid_retries'):
            require(type(getattr(self, name)) is int and getattr(self, name) >= 0, 'invalid_' + name)
        for name in ('max_calls_per_turn', 'turn0_context_char_budget', 'max_tokens'):
            require(type(getattr(self, name)) is int and getattr(self, name) > 0, 'invalid_' + name)


from .si.physical_constraints import PhysicalConstraintRegistry


@dataclass
class HarnessResources:
    anchor_runner: PriorAnchorRunner | None = None
    reference_predictor_fn: Callable | None = None
    external_context_registry: ExternalContextRegistry | None = None
    knowledge_store: ExternalKnowledgeStore | None = None
    case_store: TemporalCaseStore | None = None
    experience_store: SIExperienceStore | None = None
    quality_ledger: QualityLedger | None = None
    case_synthesizer_fn: Callable | None = None
    constraint_registry: PhysicalConstraintRegistry | None = None
    forecasters: tuple[PriorAnchorRunner, ...] = ()


def select_active_tool_names(resources, config) -> tuple[str, ...]:
    if config.tool_profile == 'full':
        return tuple(name for name in FROZEN_TOOL_NAMES
                     if config.enable_model_selection or name != 'run_reference_forecaster')
    if not config.allow_optional_plugins:
        return LEAN_TOOL_NAMES
    names = list(LEAN_TOOL_NAMES)
    if config.enable_model_selection and resources.reference_predictor_fn is not None:
        names.append('run_reference_forecaster')
    if len(getattr(resources.knowledge_store, '_docs', {})) > 0:
        names.append('query_knowledge')
    if len(getattr(resources.external_context_registry, '_providers', {})) > 0:
        names.append('fetch_external_context')
    return tuple(names)


def _base_system_prompt(tool_profile='full', *, references=False):
    if tool_profile == 'lean':
        return (
            'Inspect anchor C0, c0_overview, forecast_timestamps, and Turn-0 context_brief first. '
            'Follow two strict regimes: (1) If has_unmodeled_context is false (all covariates are '
            'already ingested_by_y0=true), commit C0 in 1-2 turns unless c0_overview shows a clear '
            'anomaly or discontinuity. (2) If has_unmodeled_context is true, C0 CANNOT see '
            "unmodeled_context_ids—ALWAYS call read_context on those unmodeled IDs first (use "
            "align_with_candidate='C0' for events) before deciding whether to revise or hold C0; "
            'never early-stop without inspecting unmodeled events/background text. When revising, '
            'state a quantitative hypothesis and call simulate_forecast—it automatically runs '
            'verification and returns verification.status (PASS/WARN/FAIL) inline. On PASS commit '
            'directly. On WARN compare C0 and all eligible candidates at the affected steps. '
            'Check one targeted source if it can resolve a conflict. Keep the best supported '
            'candidate, including an earlier one, or refine it. Do not shrink an edit solely '
            'to clear a statistical warning. FAIL '
            'candidates cannot be committed. Check available_resources and NEVER call any SI tool '
            'whose count is 0 (si_case_count/si_reasoning_cards/si_agentic_cards). Emit valid tool '
            'calls directly without long preambles.'
        )
    reference_policy = ('Reference forecasts (C_ref) are comparison/blend inputs only—never '
                        'commit C_ref directly (commit C0 or simulated C1..Ck alone). '
                        if references else '')
    return (
        'Inspect anchor C0 and the Turn-0 brief first. Be lean and avoid redundant tool calls: '
        'when all covariates are already ingested_by_y0=true and no unmodeled events or '
        'background shocks exist, stop early in 1-2 turns with commit_forecast selecting C0 '
        'unless a quick check reveals an anomaly. When unmodeled events, text constraints, or '
        'clear C0 drift exist, gather only targeted evidence, state a quantitative hypothesis, '
        'call simulate_forecast, then verify_forecast. On WARN compare C0 and eligible candidates, '
        'then retain the best supported one or revise it. FAIL blocks submission. '
        f'{reference_policy}Check available_resources '
        f'and skip any tool whose store is empty. Respect bounds (count<={MAX_READ_POINTS}, '
        f'read_context ids 1..{MAX_CONTEXT_IDS}, '
        'steps in 0..horizon-1) and emit valid tool calls directly without long preambles.'
    )


def build_system_prompt(resources=None, config=None, *, tool_profile='full'):
    # Both profiles share the same submission policy and report handling.
    if config is None:
        config = HarnessConfig(tool_profile=resources if isinstance(resources, str) else tool_profile)
    prompt = _base_system_prompt(config.tool_profile, references=config.enable_model_selection)
    prompt += (
        '\nSTRONG_WARN is a WARN for a large, widespread quantile-band breach. '
        'Before choosing it, explain in decision_summary which available evidence supports the '
        'breach, why C0 may underestimate the effect, and what justifies the direction, affected '
        'steps and size. If unsupported choose C0 or another supported candidate. '
        'No post-commit blending. Historical reports are background, not future observations.'
    )
    if config.edit_style == 'conservative':
        prompt += (
            '\n\n## Edit Style Policy (conservative)\n'
            '- Edit only for clear, quantitative, strongly causal unmodeled conflicts.\n'
            '- Prefer small adjustments within C0 q10–q90.\n'
            '- On WARN, prefer a more conservative candidate or C0; FAIL remains blocked.\n'
            '- Without unmodeled context, commit C0 directly.'
        )
    elif config.edit_style == 'aggressive':
        prompt += (
            '\n\n## Edit Style Policy (aggressive)\n'
            '- Actively construct and verify candidate edits when unmodeled events/text clues '
            'exist or C0 local shape clearly violates priors.\n'
            '- For clear strong events (post-meal spikes, major promotions/store closures, '
            'sudden shocks), explicitly go beyond the narrow C0 q10–q90 band when warranted; '
            'size corrections to the event/physical magnitude, avoiding token adjustments.\n'
            '- FAIL remains strictly blocked. On WARN, this policy permits retaining large '
            'physically plausible corrections; compare candidates over multiple rounds '
            'within the available budget and select the best.\n'
            '- Stay restrained on stable samples without unmodeled context; do not invent edits.'
        )
    return prompt


def build_turn0_message(task, anchor_result, resources, config):
    axis = task['axis']
    times = axis['forecast']
    target = task.get('target', task.get('history', {}))
    if not isinstance(target, dict):
        target = {'name': target}
    coverage = anchor_result.context_coverage
    try:
        overview = y0_overview(task, anchor_result.values)
    except (KeyError, TypeError, ValueError, IndexError):
        overview = {}
    exp_cards = getattr(resources.experience_store, '_cards', {}).values()
    si_reasoning_cards = sum(1 for c in exp_cards if c.status == 'active'
                             and c.aspect in ('context_effects', 'prior_profile'))
    si_agentic_cards = sum(1 for c in exp_cards if c.status == 'active' and c.aspect == 'agentic')
    si_living_wiki_domains = sorted(getattr(resources.experience_store, 'living_wikis', {}).keys())
    payload = dict(
        sample_id=task.get('sample_id'), dataset=task.get('dataset'), domain=task.get('domain'),
        target_name=task.get('target_name') or target.get('name') or task['forecast'].get('name', ''),
        unit=task.get('unit') or target.get('unit') or task['forecast'].get('unit', ''),
        horizon=len(times), axis_kind=axis['kind'],
        origin_time=task.get('origin_time', axis.get('origin_time', axis['history'][-1] if axis['history'] else None)),
        forecast_timestamps=dict(first=times[0], last=times[-1], count=len(times),
                                 **({'values': list(times)} if len(times) <= 128 else {})),
        c0_overview=overview, has_unmodeled_context=bool(coverage['unmodeled_ids']),
        unmodeled_context_ids=list(coverage['unmodeled_ids']),
        history_overview=history_overview(task),
        anchor_C0=dict(anchor_model=anchor_result.anchor_model, values=anchor_result.values,
                       **{q: anchor_result.quantiles[q] for q in ('q10', 'q25', 'q75', 'q90')},
                       context_coverage=coverage),
        context_brief=build_turn0_context_brief(task, coverage['ingested_ids'],
                                               char_budget=config.turn0_context_char_budget),
        available_resources=dict(
            si_reasoning_cards=si_reasoning_cards, si_agentic_cards=si_agentic_cards,
            si_living_wiki_domains=si_living_wiki_domains,
            external_kb_docs=len(getattr(resources.knowledge_store, '_docs', {})),
            si_case_count=len(getattr(resources.case_store, '_cases', {})),
            si_version=getattr(resources.experience_store, 'si_version',
                               getattr(resources.case_store, 'si_version', None)),
            reference_models=[] if 'run_reference_forecaster' not in select_active_tool_names(
                resources, config) else ['seasonal_naive', 'ets'] + (
                ['t0', 'granite', 'timestral', 'chronos2', 'chronos3_whatif']
                if resources.reference_predictor_fn else []),
            external_context_sources=list(getattr(resources.external_context_registry, '_providers', {}))))
    return dict(role='user', content=json.dumps(payload, ensure_ascii=False, separators=(',', ':'), allow_nan=False))


def build_tool_dispatch(task, workbench, resources, config, *, step_counter=None):
    registry = resources.constraint_registry
    if registry is None:
        lw = getattr(resources.experience_store, 'living_wikis', {}).get(task.get('domain'))
        registry = getattr(lw, 'physical_constraints', None)
    verify_tool = make_verify_forecast_tool(task, workbench, constraint_registry=registry)
    simulate = make_simulate_forecast_tool(workbench, step_counter=step_counter,
        verify_fn=verify_tool if config.tool_profile == 'lean' else None)

    def bounded_simulate(args):
        count = sum(c.kind in ('simulated', 'counterfactual') for c in workbench.candidates.values())
        require(count < config.max_simulations, 'max_simulations_exhausted')
        return simulate(args)

    def query_knowledge(args):
        validate(args, frozen_tool_schemas(['query_knowledge'])[0]['function']['parameters'])
        store = resources.knowledge_store or ExternalKnowledgeStore()
        return store.query(args['query'], domain_hint=args.get('domain_hint', task.get('domain')),
                           dataset_hint=task.get('dataset'), top_k=args.get('top_k', 3))

    return dict(
        read_history=make_read_history_tool(task),
        read_context=make_read_context_tool(task, workbench),
        fetch_external_context=make_fetch_external_context_tool(resources.external_context_registry),
        analyze_series=make_analyze_series_tool(task),
        analyze_context=make_analyze_context_tool(task),
        run_reference_forecaster=make_run_reference_forecaster_tool(
            task, workbench, predictor_fn=resources.reference_predictor_fn,
            anchor_runner=resources.anchor_runner,
            max_calls=config.max_reference_calls),
        query_knowledge=query_knowledge,
        retrieve_cases=make_retrieve_cases_tool(task, workbench, resources.case_store,
            quality_ledger=resources.quality_ledger, synthesizer_fn=resources.case_synthesizer_fn,
            living_wikis=getattr(resources.experience_store, 'living_wikis', None)),
        query_reasoning_experience=make_query_reasoning_experience_tool(
            task, workbench, resources.experience_store, quality_ledger=resources.quality_ledger),
        query_agentic_experience=make_query_agentic_experience_tool(
            task, workbench, resources.experience_store, quality_ledger=resources.quality_ledger),
        simulate_forecast=bounded_simulate,
        verify_forecast=verify_tool,
        commit_forecast=make_commit_forecast_tool(workbench))


def _source_ids(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if key == 'source_ids' and isinstance(child, list):
                yield from child
            else:
                yield from _source_ids(child)
    elif isinstance(value, list):
        for child in value:
            yield from _source_ids(child)


async def run_case(task, chat_fn, *, config=None, resources=None):
    task = normalize_task(task)
    for item in task['contexts']:
        if is_report(item):
            validate_report(task, item)
    config = config or HarnessConfig()
    resources = copy.copy(resources or HarnessResources())
    resources.anchor_runner = resources.anchor_runner or PriorAnchorRunner(config.anchor_config)
    selection = None
    if config.enable_model_selection and config.max_turns:
        selection = await select_forecaster(task, chat_fn, config, resources)
        resources.anchor_runner = selection.runner
    anchor = resources.anchor_runner.run(task)
    workbench = ForecastWorkbench(task, anchor)
    current_turn = [0]
    dispatch = build_tool_dispatch(task, workbench, resources, config, step_counter=lambda: current_turn[0])
    active_names = select_active_tool_names(resources, config)
    specs = frozen_tool_schemas(active_names)
    accepted = [dict(role='system', content=build_system_prompt(resources, config)),
                build_turn0_message(task, anchor, resources, config)]
    messages = copy.deepcopy(accepted)
    audit, citations, usage = [], {}, dict(selection.usage) if selection else {}
    wire_exchanges = []
    errors = turns = tool_count = 0
    committed = None
    origin = 'explicit'
    for turn in range(1, config.max_turns + 1):
        current_turn[0] = turn
        turns = turn
        req_messages = copy.deepcopy(messages)
        turn_nudge = None
        if turn == config.max_turns and config.max_turns > 1 and errors == 0:
            req_messages.append(dict(
                role='user',
                content=('Final turn reached. Call commit_forecast alone now with C0 or a simulated PASS/WARN candidate (FAIL candidates cannot be committed).'
                         if config.tool_profile == 'lean' else 'Final turn reached. Call commit_forecast alone now with C0 or a verified candidate (PASS/WARN; unverified or FAIL candidates cannot be committed).'),
            ))
        if len(req_messages) > len(messages):
            turn_nudge = req_messages[-1]
        exchange = dict(turn=turn, accepted=False, request_message_count=len(req_messages),
                        final_turn_nudge=turn_nudge is not None, error=None)
        wire_exchanges.append(exchange)
        snap = (workbench.snapshot(), copy.deepcopy(citations), len(audit), tool_count)
        format_error = None
        try:
            reply = chat_fn(dict(messages=req_messages, tools=copy.deepcopy(specs),
                                 max_tokens=config.max_tokens,
                                 thinking={'type': 'enabled' if config.enable_thinking else 'disabled'}))
            if inspect.isawaitable(reply):
                reply = await reply
        except ReplyFormatError as exc:
            format_error, reply = str(exc), None
        reported_usage = reply.get('usage') if isinstance(reply, dict) else None
        for key, value in (reported_usage if isinstance(reported_usage, dict) else {}).items():
            if isinstance(value, (int, float)):
                usage[key] = usage.get(key, 0) + value
        tool_replies = []
        message = None
        try:
            try:
                if format_error is not None:
                    raise ValueError(format_error)
                choice = reply['choices'][0]
                require(choice.get('finish_reason') != 'length', 'output_length_exceeded')
                message = choice['message']
                if config.wire_mode == 'native':
                    calls = from_native(message.get('tool_calls'), specs,
                                        max_calls=config.max_calls_per_turn, exclusive=EXCLUSIVE_TOOLS)
                else:
                    _, calls = from_xml(message.get('content'), specs,
                                        max_calls=config.max_calls_per_turn, exclusive=EXCLUSIVE_TOOLS)
            except (KeyError, IndexError, TypeError, AttributeError) as exc:
                raise ValueError('malformed_completion') from exc
            if config.wire_mode == 'xml':
                for index, call in enumerate(calls):
                    call['association_id'] = f'xml:{turn}:{index}'
            # Normalize XML associations into a replayable OpenAI conversation.
            assistant = dict(role='assistant', content=message.get('content'), tool_calls=[
                dict(id=c['association_id'], type='function', function=dict(
                    name=c['name'], arguments=json.dumps(c['arguments'], allow_nan=False))) for c in calls])
            if message.get('reasoning_content') is not None:
                assistant['reasoning_content'] = message['reasoning_content']
            for call in calls:
                tool_count += 1
                result = dispatch[call['name']](call['arguments'])
                event = dict(turn=turn, event='tool_result', **copy.deepcopy(call), result=copy.deepcopy(result))
                if call['name'] in ('simulate_forecast', 'run_reference_forecaster'):
                    event['candidate_values'] = workbench.get(result['candidate_id']).values
                audit.append(event)
                if call['name'] in ('retrieve_cases', 'query_reasoning_experience', 'query_agentic_experience'):
                    bucket = citations.setdefault(call['name'], [])
                    for source in _source_ids(result):
                        if source not in bucket:
                            bucket.append(source)
                tool_replies.append(dict(role='tool', tool_call_id=call['association_id'],
                                         content=result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, allow_nan=False)))
                if call['name'] == 'commit_forecast':
                    committed = result
                    break
        except ValueError as exc:
            workbench.restore(snap[0])
            citations = snap[1]
            del audit[snap[2]:]
            tool_count = snap[3]
            exchange['error'] = str(exc)
            errors += 1
            audit.append(dict(turn=turn, event='invalid_turn', error=str(exc), consecutive_errors=errors,
                              rejected_message=copy.deepcopy(message), partial_rolled_back=True))
            hint = argument_error_hint(str(exc), message, specs, wire_mode=config.wire_mode,
                                       max_calls=config.max_calls_per_turn,
                                       valid_context_ids=range(len(task.get('contexts', []))))
            messages.append(dict(
                role='user',
                content=(
                    'Tool error: ' + str(exc)[:400]
                    + ('. ' + hint if hint else
                       f'. Fix arguments (check count<={MAX_READ_POINTS}, read_context len(ids)<={MAX_CONTEXT_IDS}, '
                       'step in 0..horizon-1, non-empty strings, '
                       + f'<= {config.max_calls_per_turn} calls/turn) and emit valid tool call(s) now.')
                ),
            ))
            if errors > config.max_invalid_retries:
                break
            continue
        errors = 0
        exchange['accepted'] = True
        if turn_nudge is not None:
            accepted.append(turn_nudge)
        accepted.extend([assistant, *tool_replies])
        messages = copy.deepcopy(accepted)
        if committed is not None:
            break
    if committed is None:
        passed = [c.candidate_id for c in workbench.candidates.values()
                  if c.kind != 'reference' and c.verify_report and c.verify_report.get('status') == 'PASS']
        selected = passed[-1] if passed else 'C0'
        origin = 'fallback_verified' if passed else 'fallback_c0'
        committed = workbench.commit(selected, 'Automatic selection after loop budget exhaustion.')
        audit.append(dict(turn=turns, event='fallback_commit', commit_origin=origin, result=copy.deepcopy(committed)))
    counts = json.loads(accepted[1]['content'])['available_resources']
    signature = protocol_digest(config.tool_profile, active_names, accepted[0]['content'],
                                specs, inline_verify=config.tool_profile == 'lean')
    if selection:
        signature = digest([signature, selection.details['selection_digest']])
    return dict(protocol_version=PROTOCOL_VERSION, protocol_digest=signature,
                **({'model_selection': selection.details, 'selection_usage': selection.usage}
                   if selection else {}),
                tool_profile=config.tool_profile, edit_style=config.edit_style, tool_schemas=copy.deepcopy(specs),
                anchor_provenance=copy.deepcopy(anchor.provenance), c0_quantiles=copy.deepcopy(anchor.quantiles),
                si_regime='empty_si' if all(counts[k] == 0 for k in
                    ('si_case_count', 'si_reasoning_cards', 'si_agentic_cards')) else 'populated_si',
                wire_exchanges=wire_exchanges, status='committed', commit_origin=origin, contract_version=CONTRACT_VERSION,
                contract_digest=contract_digest(), sample_id=task.get('sample_id'),
                dataset=task.get('dataset'), domain=task.get('domain'),
                anchor_model=workbench.anchor_model, selected_candidate_id=committed['selected_candidate_id'],
                forecast_values=committed['values'], c0_values=workbench.c0,
                lineage_ids=committed['lineage_ids'], operations_chain=committed['operations_chain'],
                candidates_summary=workbench.summary_table(), si_citations=citations,
                accepted_messages=accepted, audit_events=audit, turns_used=turns,
                tool_calls_used=tool_count, usage=usage, active_tool_names=list(active_names))


def run_case_sync(task, chat_fn, *, config=None, resources=None):
    return asyncio.run(run_case(task, chat_fn, config=config, resources=resources))
