"""Select a single prior from a deployment's forecasting models."""

import copy
from dataclasses import dataclass
import inspect
import json

from .history_tools import history_overview
from .prior_anchor import AnchorConfig, PriorAnchorRunner
from .qwen import ReplyFormatError
from .schema_codec import digest, enum, from_native, from_xml, obj, require, tool
from .task_schema import project_for_prior
from .tools.reference_models import _ets, _seasonal_naive


@dataclass(frozen=True)
class Selection:
    runner: PriorAnchorRunner
    details: dict
    usage: dict


def _local_model(name, predict, description):
    return PriorAnchorRunner(
        AnchorConfig(anchor_model=name),
        predictor_fn=lambda task, config: predict(task),
        description=description,
    )


def _catalog(default, additional):
    options = [default,
               _local_model('seasonal_naive', _seasonal_naive,
                            'Use historical cycles for recurring seasonal patterns.'),
               _local_model('ets', _ets,
                            'Use damped exponential smoothing for a stable level or local trend.'),
               *additional]
    models = {}
    for runner in options:
        require(isinstance(runner, PriorAnchorRunner), 'expected_prior_anchor_runner')
        name = runner.config.anchor_model
        require(name not in models, 'duplicate_forecaster')
        models[name] = runner
    return models


def _request(task, models, config):
    projection = project_for_prior(task)
    options = {name: runner.description or (
        'Probabilistic forecasting with numeric covariates.' if name.startswith('chronos')
        else 'Application forecasting model.')
        for name, runner in models.items()}
    summary = dict(history=history_overview(task), frequency=task.get('frequency'),
                   horizon=projection['horizon'], past_covariates=len(projection['past']),
                   future_covariates=len(projection['future']), models=options)
    system = ('Choose one forecasting model for the initial forecast. Use the history, '
              'forecast horizon and available covariates. Prefer the first model if uncertain. '
              'Call select_forecaster once.')
    schema = tool('select_forecaster', 'Choose the model that will produce the initial forecast.',
                  obj(dict(model=enum(*models))))
    messages = [dict(role='system', content=system),
                dict(role='user', content=json.dumps(summary, ensure_ascii=False, allow_nan=False))]
    request = dict(messages=messages, tools=[schema], max_tokens=config.max_tokens,
                   thinking={'type': 'enabled' if config.enable_thinking else 'disabled'})
    return request, digest([system, schema, options])


async def select_forecaster(task, chat_fn, config, resources):
    """Make one isolated selection request before creating the candidate workbench."""
    default = resources.anchor_runner
    models = _catalog(default, resources.forecasters)
    request, signature = _request(task, models, config)
    details = dict(models=list(models), selection_digest=signature, requested=None,
                   selected=default.config.anchor_model, status='invalid_selection')
    usage = {}
    try:
        reply = chat_fn(copy.deepcopy(request))
        if inspect.isawaitable(reply):
            reply = await reply
    except ReplyFormatError:
        return Selection(default, details, usage)

    if isinstance(reply, dict) and isinstance(reply.get('usage'), dict):
        usage = {k: v for k, v in reply['usage'].items() if type(v) in (float, int)}
    try:
        choice = reply['choices'][0]
        require(choice.get('finish_reason') != 'length', 'incomplete_selection')
        message = choice['message']
        if config.wire_mode == 'native':
            calls = from_native(message.get('tool_calls'), request['tools'], max_calls=1)
        else:
            _, calls = from_xml(message.get('content'), request['tools'], max_calls=1)
        name = calls[0]['arguments']['model']
        runner = models[name]
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return Selection(default, details, usage)
    details.update(requested=name, selected=name, status='selected')
    return Selection(runner, details, usage)
