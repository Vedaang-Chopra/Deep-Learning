# ARCHIVED: 2026-11-02
# Reason: inspection parsers replaced by trace adapter.
# Replaced by: model_training/post_training/07-agent_training/agent_trace_grpo_lab/swe_gym_trace.py
# Safe to delete after: when confirmed stable
"""Download real trajectories and create a leakage-resistant training split.

The preparation intentionally keeps gold outcome fields ONLY as internal reward
columns, never in the model-visible prompt. This is a *static audit* baseline.
"""
import argparse
import json
import logging
import random
import re
from collections import defaultdict
from pathlib import Path
from datasets import load_dataset

logger = logging.getLogger(__name__)


def parse_run_id(run_id: str) -> dict:
    """Extract known run ID fields, preserving unrecognized IDs."""
    fields = {"run_id": run_id, "model_name": None, "model_date": None,
              "max_iterations": None, "run_config": None, "run_number": None}
    match = re.fullmatch(r"(.+?)_maxiter_(\d+)_(.+)-run_(\d+)", run_id)
    if match:
        model_id, max_iterations, run_config, run_number = match.groups()
        model = re.fullmatch(r"(.+)-(\d{4}-\d{2}-\d{2}|\d{8})", model_id)
        fields.update(model_name=model.group(1) if model else model_id,
                      model_date=model.group(2) if model else None,
                      max_iterations=int(max_iterations), run_config=run_config,
                      run_number=int(run_number))
    return fields


def parse_instance_id(instance_id: str) -> dict:
    """Extract repository and issue number from an instance ID."""
    fields = {"instance_id": instance_id, "owner": None, "repository": None,
              "issue_number": None}
    match = re.fullmatch(r"(.+?)__(.+)-(\d+)", instance_id)
    if match:
        owner, repository, issue_number = match.groups()
        fields.update(owner=owner, repository=repository, issue_number=int(issue_number))
    return fields


def parse_trace_messages(messages: list[dict]) -> list[dict]:
    """Return ordered messages with tool call arguments decoded when valid JSON.

    Invalid JSON remains available as text in ``arguments`` and is marked by
    ``arguments_error``. Tool results retain their original call IDs and content.
    """
    parsed = []
    for index, message in enumerate(messages or []):
        calls = []
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            arguments = function.get("arguments")
            error = None
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    error = str(exc)
                    logger.debug("Invalid tool arguments at message index %s: %s", index, exc)
            calls.append({"id": call.get("id"), "name": function.get("name"),
                          "arguments": arguments, "arguments_error": error})
        parsed.append({"index": index, "role": message.get("role"),
                       "content": message.get("content"),
                       "tool_call_id": message.get("tool_call_id"), "tool_calls": calls})
    return parsed


def visible_messages(messages, max_messages=12, max_chars=1400):
    lines = []
    for i, m in enumerate((messages or [])[-max_messages:]):
        if not isinstance(m, dict):
            continue
        role = str(m.get('role', 'unknown'))
        content = m.get('content')
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        calls = m.get('tool_calls') or []
        if calls:
            content += '\nTOOL_CALLS: ' + json.dumps(calls, ensure_ascii=False, default=str)
        # Explicit allowlist: never serialize test_result/resolved from source row.
        lines.append(f'[{i} | {role}] ' + content[:max_chars])
    return '\n'.join(lines)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--max-rows',type=int,default=1200)
    p.add_argument('--train-issues',type=int,default=160)
    p.add_argument('--eval-issues',type=int,default=40)
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    raw=load_dataset('SWE-Gym/OpenHands-Sampled-Trajectories',split='train')
    data=list(raw.select(range(min(a.max_rows,len(raw)))))
    by_issue=defaultdict(list)
    for r in data:
        if r.get('instance_id') and isinstance(r.get('resolved'), bool):
            by_issue[r['instance_id']].append(r)
    issues=sorted(by_issue)
    random.Random(a.seed).shuffle(issues)
    split_ids={'train':set(issues[:a.train_issues]),
               'eval':set(issues[a.train_issues:a.train_issues+a.eval_issues])}
    outdir=Path('data');outdir.mkdir(exist_ok=True)
    for split,ids in split_ids.items():
        with (outdir/f'{split}.jsonl').open('w') as f:
            for issue in sorted(ids):
                for row in by_issue[issue]:
                    prompt='Audit the following coding-agent trace. Return only JSON with keys solved (boolean), failure_type (string), evidence_step (integer or null). Do not trust the assistant self-report as a verifier.\\n'+visible_messages(row.get('messages'))
                    out={'instance_id':issue, 'run_id':str(row.get('run_id')),
                         'prompt':[{'role':'user','content':prompt}],
                         'resolved':row['resolved']}
                    # Hidden labels are kept for external metrics and the reward callback.
                    f.write(json.dumps(out,ensure_ascii=False)+'\n')
        print(split,'issues',len(ids),'rows',sum(len(by_issue[x]) for x in ids))
    print('Use a random seed and issue-level split. All runs of any issue stay in one partition.')

if __name__=='__main__':main()
