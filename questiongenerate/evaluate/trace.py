"""Validate the structure and explicitly declared assumption scope of a proof trace."""

from dataclasses import dataclass


def text(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be non-empty text")
    return value


def ids(value, name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of IDs")
    result = [text(item, name) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(f"{name} contains duplicate IDs")
    return result


@dataclass(frozen=True)
class Step:
    id: str
    claim: str
    reasoning: str
    depends_on: list[str]
    scope: list[str]
    discharges: list[str]

    def outline(self) -> dict:
        return {
            "id": self.id, "claim": self.claim, "depends_on": self.depends_on,
            "scope": self.scope, "discharges": self.discharges,
        }


@dataclass(frozen=True)
class Trace:
    trace_id: str
    problem: str
    assumptions: dict[str, str]
    steps: dict[str, Step]
    conclusions: list[str]

    def ancestors(self, targets: list[str]) -> set[str]:
        """Return targets and their transitive prerequisites."""
        closure = set()
        pending = list(targets)
        while pending:
            current = pending.pop()
            if current not in closure:
                closure.add(current)
                pending.extend(self.steps[current].depends_on)
        return closure


def parse_trace(record: dict) -> Trace:
    trace_id = text(record["trace_id"], "trace_id")
    problem = text(record["problem"], "problem")
    assumptions = record.get("assumptions", {})
    if not isinstance(assumptions, dict):
        raise ValueError("assumptions must map IDs to assumption text")
    assumptions = {text(key, "assumption ID"): text(value, key) for key, value in assumptions.items()}

    steps = {}
    raw_steps = record["steps"]
    if not isinstance(raw_steps, list) or not raw_steps:
        raise ValueError("steps must be a non-empty list in proof order")
    for item in raw_steps:
        step_id = text(item["id"], "step ID")
        if step_id in steps:
            raise ValueError(f"duplicate step ID: {step_id}")
        dependencies = ids(item.get("depends_on", []), f"{step_id}.depends_on")
        if set(dependencies) - steps.keys():
            raise ValueError(f"{step_id} uses an unknown or forward dependency")
        scope = ids(item.get("scope", []), f"{step_id}.scope")
        discharges = ids(item.get("discharges", []), f"{step_id}.discharges")
        active, closed = set(scope), set(discharges)
        if (active | closed) - assumptions.keys() or active & closed:
            raise ValueError(f"{step_id} has invalid scope or discharges")
        inherited = {hypothesis for parent in dependencies for hypothesis in steps[parent].scope}
        if inherited - (active | closed):
            raise ValueError(f"{step_id} uses a dependency outside its assumption scope")
        if closed - inherited:
            raise ValueError(f"{step_id} discharges an assumption absent from its dependencies")

        steps[step_id] = Step(
            step_id, text(item["claim"], f"{step_id}.claim"),
            text(item["reasoning"], f"{step_id}.reasoning"),
            dependencies, scope, discharges,
        )

    conclusions = ids(record["conclusions"], "conclusions")
    if not conclusions or set(conclusions) - steps.keys():
        raise ValueError("conclusions must refer to existing steps")
    if any(steps[conclusion].scope for conclusion in conclusions):
        raise ValueError("a conclusion retains undischarged local assumptions")
    return Trace(trace_id, problem, assumptions, steps, conclusions)
