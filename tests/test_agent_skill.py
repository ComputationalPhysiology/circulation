"""The agent skill in plugins/circulation: manifests, portability, and that everything the skill
names exists (circulation objects, their keyword arguments, methods and attributes, parameter
keys, state and variable names, `.ode` components and parameters, gotranx schemes, solver
methods and repository paths), and that the skill's code-generation recipe gives what it says.
Names in other packages (fenicsx-pulse, simcardemsx, gotranx's own API) are not checked."""

from __future__ import annotations

import ast
import importlib
import inspect
import json
import re
import textwrap
from pathlib import Path
from typing import Any

import pytest

import circulation
import circulation.bestel
import circulation.units
from circulation import base, regazzoni2020
from circulation.regazzoni2020 import Regazzoni2020
from circulation.windkessel import ThreeElementWindkessel
from circulation.zenker import Zenker

ROOT = Path(__file__).resolve().parents[1]
REPO = "circulation"
OWNER = "ComputationalPhysiology"
SKILL_NAME = "circulation-simulation"
IMPORT_NAME = "circulation"
FORBIDDEN_TOOL_NAMES = (
    "AskUserQuestion",
    "TodoWrite",
    "Skill tool",
    "Agent tool",
    "subagent_type",
    "Bash tool",
    "Read tool",
)
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
MODELS: tuple[Any, ...] = (Regazzoni2020, ThreeElementWindkessel, Zenker)
# What a name in a snippet refers to before any import, so that inline code such as
# `Regazzoni2020(p_LV=...)` or `regazzoni2020.flat_ode_parameters(params)` is checked.
SNIPPET_NAMESPACE: dict[str, Any] = {
    "circulation": circulation,
    "base": base,
    "regazzoni2020": regazzoni2020,
    "bestel": circulation.bestel,
    "units": circulation.units,
    **{m.__name__: m for m in MODELS},
}
# Methods `solve(method=...)` accepts: its own two, and scipy's solve_ivp methods.
SOLVE_METHODS = {
    "forward_euler",
    "backward_euler",
    "RK45",
    "RK23",
    "DOP853",
    "Radau",
    "BDF",
    "LSODA",
}
# The oldest gotranx the code-generation recipe works with (1.7 cannot parse the .ode file).
GOTRANX_FOR_ODE = "1.8"
# Quoted names the skill uses that belong to fenicsx-pulse (circulation_scheme, mesh_unit values).
PULSE_NAMES = {"bdf2", "backward_euler", "m"}
# Keys the skill misspells on purpose, to show that a wrong key is accepted.
DELIBERATELY_WRONG_KEYS = {"HRR", "EA_typo"}
# Names gotchas.md quotes from examples/lv_coupling_3D0D.py because they no longer exist; the
# test checks that they still do not (fix the gotcha when the example is fixed).
STALE_EXAMPLE_NAMES = {"bestel.activation_function", "bestel.default_parameters"}
STALE_EXAMPLE_CALLS = {"Regazzoni2020(p_LV_func=...)"}
# Calls the skill shows because they fail (a keyword the model does not accept).
DELIBERATELY_WRONG_CALLS = {"Regazzoni2020(callback_save_state=...)"}


def _marketplace() -> dict:
    return json.loads(MARKETPLACE.read_text(encoding="utf-8"))


def _plugin_dir() -> Path:
    (entry,) = _marketplace()["plugins"]
    return (ROOT / entry["source"]).resolve()


def _skill_dir() -> Path:
    return _plugin_dir() / "skills" / SKILL_NAME


def _skill_files() -> list[Path]:
    return sorted(_skill_dir().glob("*.md"))


def _skill_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in _skill_files())


def _python_blocks(text: str) -> list[str]:
    return [textwrap.dedent(b) for b in re.findall(r"```python\n(.*?)```", text, flags=re.S)]


def _prose(text: str) -> str:
    return re.sub(r"```.*?```", "", re.sub(r"<!--.*?-->", "", text, flags=re.S), flags=re.S)


def _inline_code(text: str) -> list[str]:
    # Inline code may wrap onto the next line in the Markdown source.
    return [" ".join(s.split()) for s in re.findall(r"`([^`]+)`", _prose(text))]


def _code_spans(text: str) -> list[str]:
    """Fenced code blocks and inline code: where the skill names API, commands and paths."""
    return re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S) + _inline_code(text)


def _frontmatter(text: str) -> dict[str, str]:
    assert text.startswith("---\n"), "SKILL.md must start with YAML frontmatter"
    block = text.split("---\n", 2)[1]
    out = {}
    for line in block.splitlines():
        if line.strip():
            key, _, value = line.partition(":")
            out[key.strip()] = value.strip()
    return out


def _keys(tree: dict[str, Any]) -> set[str]:
    out = set()
    for k, v in tree.items():
        out.add(k)
        if isinstance(v, dict):
            out |= _keys(v)
    return out


def _ode():
    gotranx = pytest.importorskip("gotranx", minversion=GOTRANX_FOR_ODE)
    return gotranx.load_ode(regazzoni2020.ODE_FILE)


# --- Manifests and portability ---------------------------------------------------------------


def test_skill_uses_this_checkout():
    """The names below are checked against the circulation this file sits next to. With a
    non-editable install (tox, conda-build, wheels) or another worktree's editable install, they
    are checked against that copy instead, so say so rather than fail."""
    if Path(circulation.__file__).resolve().parent != ROOT / "src" / IMPORT_NAME:
        pytest.skip(f"{IMPORT_NAME} is imported from {circulation.__file__}, not this checkout")


def test_marketplace_manifest():
    data = _marketplace()
    assert data["name"] == REPO
    assert data["owner"]["name"]
    (entry,) = data["plugins"]
    assert entry["name"] == REPO
    assert entry["source"] == f"./plugins/{REPO}"
    assert (_plugin_dir() / ".claude-plugin" / "plugin.json").is_file()


def test_plugin_manifest_has_no_version():
    """Without a version, plugin installs follow the repository's commits; a version would hold
    users on it until someone remembers to change it at release."""
    plugin = json.loads(
        (_plugin_dir() / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8")
    )
    assert plugin["name"] == REPO
    assert "version" not in plugin
    (entry,) = _marketplace()["plugins"]
    assert "version" not in entry


def test_skill_frontmatter_is_portable_and_small():
    text = (_skill_dir() / "SKILL.md").read_text(encoding="utf-8")
    meta = _frontmatter(text)
    assert set(meta) <= {"name", "description", "license", "metadata"}, set(meta)
    assert meta["name"] == SKILL_NAME
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", meta["name"]) and len(meta["name"]) <= 64
    assert 0 < len(meta["description"]) <= 1024
    assert len(text.splitlines()) < 500
    assert (_skill_dir() / "gotchas.md").is_file()


def test_skill_portable_wording():
    """No agent-specific tool names, and no slash commands, in the skill's instructions."""
    text = _skill_text()
    hits = [name for name in FORBIDDEN_TOOL_NAMES if name in text]
    hits += re.findall(r"(?<![\w/.:-])/(?:plugin|skills?|mcp|agents)\b", _prose(text))
    assert not hits, f"agent-specific names in the skill: {hits}"


def test_skill_relative_links_resolve():
    for path in _skill_files():
        prose = _prose(path.read_text(encoding="utf-8"))
        for target in re.findall(r"\]\(([^)\s#]+)(?:#[^)]*)?\)", prose):
            if re.match(r"[a-z]+:", target):
                continue
            assert (path.parent / target).exists(), f"{path.name}: broken link {target}"


def test_skill_repo_links_exist():
    """Every link to a file in this repository on GitHub points to a file that exists."""
    pattern = rf"github\.com/{OWNER}/{REPO}/(?:blob|tree)/main/([^)\s>#`]+)"
    paths = set(re.findall(pattern, _skill_text()))
    missing = sorted(p for p in paths if not (ROOT / p.rstrip("/")).exists())
    assert not missing, f"links to files that do not exist: {missing}"


def test_skill_repo_paths_exist():
    """Every backticked path into this repository (`examples/...`, `docs/...`, `tests/...`,
    `src/circulation/...`) exists. (`demo/...` paths are fenicsx-pulse's.)"""
    names = set()
    for span in _code_spans(_skill_text()):
        names |= set(re.findall(r"(?<![\w/.-])((?:examples|docs|tests|src)/[\w./-]*\w)", span))
    assert names, "the skill should name the package's examples"
    missing = sorted(n for n in names if not (ROOT / n).exists())
    assert not missing, f"paths that do not exist: {missing}"


# --- Names, signatures and keys --------------------------------------------------------------


def _resolve(dotted: str) -> Any:
    head, *rest = dotted.split(".")
    obj: Any = SNIPPET_NAMESPACE[head]
    for i, attr in enumerate(rest):
        try:
            obj = getattr(obj, attr)
        except AttributeError:
            if not inspect.ismodule(obj):
                raise
            obj = importlib.import_module(f"{obj.__name__}.{attr}")
    return obj


def test_skill_package_names_resolve():
    """Every dotted name the skill writes in code (`regazzoni2020.ODE_FILE`,
    `circulation.units.mmHg_to_kPa`, `Regazzoni2020.default_parameters`, `bestel.BestelPressure`,
    ...) exists."""
    heads = "|".join(sorted(SNIPPET_NAMESPACE, key=len, reverse=True))
    pattern = rf"(?<![\w/.-])((?:{heads})(?:\.[A-Za-z_]\w*)+)"
    names = {n for span in _code_spans(_skill_text()) for n in re.findall(pattern, span)}
    names = {n for n in names if not re.search(r"\.(py|ode|md|toml)$", n)}
    assert names, f"the skill should name {IMPORT_NAME} objects"
    missing = sorted(STALE_EXAMPLE_NAMES - names)
    assert not missing, f"no longer quoted by the skill, remove from STALE_EXAMPLE_NAMES: {missing}"
    for name in STALE_EXAMPLE_NAMES:
        with pytest.raises((AttributeError, ImportError)):
            _resolve(name)
    bad = []
    for name in sorted(names - STALE_EXAMPLE_NAMES):
        try:
            _resolve(name)
        except (ImportError, AttributeError):
            bad.append(name)
    assert not bad, f"unknown {IMPORT_NAME} names: {bad}"


def _snippets() -> list[tuple[str, ast.Module]]:
    """The skill's Python: every fenced block, and every inline span that parses as Python and
    calls something."""
    out = []
    text = _skill_text()
    for block in _python_blocks(text):
        out.append((block, ast.parse(block)))  # a block that does not parse fails here
    for span in _inline_code(text):
        if "(" not in span and not span.startswith(("from ", "import ")):
            continue
        try:
            tree = ast.parse(span)
        except SyntaxError:
            continue
        if any(isinstance(n, (ast.Call, ast.ImportFrom, ast.Import)) for n in ast.walk(tree)):
            out.append((span, tree))
    return out


class _Instance:
    def __init__(self, cls: type) -> None:
        self.cls = cls


class _Params:
    """A plain parameter dictionary made from a model's `default_parameters()`."""

    def __init__(self, cls: type[base.CirculationModel]) -> None:
        self.cls = cls


# Names the skill uses for a model instance without always showing where it comes from.
CONVENTIONAL_INSTANCES = {"model": base.CirculationModel}


def _is_model_class(obj: Any) -> bool:
    return inspect.isclass(obj) and issubclass(obj, base.CirculationModel)


def _instance_attributes(cls: type) -> set[str]:
    """Attributes any method of the class (or a base class) assigns (`self.x = ...`)."""
    names: set[str] = set()
    for klass in inspect.getmro(cls):
        if klass is object:
            continue
        try:
            source = inspect.getsource(klass)
        except (TypeError, OSError):
            continue
        names |= set(re.findall(r"self\.(\w+)\s*(?:\[[^\]]*\])?\s*(?::|=(?!=))", source))
    return names


def _check_tree(literal: ast.Dict, tree: dict[str, Any], where: str, problems: list[str]) -> None:
    """Every key of a nested parameter dict literal exists at that place in the defaults."""
    for key, value in zip(literal.keys, literal.values):
        if not isinstance(key, ast.Constant) or key.value in DELIBERATELY_WRONG_KEYS:
            continue
        if key.value not in tree:
            problems.append(f"{where}: no parameter {key.value!r}")
        elif isinstance(value, ast.Dict) and isinstance(tree[key.value], dict):
            _check_tree(value, tree[key.value], f"{where}[{key.value!r}]", problems)


class _Checker(ast.NodeVisitor):
    """Track what names refer to (imports, model classes and instances, parameter dicts made from
    `default_parameters()`), and check calls against signatures, `parameters=` dicts against the
    model's defaults, subscripts of parameter dicts against the defaults, and attributes read
    from instances."""

    def __init__(self) -> None:
        self.env: dict[str, Any] = dict(SNIPPET_NAMESPACE)
        self.env.update({k: _Instance(v) for k, v in CONVENTIONAL_INSTANCES.items()})
        self.problems: list[str] = []
        self.calls = 0
        self.dicts: dict[str, ast.Dict] = {}

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and node.module.split(".")[0] == IMPORT_NAME:
            module = importlib.import_module(node.module)
            for alias in node.names:
                try:
                    self.env[alias.asname or alias.name] = getattr(module, alias.name)
                except AttributeError:
                    self.problems.append(f"from {node.module} import {alias.name}: no such name")

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name.split(".")[0] == IMPORT_NAME:
                self.env[alias.asname or alias.name.split(".")[0]] = importlib.import_module(
                    alias.name.split(".")[0]
                )

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        names = [t.id for t in node.targets if isinstance(t, ast.Name)]
        if isinstance(node.value, ast.Dict):  # a parameter set, passed later by name
            for name in names:
                self.dicts[name] = node.value
                self.env.pop(name, None)
            return
        value = self._value(node.value)
        for name in names:
            self.dicts.pop(name, None)  # no longer the literal it was bound to
            if value is None:
                self.env.pop(name, None)  # rebound to something the checker cannot follow
            else:
                self.env[name] = value

    def _defaults_of(self, node: ast.AST) -> Any:
        """The model class whose `default_parameters()` an expression is built from."""
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "default_parameters"
            ):
                cls = self._lookup(sub.func.value)
                if _is_model_class(cls):
                    return cls
        return None

    def _value(self, node: ast.AST) -> Any:
        if isinstance(node, (ast.Call, ast.BinOp)):
            cls = self._defaults_of(node)  # remove_units(X.default_parameters()) | {...}
            if cls is not None:
                return _Params(cls)
        if isinstance(node, ast.Call):
            target = self._lookup(node.func)
            if inspect.isclass(target):
                return _Instance(target)
            return None
        return self._lookup(node)

    def _lookup(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Name):
            return self.env.get(node.id)
        if isinstance(node, ast.Attribute):
            base_obj = self._lookup(node.value)
            if base_obj is None or isinstance(base_obj, _Params):
                return None
            cls = base_obj.cls if isinstance(base_obj, _Instance) else base_obj
            module = str(getattr(cls, "__module__", None) or getattr(cls, "__name__", ""))
            if not module.startswith(IMPORT_NAME):
                return None
            try:
                return getattr(cls, node.attr)
            except AttributeError:
                if inspect.ismodule(cls):
                    try:
                        return importlib.import_module(f"{cls.__name__}.{node.attr}")
                    except ImportError:
                        pass
                if not isinstance(base_obj, _Instance):
                    self.problems.append(f"{ast.unparse(node)}: no attribute {node.attr}")
                return None
        return None

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.generic_visit(node)
        base_obj = self._lookup(node.value)
        if isinstance(base_obj, _Instance) and not hasattr(base_obj.cls, node.attr):
            if node.attr not in _instance_attributes(base_obj.cls):
                self.problems.append(
                    f"{ast.unparse(node)}: {base_obj.cls.__name__} has no {node.attr}"
                )

    def visit_Subscript(self, node: ast.Subscript) -> None:
        """`params["circulation"]["PUL"]["R_AR"]` on a dict made from the defaults."""
        chain: list[str] = []
        inner: ast.AST = node
        while isinstance(inner, ast.Subscript) and isinstance(inner.slice, ast.Constant):
            chain.insert(0, str(inner.slice.value))
            inner = inner.value
        owner = self._lookup(inner) if isinstance(inner, ast.Name) else None
        if isinstance(owner, _Params) and chain:
            tree: Any = owner.cls.default_parameters()
            for key in chain:
                if not isinstance(tree, dict) or key not in tree:
                    self.problems.append(
                        f"{ast.unparse(node)}: {owner.cls.__name__} has no parameter {key!r}"
                    )
                    break
                tree = tree[key]
            return  # the inner subscripts are part of this chain
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)
        target = self._lookup(node.func)
        if target is None or isinstance(target, (_Instance, _Params)) or not callable(target):
            return
        if not getattr(target, "__module__", "").startswith(IMPORT_NAME):
            return
        self.calls += 1
        try:
            signature = inspect.signature(target)
        except (TypeError, ValueError):
            return
        params = dict(signature.parameters)
        takes_any = any(p.kind is p.VAR_KEYWORD for p in params.values())
        if takes_any and _is_model_class(target):  # Model(parameters, **kwargs) -> the base class
            params.update(inspect.signature(base.CirculationModel).parameters)
            takes_any = False
        for kw in node.keywords:
            if kw.arg is None:
                continue
            if kw.arg not in params and not takes_any:
                self.problems.append(f"{ast.unparse(node)}: no keyword argument {kw.arg!r}")
            elif kw.arg == "parameters" and _is_model_class(target):
                literal = (
                    self.dicts.get(kw.value.id) if isinstance(kw.value, ast.Name) else kw.value
                )
                if isinstance(literal, ast.Dict):
                    _check_tree(
                        literal, target.default_parameters(), target.__name__, self.problems
                    )
            elif kw.arg == "method" and isinstance(kw.value, ast.Constant):
                if kw.value.value not in SOLVE_METHODS:
                    self.problems.append(f"{ast.unparse(node)}: no method {kw.value.value!r}")


def test_skill_python_uses_existing_api():
    """Every import, attribute, method, keyword argument, solve method and parameter key the
    skill's Python uses exists."""
    problems = []
    calls = 0
    expected_to_fail = STALE_EXAMPLE_CALLS | DELIBERATELY_WRONG_CALLS
    snippets = _snippets()
    missing = sorted(expected_to_fail - {source for source, _ in snippets})
    assert not missing, f"no longer in the skill (reworded?), update the test: {missing}"
    for source, tree in snippets:
        if source in expected_to_fail:
            checker = _Checker()
            checker.visit(tree)
            assert checker.problems, f"{source} works now: update the skill"
            continue
        checker = _Checker()
        checker.visit(tree)
        problems += [f"{p}  [in: {source.strip().splitlines()[0][:60]}]" for p in checker.problems]
        calls += checker.calls
    assert calls, f"the skill should show calls into {IMPORT_NAME}"
    assert not problems, "\n".join(problems)


def _model_names() -> set[str]:
    """State and variable names of every model, plus `time` and Regazzoni2020's volume keys."""
    names = {"time"}
    for m in MODELS:
        names |= set(m.state_names()) | set(m.var_names())
    state = Regazzoni2020.default_initial_conditions()
    names |= set(
        Regazzoni2020.compute_volumes(
            base.remove_units(Regazzoni2020.default_parameters()), [1.0] * len(state)
        )
    )
    return names


def _parameter_names() -> set[str]:
    names: set[str] = set()
    for m in MODELS:
        names |= _keys(m.default_parameters())
    names |= set(regazzoni2020.flat_ode_parameters())
    for cls in (circulation.bestel.BestelActivation, circulation.bestel.BestelPressure):
        names |= set(cls.default_parameters())
    return names


def _keyword_names() -> set[str]:
    names: set[str] = set()
    classes: tuple[Any, ...] = (*MODELS, base.CirculationModel)
    for m in classes:
        names |= set(inspect.signature(m).parameters)
    names |= set(inspect.signature(base.CirculationModel.solve).parameters)
    return names


def test_skill_history_keys_exist():
    """Every key the skill reads from a history or `model.volumes` (`history["V_LV"]`,
    `h["p_AR_SYS"]`, `volumes["Total"]`) is a state, a variable, `time` or a volume."""
    allowed = _model_names()
    keys = set()
    for span in _code_spans(_skill_text()):
        keys |= set(re.findall(r"(?:history|\bh|volumes)\[\s*[\"'](\w+)[\"']\s*\]", span))
    assert keys, "the skill should read the history"
    missing = sorted(keys - allowed)
    assert not missing, f"not a state, variable or volume: {missing}"


def test_skill_prose_names_exist():
    """Every model-like name the skill writes as inline code (`V_LV`, `Q_AV`, `R_AR`,
    `tC_eff_LV`, `P_venous`, `p_BiV`, ...) is a state, variable, parameter (nested, flat `.ode`
    or Bestel), keyword argument, or a circulation function, or appears in the package's
    examples. Quoted names (`"chambers"`, `"forward_euler"`, `"timing"`) likewise, plus solve
    methods and `.ode` components."""
    allowed = _model_names() | _parameter_names() | _keyword_names()
    allowed |= {n for mod in (base, regazzoni2020, circulation.units) for n in dir(mod)}
    examples = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "examples").glob("*.py"))
    spans = _inline_code(_skill_text())
    bare = {s for s in spans if re.fullmatch(r"[A-Za-z]\w*_\w+", s) and re.search(r"[A-Z]", s)}
    quoted = {m for s in spans for m in re.findall(r"^\"(\w+)\"$", s)}
    components = {"circulation", "timing", "LA", "LV", "RA", "RV"}
    allowed_quoted = allowed | SOLVE_METHODS | components | PULSE_NAMES
    missing = sorted(n for n in bare if n not in allowed and n not in examples)
    missing += sorted(f'"{n}"' for n in quoted if n not in allowed_quoted)
    assert bare and quoted, "the skill should name states and parameters"
    assert not missing, f"unknown names: {missing}"


def test_skill_ode_components_exist():
    """Every component the skill subtracts or drops (`get_component("X")`, `drop_components`)
    is a component of `regazzoni2020.ODE_FILE`, and the components the prose lists are all of
    them."""
    components = {c.name for c in _ode().components}
    named = set()
    for span in _code_spans(_skill_text()):
        named |= set(re.findall(r"get_component\(\s*[\"'](\w+)[\"']", span))
        for group in re.findall(r"drop_components\s*=\s*[\(\[]([^\)\]]*)", span):
            named |= set(re.findall(r"[\"'](\w+)[\"']", group))
    assert named, "the skill should remove components"
    assert not named - components, f"not components of the .ode file: {sorted(named - components)}"
    listed = re.search(
        r"\*\*Components\*\*:(.*?)\n- ",
        (_skill_dir() / "code-generation.md").read_text(encoding="utf-8"),
        flags=re.S,
    )
    assert listed, "code-generation.md should list the components"
    in_prose = set(re.findall(r"`(\w+)`", listed.group(1)))
    assert in_prose == components, f"listed {sorted(in_prose)}, the file has {sorted(components)}"


def test_skill_ufl_recipe_gives_what_it_says():
    """The UFL recipe in code-generation.md: removing `timing` and `LV` leaves exactly the missing
    variables the skill prints, and the parameters it says are dropped are the LV's seven."""
    ode = _ode()
    from gotranx.cli import gotran2ufl
    from gotranx.codegen.python import Format

    text = (_skill_dir() / "code-generation.md").read_text(encoding="utf-8")
    coupled = ode - ode.get_component("timing") - ode.get_component("LV")
    code = gotran2ufl.get_code(coupled, format=Format.none)
    claimed = re.search(r"# (\[[^\]]*\])", text.split('missing = sorted(model["missing"]')[1])
    assert claimed, "the recipe should print the missing variables"
    assert sorted(coupled.missing_variables) == sorted(ast.literal_eval(claimed.group(1)))
    names: dict[str, Any] = {}
    exec(code.replace("import ufl", "ufl = None"), names)  # the index functions need no UFL
    order = sorted(coupled.missing_variables, key=names["missing_index"])
    assert order == ast.literal_eval(claimed.group(1)), order
    dropped = set(regazzoni2020.flat_ode_parameters()) - set(names["parameter"])
    assert len(dropped) == 7 and all(n.endswith("_LV") for n in dropped), dropped
    assert "the seven `*_LV` elastance parameters" in text
    assert len(regazzoni2020.flat_ode_parameters()) == 56 and "these 56 values" in text


def test_skill_scheme_names_exist():
    """Every gotranx scheme the skill names (`--scheme X`, `Scheme.X`) exists."""
    pytest.importorskip("gotranx", minversion=GOTRANX_FOR_ODE)
    import gotranx.schemes

    names = set()
    for span in _code_spans(_skill_text()):
        names |= set(re.findall(r"--scheme[ =]([a-z_0-9]+)", span))
        names |= set(re.findall(r"Scheme\.([a-z_0-9]+)", span))
    assert names, "the skill should name gotranx schemes"
    missing = sorted(names - {s.name for s in gotranx.schemes.Scheme})
    assert not missing, f"unknown gotranx schemes: {missing}"
