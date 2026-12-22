"""python3 check.py KIND < module text: exit 0 when the edited module still works and holds the change asked for."""
import ast, sys
kind, text = sys.argv[1], sys.stdin.read()
tree = ast.parse(text); m = {"__name__": "edited"}; exec(compile(tree, "edited", "exec"), m)
CSV = "sku,name,count,price,shelf\na1,Nut,3,0.10,A\nb2,Bolt,20,0.25,B\nc3,Gear,7,4.5,A\n"
def raises(kind_, f, *a):
    try: f(*a)
    except kind_: return True
    return False
if kind == "class":
    S = m["Stock"]; s = S.load(CSV)
    f = {n: getattr(s, n) for n in ("find", "add", "take", "low", "value", "by_shelf", "discount", "report", "save")}; restored = lambda t: S.restore(t).save()
else:
    items = m["load"](CSV); f = {n: (lambda *a, g=m[n], **k: g(items, *a, **k)) for n in ("find", "add", "take", "low", "value", "by_shelf", "discount", "report", "save")}
    restored = lambda t: m["save"](m["restore"](t))
if kind == "limit": assert m["THRESHOLD"] == 5 and "LOW" not in m
assert f["find"]("B2")["name"] == "Bolt" and f["find"]("zz") is None
assert f["low"]() == ["A1"] and f["low"](7) == ["A1", "C3"] and f["value"]() == 36.8
assert f["by_shelf"]() == {"A": ["A1", "C3"], "B": ["B2"]}
f["add"]("a1", "Nut", 4, 1); f["add"]("d4", "Cog", 1, 2.0); assert f["find"]("a1")["count"] == 7 and f["find"]("D4")["shelf"] == "none"
assert f["take"]("b2", 5) == 15 and raises(KeyError, f["take"], "q", 1) and raises(ValueError, f["take"], "b2", 0) and raises(ValueError, f["take"], "b2", 99)
assert f["discount"](50, "A") == 2 and f["find"]("c3")["price"] == 2.25 and raises(ValueError, f["discount"], 101)
assert f["report"]().splitlines()[-1].startswith("total ") and len(f["report"]().splitlines()) == 6
assert restored(f["save"]()) == f["save"]() and raises(ValueError, restored, '[{"sku": 1}]')
funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
if kind == "rename":
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments) for a in n.args}
    assert "item" not in names and "product" in names
if kind == "docs": assert all(ast.get_docstring(n) and n.returns for n in funcs if n.name != "<lambda>") and len(funcs) >= 11
