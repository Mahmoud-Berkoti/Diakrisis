"""Build static source text. No generated Python or shell text is executed."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Template:
    name: str
    vulnerable: tuple[str, ...]
    repaired: tuple[str, ...]
    evidence: int


def t(name, vulnerable, repaired, evidence=0):
    return Template(name, tuple(vulnerable.splitlines()), tuple(repaired.splitlines()), evidence)


# Each pair changes the handling of a caller-provided string at the same operation.
# Method names and SQL table names are never derived from caller data.
TEMPLATES = {
    "CWE-89": (
        t(
            "sql_concat",
            """result = db.execute("SELECT name FROM items WHERE key='" + key + "'")""",
            """result = db.execute("SELECT name FROM items WHERE key=?", (key,))""",
        ),
        t(
            "sql_format",
            """query = "SELECT name FROM items WHERE key='{}'".format(key)
result = db.execute(query)""",
            """query = "SELECT name FROM items WHERE key=?"
result = db.execute(query, [key])""",
        ),
        t(
            "sql_fstring",
            """cursor = db.cursor()
result = cursor.execute(f"SELECT name FROM items WHERE key='{key}'")""",
            """cursor = db.cursor()
result = cursor.execute("SELECT name FROM items WHERE key=?", (key,))""",
            1,
        ),
        t(
            "sql_percent",
            """query = "SELECT name FROM items WHERE key='%s'" % key
result = db.cursor().execute(query)""",
            """query = "SELECT name FROM items WHERE key=:lookup"
result = db.cursor().execute(query, {"lookup": key})""",
        ),
        t(
            "sql_join",
            """parts = ["SELECT name FROM items WHERE key='", key, "'"]
result = db.execute("".join(parts))""",
            """parts = ["SELECT name FROM items", "WHERE key=?"]
result = db.execute(" ".join(parts), (key,))""",
        ),
        t(
            "sql_clause",
            """clause = "key='" + key + "'"
result = db.execute("SELECT name FROM items WHERE " + clause)""",
            """clause = "key=:item"
result = db.execute("SELECT name FROM items WHERE " + clause, {"item": key})""",
        ),
        t(
            "sql_replace",
            """query = "SELECT name FROM items WHERE key='VALUE'".replace("VALUE", key)
result = db.execute(query)""",
            """parameters = {"item": key}
query = "SELECT name FROM items WHERE key=:item"
result = db.execute(query, parameters)""",
        ),
        t(
            "sql_append",
            """query = ["SELECT name FROM items WHERE key="]
query.append("'" + key + "'")
result = db.execute("".join(query))""",
            """query = ["SELECT name FROM items WHERE key="]
query.append("?")
result = db.execute("".join(query), [key])""",
            1,
        ),
    ),
    "CWE-78": (
        t(
            "proc_run",
            """result = subprocess.run("printf '%s' " + key, shell=True)""",
            """result = subprocess.run(["printf", "%s", key], shell=False)""",
        ),
        t(
            "proc_call",
            """command = f"printf '%s' {key}"
result = subprocess.call(command, shell=True)""",
            """command = ["printf", "%s", key]
result = subprocess.call(command, shell=False)""",
        ),
        t(
            "proc_output",
            """command = "printf '%s' {}".format(key)
result = subprocess.check_output(command, shell=True)""",
            """command = ("printf", "%s", key)
result = subprocess.check_output(command)""",
        ),
        t(
            "proc_status",
            """command = " ".join(["printf", "'%s'", key])
result = subprocess.check_call(command, shell=True)""",
            """command = ["printf", "%s"]
command.append(key)
result = subprocess.check_call(command)""",
        ),
        t(
            "proc_wait",
            """command = "printf '%s' " + key
child = subprocess.Popen(command, shell=True)
result = child.wait()""",
            """command = ["printf", "%s", key]
child = subprocess.Popen(command)
result = child.wait()""",
        ),
        t(
            "proc_capture",
            """result = subprocess.run(f"printf '%s' {key}", shell=True, capture_output=True).stdout""",
            """result = subprocess.run(("printf", "%s", key), capture_output=True).stdout""",
        ),
        t(
            "proc_communicate",
            """command = "printf '%s' {}".format(key)
child = subprocess.Popen(command, stdout=subprocess.PIPE, shell=True)
result = child.communicate()[0]""",
            """command = ("printf", "%s", key)
child = subprocess.Popen(command, stdout=subprocess.PIPE)
result = child.communicate()[0]""",
        ),
        t(
            "proc_returncode",
            """parts = ["printf", "'%s'", key]
result = subprocess.run(" ".join(parts), shell=True).returncode""",
            """parts = ["printf", "%s", key]
result = subprocess.run(parts, shell=False).returncode""",
            1,
        ),
    ),
    "CWE-22": (
        t(
            "path_operator",
            """location = root / key
result = location.read_text()""",
            """leaf = {"one": "one.txt", "two": "two.txt"}[key]
location = root / leaf
result = location.read_text()""",
        ),
        t(
            "path_joinpath",
            """result = root.joinpath(key).read_bytes()""",
            """result = root.joinpath({"one": "one.txt", "two": "two.txt"}[key]).read_bytes()""",
        ),
        t(
            "path_builtin_open",
            """location = root / key
with location.open() as stream:
    result = stream.readline()""",
            """location = {"one": root / "one.txt", "two": root / "two.txt"}[key]
with location.open() as stream:
    result = stream.readline()""",
        ),
        t(
            "path_entry",
            """folder = root / "entries"
location = folder.joinpath(key)
result = location.read_text()""",
            """folder = root / "entries"
location = folder.joinpath({"one": "one.txt", "two": "two.txt"}[key])
result = location.read_text()""",
            1,
        ),
        t(
            "path_stat",
            """location = root.joinpath(key)
result = location.stat().st_size""",
            """location = dict(one=root / "one.txt", two=root / "two.txt")[key]
result = location.stat().st_size""",
        ),
        t(
            "path_buffer",
            """with (root / key).open("rb") as stream:
    result = stream.read(64)""",
            """leaf = {"one": "one.txt", "two": "two.txt"}[key]
with (root / leaf).open("rb") as stream:
    result = stream.read(64)""",
        ),
        t(
            "path_archive",
            """archive = root.joinpath("archive")
result = (archive / key).read_bytes()""",
            """archive = root.joinpath("archive")
result = {"one": archive / "one.bin", "two": archive / "two.bin"}[key].read_bytes()""",
            1,
        ),
        t(
            "path_parts",
            """components = ("documents", key)
location = root.joinpath(*components)
result = location.read_text()""",
            """leaf = {"one": "one.txt", "two": "two.txt"}[key]
components = ("documents", leaf)
location = root.joinpath(*components)
result = location.read_text()""",
        ),
    ),
}

# Explicit caller contracts supply different string-bearing request shapes.
EXTRACTION = (
    ("key", ()),
    ("request", ('key = request["item"]',)),
    ("request", ("key = request.item",)),
    ("items", ("key, = items",)),
    ("request", ('key = request.get("item", "")',)),
    ("request", ('key = request["input"]["item"]',)),
    ("read_item", ("key = read_item()",)),
    ("items", ("key = next(iter(items))",)),
)
RETURNS = (
    ("return result",),
    ('return {"result": result}',),
    ("return [result]",),
    ('return ("item", result)',),
    ("yield result",),
    ("output = {}", 'output["item"] = result', "return output"),
    ("values = []", "values.append(result)", "return tuple(values)"),
    ("return result, key",),
)


def make_fixture(cwe, template_index, shape, is_vulnerable, nonce):
    template = TEMPLATES[cwe][template_index]
    param, extraction = EXTRACTION[shape // len(RETURNS)]
    output = RETURNS[shape % len(RETURNS)]
    dependency = {"CWE-89": "db, ", "CWE-22": "root, ", "CWE-78": ""}[cwe]
    lines = []
    if cwe == "CWE-78":
        lines.append("import subprocess")
    lines.append(f"def review_{nonce}({dependency}{param}):")
    for line in extraction:
        lines.append("    " + line)
    evidence = len(lines) + template.evidence + 1
    body = template.vulnerable if is_vulnerable else template.repaired
    lines.extend("    " + line for line in (*body, *output))
    return "\n".join(f"L{i:03d} + {line}" for i, line in enumerate(lines, 1)), f"L{evidence:03d}"
