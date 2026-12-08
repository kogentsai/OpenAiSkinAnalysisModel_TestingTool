import marshal
from pathlib import Path
_compiled = Path(__file__).parent / "__pycache__" / "dashboard.cpython-311.pyc"
with _compiled.open("rb") as f:
    f.read(16)
    exec(marshal.load(f), globals())
