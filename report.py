import html
import json
from pathlib import Path


def write_report(folder, report):
    template = Path(__file__).with_name("viewer.html.in").read_text(encoding="utf-8")
    data = json.dumps(report, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    title = "Sim-Auto 実モデル" if report["mode"] == "cosmos" else "合成走行モック"
    (folder / "report.html").write_text(template.replace("__TITLE__", html.escape(title)).replace("__DATA__", data),
                                        encoding="utf-8")
